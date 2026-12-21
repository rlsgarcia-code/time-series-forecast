"""One shared monthly factor for named forecast inputs."""

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from .contracts import ValidationError, content_id
from .selection_config import ConfiguredSpec


@dataclass(frozen=True)
class CommonFactorPolicy:
    inputs: tuple[str, ...]
    extractor: str = "pca"
    factor_forecast: str = "seasonal_ar1"
    min_overlap: int = 24
    seasonal_shrinkage: float = 2.0
    shared: bool = True

    def __post_init__(self):
        if isinstance(self.inputs, str):
            raise ValidationError("informe uma sequência de nomes para o fator comum")
        inputs = tuple(self.inputs)
        if (len(inputs) < 2 or any(not isinstance(name, str) or not name.strip() for name in inputs)
                or len(set(inputs)) != len(inputs)):
            raise ValidationError("o fator exige ao menos duas entradas previstas com nomes distintos")
        if (self.extractor not in {"pca", "median"} or self.factor_forecast not in {"seasonal", "seasonal_ar1"}
                or type(self.min_overlap) is not int or self.min_overlap < 3
                or not np.isfinite(self.seasonal_shrinkage) or self.seasonal_shrinkage <= 0
                or type(self.shared) is not bool):
            raise ValidationError("configuração do fator comum inválida")
        object.__setattr__(self, "inputs", tuple(sorted(inputs)))


def validate_factor_specs(policy, specs):
    for name in policy.inputs:
        for spec in specs.get(name, ()):
            if isinstance(spec, ConfiguredSpec) and (spec.scale != "identity" or spec.support != "real"):
                raise ValidationError(f"{name}: a parte própria do fator exige escala identity e suporte real")


def _seasonal_model(factor, policy):
    values = factor.to_numpy()
    months = factor.index.month.to_numpy() - 1
    counts = np.bincount(months, minlength=12)
    center = values.mean()
    indicator = np.eye(12)[months]
    penalty = np.sqrt(policy.seasonal_shrinkage) * np.eye(12)
    target = np.repeat(np.sqrt(policy.seasonal_shrinkage) * center, 12)
    consecutive = np.diff(_month_numbers(factor.index)) == 1
    rho = 0.0
    season = np.linalg.lstsq(np.vstack((indicator, penalty)), np.r_[values, target], rcond=None)[0]
    if policy.factor_forecast == "seasonal_ar1" and consecutive.sum() >= 3:
        # Conditional least squares, alternating the season and AR coefficient.
        for _ in range(30):
            deviations = values - season[months]
            x, y = deviations[:-1][consecutive], deviations[1:][consecutive]
            if x @ x <= 1e-12:
                break
            old = rho
            rho = float(np.clip((x @ y) / (x @ x), -.98, .98))
            design = (indicator[1:] - rho * indicator[:-1])[consecutive]
            response = (values[1:] - rho * values[:-1])[consecutive]
            season = np.linalg.lstsq(np.vstack((design, penalty)), np.r_[response, target], rcond=None)[0]
            if abs(rho - old) < 1e-6:
                break
    deviations = values - season[months]
    errors = (deviations[1:] - rho * deviations[:-1])[consecutive] if rho else deviations
    return season, counts, rho, errors - errors.mean()


def _month_numbers(index):
    return 12 * index.year.to_numpy() + index.month.to_numpy()


def fit_common_factor(histories, cutoff, policy):
    """Fit the factor on a prefix and return the training series for its own component."""
    if not set(policy.inputs) <= histories.keys():
        raise ValidationError("o fator comum aceita apenas nomes de entradas forecast existentes")
    offsets = [pd.tseries.frequencies.to_offset(histories[name].frequency) for name in policy.inputs]
    if any(offset.n != 1 or not isinstance(offset, (pd.offsets.MonthBegin, pd.offsets.MonthEnd))
           for offset in offsets):
        raise ValidationError("o fator comum exige séries mensais")
    ends = {name: series.timestamps.searchsorted(cutoff, side="right") for name, series in histories.items()}
    prefixes = {
        name: replace(series, timestamps=series.timestamps[:ends[name]], values=series.values[:ends[name]])
        for name, series in histories.items() if ends[name]
    }
    state = {"policy": asdict(policy), "cutoff": cutoff, "loadings": {}, "fallback": {}, "explained_variance": None}
    changes = {}
    for name in policy.inputs:
        if name not in prefixes:
            state["fallback"][name] = "sem histórico"
            continue
        series = prefixes[name]
        delta = np.diff(series.values)
        if len(delta) < policy.min_overlap or np.std(delta) <= 1e-12:
            state["fallback"][name] = "poucas diferenças ou variação insuficiente"
            continue
        changes[name] = pd.Series(delta, index=series.timestamps[1:])
    if len(changes) < 2:
        state["fallback"].update({name: "menos de duas entradas elegíveis" for name in changes})
        return prefixes, state

    panel = pd.DataFrame(changes).sort_index()
    if policy.extractor == "pca":
        core = panel.dropna()
        # Drop a late series from the PCA core if it prevents a usable common window.
        # Its loading can still be estimated against the factor below.
        columns = list(panel.columns)
        while len(core) < policy.min_overlap and len(columns) > 2:
            columns.remove(min(columns, key=lambda name: (panel[name].count(), name)))
            core = panel[columns].dropna()
        if len(core) < policy.min_overlap:
            state["fallback"].update({name: "sobreposição insuficiente para PCA" for name in changes})
            return prefixes, state
        core = core.loc[:, core.std(ddof=0) > 1e-12]
        if core.shape[1] < 2:
            state["fallback"].update({name: "menos de duas entradas variáveis no núcleo do PCA" for name in changes})
            return prefixes, state
        state["pca_core"] = tuple(core.columns)
        standardized = (core - core.mean()) / core.std(ddof=0)
        _, singular, vectors = np.linalg.svd(standardized.to_numpy(), full_matrices=False)
        weights = vectors[0] * (-1 if vectors[0].sum() < 0 else 1)
        factor = standardized @ weights
        state["explained_variance"] = float(singular[0]**2 / (singular @ singular))
    else:
        scale = (panel - panel.median()).abs().median()
        scale = scale.where(scale > 1e-12, panel.std(ddof=0))
        standardized = (panel - panel.median()) / scale
        factor = standardized.median(axis=1)[standardized.count(axis=1) >= 2]
    if len(factor) < policy.min_overlap or factor.std(ddof=0) <= 1e-12 or factor.index[-1] != cutoff:
        state["fallback"].update({name: "fator sem variação ou sem cobertura até o corte" for name in changes})
        return prefixes, state

    factor = (factor - factor.mean()) / factor.std(ddof=0)
    season, counts, rho, innovations = _seasonal_model(factor, policy)
    state.update(factor_index=factor.index, factor_values=factor.to_numpy(), seasonal=season,
                 seasonal_counts=counts, rho=rho, innovations=innovations)
    for name, delta in changes.items():
        pair = pd.concat((delta.rename("delta"), factor.rename("factor")), axis=1, join="inner").dropna()
        # Models in the registry require a regular training series ending at the cutoff.
        gaps = np.flatnonzero(np.diff(_month_numbers(pair.index)) != 1)
        if len(gaps):
            pair = pair.iloc[gaps[-1] + 1:]
        if len(pair) < policy.min_overlap or pair.index[-1] != cutoff:
            state["fallback"][name] = "sobreposição mensal insuficiente"
            continue
        x = pair.factor.to_numpy() - pair.factor.mean()
        if x @ x <= 1e-12:
            state["fallback"][name] = "fator sem variação no trecho da entrada"
            continue
        loading = float((x @ (pair.delta.to_numpy() - pair.delta.mean())) / (x @ x))
        own = pair.delta.to_numpy() - loading * pair.factor.to_numpy()
        state["loadings"][name] = loading
        state.setdefault("overlap", {})[name] = len(pair)
        prefixes[name] = replace(prefixes[name], timestamps=pair.index, values=own)
    return prefixes, state


def mark_factor_fit(run, series, state, name):
    if name not in state.get("loadings", {}):
        return run
    return replace(run, model_run_id=content_id("factor_marginal", (run.model_run_id, series.values, state["loadings"][name])),
                   diagnostics={**run.diagnostics, "common_factor_residual": True,
                                "training_index": series.timestamps, "training_values": series.values})


def factor_paths(state, targets, n_paths, seed, name=None, balanced=False):
    if not state.get("loadings"):
        return None
    identifier = name if not state["policy"]["shared"] else None
    stream = int(content_id("factor_seed", (seed, state["cutoff"], identifier)).split("_")[-1][:16], 16)
    rng = np.random.default_rng(stream)
    errors = state["innovations"]
    if balanced:
        copies, remainder = divmod(n_paths, len(errors))
        shocks = np.column_stack([
            rng.permutation(np.concatenate((np.tile(errors, copies), rng.choice(errors, remainder, replace=False))))
            for _ in targets
        ])
    else:
        shocks = rng.choice(errors, size=(n_paths, len(targets)))
    season = state["seasonal"]
    deviation = state["factor_values"][-1] - season[state["cutoff"].month - 1]
    result = np.empty_like(shocks)
    for h, target in enumerate(targets):
        deviation = state["rho"] * deviation + shocks[:, h]
        result[:, h] = season[target.month - 1] + deviation
    return result


def reconstruct_levels(own, factor, loading, last):
    return last + np.cumsum(own + loading * factor, axis=1)
