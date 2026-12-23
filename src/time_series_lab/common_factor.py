"""One shared monthly factor for named forecast inputs."""

from dataclasses import asdict, dataclass, replace
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .adapters import adapter_for, balanced_sample
from .refit import update_fitted_state
from .backtesting import sample_crps
from .contracts import (
    AR1Spec, ARIMASpec, EmpiricalDistribution, EmpiricalLevelSpec, IneligibleModelError, LocalLevelSpec,
    MedianSpec, ModelRun, TimeSeries, ValidationError, content_id,
)
from .selection_config import ConfiguredSpec
from .factor_search import FactorSearchPolicy, select_direction


_FACTOR_MODELS = {
    "ar1": AR1Spec(), "local_level": LocalLevelSpec(), "empirical_level": EmpiricalLevelSpec(),
    "median": MedianSpec(), "arima": ARIMASpec(order=(1, 0, 1)),
}
_SUPPORTED = {*_FACTOR_MODELS, "seasonal_ar1"}
_DEFAULT_CANDIDATES = ("ar1", "local_level", "empirical_level", "seasonal_ar1")


@dataclass(frozen=True)
class CommonFactorPolicy:
    inputs: tuple[str, ...]
    extractor: str = "pca"
    factor_forecast: str = "seasonal_ar1"
    min_overlap: int = 24
    seasonal_shrinkage: float = 2.0
    shared: bool = True
    factor_candidates: tuple[str, ...] = _DEFAULT_CANDIDATES
    log_inputs: tuple[str, ...] = ()
    level_inputs: tuple[str, ...] = ()
    search: FactorSearchPolicy | None = None
    # Resolved settings for a jointly selected model. OLS is refitted at every origin.
    variant: Mapping | None = None

    def __post_init__(self):
        if isinstance(self.inputs, str):
            raise ValidationError("informe uma sequência de nomes para o fator comum")
        inputs = tuple(self.inputs)
        if (len(inputs) < 2 or any(not isinstance(name, str) or not name.strip() for name in inputs)
                or len(set(inputs)) != len(inputs)):
            raise ValidationError("o fator exige ao menos duas entradas previstas com nomes distintos")
        if (self.extractor not in {"pca", "median", "factor_analysis"}
                or self.factor_forecast not in {"seasonal", "seasonal_ar1", "engine"}
                or type(self.min_overlap) is not int or self.min_overlap < 3
                or not np.isfinite(self.seasonal_shrinkage) or self.seasonal_shrinkage <= 0
                or type(self.shared) is not bool):
            raise ValidationError("configuração do fator comum inválida")
        if (not isinstance(self.factor_candidates, (tuple, list)) or not self.factor_candidates
                or any(not isinstance(x, str) or x not in _SUPPORTED for x in self.factor_candidates)
                or len(set(self.factor_candidates)) != len(self.factor_candidates)):
            raise ValidationError("candidatos temporais do fator inválidos")
        object.__setattr__(self, "factor_candidates", tuple(sorted(self.factor_candidates)))
        object.__setattr__(self, "inputs", tuple(sorted(inputs)))
        for key in ("log_inputs", "level_inputs"):
            names = getattr(self, key)
            if (not isinstance(names, (tuple, list)) or not all(isinstance(n, str) for n in names)
                    or len(set(names)) != len(names) or not set(names) <= set(inputs)):
                raise ValidationError(f"{key} exige um subconjunto das entradas do fator")
            object.__setattr__(self, key, tuple(sorted(names)))
        if self.variant is not None:
            choice = self.variant
            if (not isinstance(choice, Mapping) or set(choice) != {"model", "rotation", "multipliers"}
                    or not isinstance(choice["model"], str) or choice["model"] not in _SUPPORTED
                    or self.search is not None or self.extractor != "pca"
                    or not isinstance(choice["rotation"], (list, tuple)) or len(choice["rotation"]) != 2
                    or not isinstance(choice["multipliers"], Mapping)
                    or not set(choice["multipliers"]) <= set(inputs)
                    or not all(isinstance(x, (int, float)) and -1 <= x <= 1 for x in choice["rotation"])
                    or not all(isinstance(x, (int, float)) and 0 <= x <= 2 for x in choice["multipliers"].values())):
                raise ValidationError("configuração conjunta do fator inválida")
            object.__setattr__(self, "variant", dict(choice, rotation=tuple(choice["rotation"]),
                                                     multipliers=dict(choice["multipliers"])))
        if isinstance(self.search, Mapping):
            object.__setattr__(self, "search", FactorSearchPolicy(**self.search))
        if self.search is not None and (
            not isinstance(self.search, FactorSearchPolicy) or self.extractor != "pca"
            or not set(self.search.input_weights) <= set(inputs)
        ):
            raise ValidationError("busca exige PCA e pesos das entradas do fator")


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
    if policy.factor_forecast != "seasonal" and consecutive.sum() >= 3:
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


def _linear_factor_scores(panel):
    """Gaussian one-factor maximum likelihood with diagonal uniquenesses."""
    values = panel.to_numpy()
    variance = np.mean(values**2, axis=0)
    _, singular, vectors = np.linalg.svd(values, full_matrices=False)
    # On standardized inputs the average variance is one. Initialize from the
    # signal above that average and keep uniqueness away from the boundary.
    signal = singular[0]**2 / len(values) - 1.
    if signal <= 1e-10:
        raise IneligibleModelError("análise fatorial sem variância comum identificável")
    loading = vectors[0] * np.sqrt(signal)
    floor = .01
    noise = np.maximum(variance - loading**2, floor)

    def posterior(current_loading, current_noise):
        precision = 1 + np.sum(current_loading**2 / current_noise)
        weights = current_loading / current_noise / precision
        return values @ weights, 1 / precision

    def likelihood(current_loading, current_noise):
        score, posterior_variance = posterior(current_loading, current_noise)
        error = values - score[:, None] * current_loading
        quadratic = np.sum(error**2 / current_noise, axis=1) + score**2
        log_det = np.log(current_noise).sum() - np.log(posterior_variance)
        return float(-.5 * (log_det + quadratic.mean() + values.shape[1] * np.log(2 * np.pi)))

    log_likelihood = likelihood(loading, noise)
    for iteration in range(1, 1001):
        score, posterior_variance = posterior(loading, noise)
        cross = values.T @ score / len(values)
        second_moment = np.mean(score**2) + posterior_variance
        loading = cross / second_moment
        noise = np.maximum(variance - loading * cross, floor)
        updated = likelihood(loading, noise)
        if abs(updated - log_likelihood) <= 1e-7 * (1 + abs(log_likelihood)):
            break
        log_likelihood = updated
    else:
        raise IneligibleModelError("análise fatorial não convergiu")
    if np.linalg.norm(loading) <= 1e-6:
        raise IneligibleModelError("análise fatorial sem variância comum identificável")

    # Choose the same orientation convention as PCA, with a tie-break on the
    # largest loading for a factor with balanced positive and negative signals.
    orientation = loading.sum()
    if abs(orientation) <= 1e-12:
        orientation = loading[np.argmax(np.abs(loading))]
    if orientation < 0:
        loading = -loading
    score, posterior_variance = posterior(loading, noise)
    return pd.Series(score, index=panel.index), {
        "core": tuple(panel.columns),
        "loadings": dict(zip(panel.columns, map(float, loading), strict=True)),
        "noise_variances": dict(zip(panel.columns, map(float, noise), strict=True)),
        "iterations": iteration,
        "mean_log_likelihood": updated,
        "posterior_variance": float(posterior_variance),
    }


def fit_common_factor(histories, cutoff, policy, *, engine=None, cache=None, rotation=(0., 0.), multipliers=None):
    """Fit the factor on a prefix and return the training series for its own component."""
    if policy.variant is not None:
        variant = policy.variant
        fixed = replace(policy, variant=None, factor_forecast="seasonal_ar1")
        key = ("basis", cutoff, tuple(variant["rotation"]), tuple(sorted(variant["multipliers"].items())))
        if cache is None or key not in cache:
            training, state = fit_common_factor(histories, cutoff, fixed, engine=engine,
                                                rotation=variant["rotation"], multipliers=variant["multipliers"])
            if cache is not None:
                cache[key] = training, state
        else:
            training, state = cache[key]
        state = dict(state, policy=asdict(policy), variant=variant)
        if state["loadings"]:
            family = variant["model"]
            if family != "seasonal_ar1":
                if engine is None or family not in engine.models.families:
                    raise IneligibleModelError(f"adaptador temporal indisponível: {family}")
                fit = _temporal_fit(engine, state, family)
                adapter_for(engine.models, fit.spec).forecast(fit, 24, seed=0)
                state["temporal_fit"] = {k: v for k, v in vars(fit).items() if k != "created_at"}
            state["temporal_model"] = family
        return training, state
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
        if name in policy.log_inputs:
            if np.any(series.values <= 0):
                raise ValidationError(f"{name}: diferenças logarítmicas exigem histórico estritamente positivo")
            delta = np.diff(np.log(series.values))
        else:
            delta = np.diff(series.values)
        if len(delta) < policy.min_overlap or np.std(delta) <= 1e-12:
            state["fallback"][name] = "poucas diferenças ou variação insuficiente"
            continue
        changes[name] = pd.Series(delta, index=series.timestamps[1:])
    if len(changes) < 2:
        if policy.search is not None:
            state["search"] = {"fallback": "menos de duas entradas elegíveis"}
        state["fallback"].update({name: "menos de duas entradas elegíveis" for name in changes})
        return prefixes, state

    if policy.search is not None:
        return select_direction(histories, cutoff, policy, engine, cache if cache is not None else {})
    panel = pd.DataFrame(changes).sort_index()
    if policy.extractor in {"pca", "factor_analysis"}:
        core = panel.dropna()
        # Short histories outside the core can still receive a coefficient below.
        minimum_series = 3 if policy.extractor == "factor_analysis" else 2
        columns = list(panel.columns)
        while len(core) < policy.min_overlap and len(columns) > minimum_series:
            columns.remove(min(columns, key=lambda name: (panel[name].count(), name)))
            core = panel[columns].dropna()
        label = "PCA" if policy.extractor == "pca" else "análise fatorial"
        if len(core) < policy.min_overlap:
            state["fallback"].update({name: f"sobreposição insuficiente para {label}" for name in changes})
            return prefixes, state
        core = core.loc[:, core.std(ddof=0) > 1e-12]
        if core.shape[1] < minimum_series:
            reason = (f"{label} exige ao menos {minimum_series} entradas variáveis no núcleo")
            state["fallback"].update({name: reason for name in changes})
            return prefixes, state
        center, scale = core.mean(), core.std(ddof=0)
        standardized = (core - center) / scale
        if policy.extractor == "pca":
            state["pca_core"] = tuple(core.columns)
            _, singular, vectors = np.linalg.svd(standardized.to_numpy(), full_matrices=False)
            weights = vectors[0] * (-1 if vectors[0].sum() < 0 else 1)
            state["rotation"] = rotation
            state["spectrum"] = tuple(map(float, singular[:4]))
            for axis, coordinate in enumerate(rotation, 1):
                if not coordinate:
                    continue
                if (axis >= len(singular) or singular[axis] <= 1e-8 * singular[0]
                        or any(abs(singular[axis] - singular[j]) <= 1e-6 * singular[0]
                               for j in (axis - 1, axis + 1) if j < len(singular))):
                    raise IneligibleModelError(f"PC{axis + 1} ausente ou ambíguo")
                direction = vectors[axis]
                sign = -1 if direction[np.argmax(np.abs(direction))] < 0 else 1
                weights = weights + coordinate * sign * direction
            if any(rotation):
                weights /= np.linalg.norm(weights)
            factor = standardized @ weights
            state["explained_variance"] = float(factor @ factor / (singular @ singular))
        else:
            try:
                factor, state["factor_analysis"] = _linear_factor_scores(standardized)
                params = state["factor_analysis"]
                weights = pd.Series(params["loadings"]) / pd.Series(params["noise_variances"])
                weights *= params["posterior_variance"]
            except IneligibleModelError as error:
                state["fallback"].update({name: str(error) for name in changes})
                return prefixes, state
    else:
        scale = (panel - panel.median()).abs().median()
        scale = scale.where(scale > 1e-12, panel.std(ddof=0))
        center, weights = panel.median(), None
        standardized = (panel - center) / scale
        factor = standardized.median(axis=1)[standardized.count(axis=1) >= 2]
    if len(factor) < policy.min_overlap or factor.std(ddof=0) <= 1e-12 or factor.index[-1] != cutoff:
        state["fallback"].update({name: "fator sem variação ou sem cobertura até o corte" for name in changes})
        return prefixes, state

    # Freeze the map from future observed differences to this origin's factor units.
    state["projection"] = {
        "center": center.to_dict(), "scale": scale.to_dict(),
        "weights": None if weights is None else dict(zip(center.index, weights, strict=True)),
        "offset": float(factor.mean()), "std": float(factor.std(ddof=0)),
    }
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
        if name in policy.level_inputs:
            state["fallback"][name] = "previsão direta em nível"
            continue
        state.setdefault("ols_loadings", {})[name] = loading
        loading *= (multipliers or {}).get(name, 1.)
        own = pair.delta.to_numpy() - loading * pair.factor.to_numpy()
        state["loadings"][name] = loading
        state.setdefault("overlap", {})[name] = len(pair)
        prefixes[name] = replace(prefixes[name], timestamps=pair.index, values=own)
    if multipliers is not None:
        correlations = {}
        for name in state["loadings"]:
            own = prefixes[name].values
            observed = state["factor_values"][-len(own):]
            correlations[name] = (float(np.corrcoef(own, observed)[0, 1])
                                  if np.std(own) > 1e-12 else None)
        state["own_factor_correlations"] = correlations
    if state["loadings"] and policy.factor_forecast == "engine":
        _select_temporal(engine, histories, state, policy, cache if cache is not None else {})
    return prefixes, state


def refit_selected_factor(engine, histories, cutoff, reference):
    """Keep the archived factor settings and refit their coefficients on this prefix."""
    policy = CommonFactorPolicy(**reference["policy"])
    active = set(reference["loadings"])
    if not active:
        return histories, None
    policy = replace(policy, level_inputs=tuple(set(policy.inputs) - active))
    choice = reference.get("search") or {}
    family = reference.get("temporal_model", policy.factor_forecast)
    if policy.variant is not None:
        training, state = fit_common_factor(histories, cutoff, policy, engine=engine)
    else:
        temporal = family if family in ("seasonal", "seasonal_ar1") else "seasonal_ar1"
        training, state = fit_common_factor(
            histories, cutoff, replace(policy, search=None, factor_forecast=temporal), engine=engine,
            rotation=choice.get("rotation", (0., 0.)), multipliers=choice.get("multipliers"),
        )
        if state["loadings"] and family not in ("seasonal", "seasonal_ar1"):
            fit = _temporal_fit(engine, state, family)
            state["temporal_fit"] = {key: value for key, value in vars(fit).items() if key != "created_at"}
        state["temporal_model"] = family
    if missing := active - state["loadings"].keys():
        raise IneligibleModelError("fator indisponível no corte para " + ", ".join(sorted(missing)))
    return training, state


def observed_factor(state, current, previous):
    """Apply a frozen extractor to a subsequent month, with no look-ahead."""
    projection = state["projection"]
    scores = []
    weights = projection["weights"]
    for name, center in projection["center"].items():
        if name not in current or name not in previous:
            return np.nan
        change = current[name] - previous[name]
        if name in state["policy"].get("log_inputs", ()):
            if min(current[name], previous[name]) <= 0:
                return np.nan
            change = np.log(current[name]) - np.log(previous[name])
        z = (change - center) / projection["scale"][name]
        scores.append(z if weights is None else z * weights[name])
    raw = np.median(scores) if weights is None else sum(scores)
    return float((raw - projection["offset"]) / projection["std"])


def advance_common_factor(engine, histories, cutoff, previous):
    """Project observed changes using the fitted basis, loadings and dynamics."""
    projection = previous["projection"]
    state = {**previous, "cutoff": cutoff,
             "parameter_cutoff": previous.get("parameter_cutoff", previous["cutoff"])}
    changes = {}
    for name in set(projection["center"]) | previous["loadings"].keys():
        series = histories[name]
        values = series.values
        if name in previous["policy"].get("log_inputs", ()):
            if np.any(values <= 0):
                return None
            values = np.log(values)
        changes[name] = pd.Series(np.diff(values), index=series.timestamps[1:])
    columns = list(projection["center"])
    standardized = (pd.DataFrame({n: changes[n] for n in columns}) - pd.Series(projection["center"]))
    standardized /= pd.Series(projection["scale"])
    if projection["weights"] is None:
        raw = standardized.median(axis=1).where(standardized.count(axis=1) >= 2).dropna()
    else:
        raw = standardized.dropna() @ pd.Series(projection["weights"])
    factor = ((raw - projection["offset"]) / projection["std"]).loc[:cutoff]
    if factor.empty or factor.index[-1] != cutoff or not np.isfinite(factor).all():
        return None
    state.update(factor_index=factor.index, factor_values=factor.to_numpy())
    if "temporal_fit" in previous:
        prior = ModelRun(**previous["temporal_fit"])
        try:
            series = TimeSeries(prior.series_id, factor.index, factor.to_numpy(), "ME")
            fit = update_fitted_state(engine, series, prior)
        except (IneligibleModelError, ValidationError):
            return None
        if fit is None:
            return None
        state["temporal_fit"] = {key: value for key, value in vars(fit).items() if key != "created_at"}
    training = dict(histories)
    for name, loading in state["loadings"].items():
        pair = pd.concat((changes[name].rename("delta"), factor.rename("factor")), axis=1, join="inner")
        gaps = np.flatnonzero(np.diff(_month_numbers(pair.index)) != 1)
        if len(gaps):
            pair = pair.iloc[gaps[-1] + 1:]
        if len(pair) < state["policy"]["min_overlap"] or pair.index[-1] != cutoff:
            return None
        training[name] = replace(histories[name], timestamps=pair.index,
                                 values=(pair.delta - loading * pair.factor).to_numpy())
    return training, state


def _temporal_fit(engine, state, family):
    dates = state["factor_index"]
    frequency = "ME" if dates[-1].is_month_end else "MS"
    series = TimeSeries("common_factor", dates, state["factor_values"], frequency)
    spec = _FACTOR_MODELS[family]
    return engine._make_run(series, spec)


def _factor_fold(engine, histories, policy, cutoff, target, rotation):
    # Refit even the standardization and the PCA basis inside the nested backtest.
    _, past = fit_common_factor(histories, cutoff, replace(policy, factor_forecast="seasonal_ar1", level_inputs=()),
                                rotation=rotation)
    if not past["loadings"]:
        return None
    current, previous = {}, {}
    for name in past["projection"]["center"]:
        series = histories[name]
        end = series.timestamps.searchsorted(target)
        if end == len(series.values) or series.timestamps[end] != target:
            return None
        current[name], previous[name] = series.values[end], series.values[end - 1]
    actual = observed_factor(past, current, previous)
    scores, errors = {}, {}
    seed = int(content_id("fold", cutoff).split("_")[-1][:8], 16)
    for family in policy.factor_candidates:
        if family != "seasonal_ar1" and family not in engine.models.families:
            errors[family] = "adaptador indisponível"
            continue
        try:
            if family == "seasonal_ar1":
                mean = factor_mean(past, pd.DatetimeIndex([target]), None)[0]
                distribution = EmpiricalDistribution(mean + past["innovations"][:, None])
            else:
                fit = _temporal_fit(engine, past, family)
                distribution = adapter_for(engine.models, fit.spec).forecast(fit, 1, seed=seed)
            scores[family] = float(sample_crps(distribution, np.array([actual]), seed=seed)[0])
        except IneligibleModelError as exc:
            errors[family] = str(exc)
    return cutoff, scores, errors


def _select_temporal(engine, histories, state, policy, cache):
    if engine is None:
        raise ValidationError("a seleção temporal exige um ForecastEngine")
    dates = state["factor_index"]
    folds = []
    recent = dates[-13:]
    for cutoff, target in zip(recent[:-1], recent[1:], strict=True):
        rotation = state.get("rotation", (0., 0.))
        key = ("temporal", cutoff, target, rotation)
        if key not in cache:
            try:
                cache[key] = _factor_fold(engine, histories, policy, cutoff, target, rotation)
            except IneligibleModelError:
                cache[key] = None
        if cache[key] is not None:
            folds.append(cache[key])
    scores, fits = {}, {}
    rejected = [{"cutoff": date, "family": family, "reason": reason}
                for date, _, failures in folds for family, reason in failures.items()]
    for family in policy.factor_candidates:
        if len(folds) >= 4 and all(family in row for _, row, _ in folds):
            try:
                if family != "seasonal_ar1":
                    fit = _temporal_fit(engine, state, family)
                    adapter_for(engine.models, fit.spec).forecast(fit, 24, seed=0)
                    fits[family] = fit
            except IneligibleModelError as exc:
                rejected.append({"cutoff": state["cutoff"], "family": family, "reason": str(exc)})
                continue
            scores[family] = float(np.mean([row[family] for _, row, _ in folds]))
    state["temporal_scores"] = scores
    state["temporal_rejections"] = tuple(rejected)
    state["temporal_origins"] = tuple(date for date, _, _ in folds)
    if scores:
        winner = min(scores, key=lambda name: (scores[name], name))
        state["temporal_model"] = winner
        if winner in fits:
            # The wall clock is not part of the reproducible composition identity.
            state["temporal_fit"] = {k: v for k, v in vars(fits[winner]).items() if k != "created_at"}
    else:
        state["temporal_model"] = "seasonal_ar1"
        state["temporal_fallback"] = ("menos de quatro origens" if len(folds) < 4
                                      else "nenhum candidato elegível em todas as origens")


def factor_distribution(engine, state, horizon):
    if "temporal_fit" in state:
        fit = ModelRun(**state["temporal_fit"])
        return adapter_for(engine.models, fit.spec).forecast(fit, horizon, seed=0)
    return None


def factor_mean(state, targets, distribution):
    if distribution is not None:
        return distribution.mean
    central = state["seasonal"][targets.month.to_numpy() - 1]
    deviation = state["factor_values"][-1] - state["seasonal"][state["cutoff"].month - 1]
    return central + deviation * state["rho"] ** np.arange(1, len(targets) + 1)


def mark_factor_fit(run, series, state, name):
    if name not in state.get("loadings", {}):
        return run
    return replace(run, model_run_id=content_id("factor_marginal", (run.model_run_id, series.values, state["loadings"][name])),
                   diagnostics={**run.diagnostics, "common_factor_residual": True,
                                "training_index": series.timestamps, "training_values": series.values})


def factor_paths(state, targets, n_paths, seed, name=None, balanced=False, distribution=None):
    if not state.get("loadings"):
        return None
    identifier = name if not state["policy"]["shared"] else None
    stream = int(content_id("factor_seed", (seed, state["cutoff"], identifier)).split("_")[-1][:16], 16)
    if distribution is not None:
        if balanced:
            return balanced_sample(distribution, n_paths, stream)
        return distribution.sample(n_paths, seed=stream)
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


def reconstruct_levels(own, factor, loading, last, *, logarithmic=False):
    changes = np.cumsum(own + loading * factor, axis=1)
    if not logarithmic:
        return last + changes
    with np.errstate(over="ignore", under="ignore"):
        levels = np.exp(np.log(last) + changes)
    if not np.all(np.isfinite(levels) & (levels > 0)):
        raise IneligibleModelError("reconstrução logarítmica fora da faixa numérica positiva")
    return levels
