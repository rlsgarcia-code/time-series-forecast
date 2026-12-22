"""Bounded rolling-origin tuning of one PCA direction and its exposures."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from math import isfinite

import numpy as np
import pandas as pd

from .contracts import IneligibleModelError, ValidationError


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x)


@dataclass(frozen=True)
class FactorSearchPolicy:
    coordinates: tuple[float, ...] = (-.25, 0., .25)
    sensitivity_grid: tuple[float, ...] = (0., .5, 1., 1.25)
    lookback: int = 12
    min_origins: int = 4
    horizon: int = 3
    rotation_penalty: float = .05
    sensitivity_penalty: float = .02
    input_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for name, required, lower in (("coordinates", 0., -1.), ("sensitivity_grid", 1., 0.)):
            grid = getattr(self, name)
            if (not isinstance(grid, (list, tuple)) or not 1 <= len(grid) <= 9
                    or not all(_number(x) and lower <= x <= (1 if lower < 0 else 2) for x in grid)
                    or required not in grid or len(set(grid)) != len(grid)):
                raise ValidationError(f"grade inválida em {name}, inclua {required}")
            object.__setattr__(self, name, tuple(sorted(map(float, grid))))
        if (not all(type(x) is int for x in (self.lookback, self.min_origins, self.horizon))
                or not 2 <= self.min_origins <= self.lookback or not 1 <= self.horizon <= 24
                or not all(_number(x) and x >= 0 for x in (self.rotation_penalty, self.sensitivity_penalty))
                or not isinstance(self.input_weights, Mapping)
                or not all(_number(x) and x > 0 for x in self.input_weights.values())):
            raise ValidationError("janela, penalidades ou pesos inválidos para a busca do fator")
        object.__setattr__(self, "input_weights", dict(self.input_weights))


def _losses(histories, origin, policy, engine, cache, rotation):
    """Use a common empirical own-change pilot to isolate the effect of the direction."""
    from .common_factor import factor_distribution, factor_mean, factor_paths, fit_common_factor

    search = policy.search
    fixed = replace(policy, search=None, level_inputs=())
    own, state = fit_common_factor(histories, origin, fixed, engine=engine, cache=cache, rotation=rotation)
    if not state["loadings"]:
        return {}
    h = search.horizon
    freq = histories[policy.inputs[0]].frequency
    targets = pd.date_range(origin, periods=h + 1, freq=freq)[1:]
    distribution = factor_distribution(engine, state, h)
    central = factor_mean(state, targets, distribution)
    draws = None
    grid = np.asarray(search.sensitivity_grid)[:, None]
    scores = {}
    for name, loading in state["loadings"].items():
        series = histories[name]
        end = series.timestamps.searchsorted(origin, side="right")
        if not series.timestamps[end:end + h].equals(targets):
            continue
        last, actual = series.values[end - 1], series.values[end:end + h]
        scale = np.mean(np.abs(np.diff(series.values[:end])))
        if scale <= 1e-12:
            continue
        # Recompute the entire own history for every candidate sensitivity.
        betas = grid * loading
        residuals = own[name].values + (loading - betas) * state["factor_values"][-len(own[name].values):]
        if name in policy.log_inputs:
            if draws is None or not policy.shared:
                draws = factor_paths(state, targets, 256, 17, name, balanced=True, distribution=distribution)
            # Independent empirical increments: E[exp(sum u)] = E[exp(u)]**h.
            # Integrate F over whole paths, preserving its temporal dependence.
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                own_log_mean = np.logaddexp.reduce(residuals, axis=1)[:, None] - np.log(residuals.shape[1])
                log_paths = (np.log(last) + betas[:, None, :] * np.cumsum(draws, axis=1)
                             + own_log_mean[:, None, :] * np.arange(1, h + 1))
                predicted = np.exp(log_paths).mean(axis=1)
        else:
            predicted = last + np.cumsum(residuals.mean(axis=1)[:, None] + betas * central, axis=1)
        loss = np.mean(np.abs(predicted - actual), axis=1) / scale
        scores[name] = np.where(np.isfinite(loss), loss, np.inf)
    return scores


def select_direction(histories, cutoff, policy, engine, cache):
    """Compare rotations on exactly the same observable prefix cells as PC1."""
    from .common_factor import fit_common_factor

    search = policy.search
    fixed = replace(policy, search=None)
    options = dict(engine=engine, cache=cache)
    training, state = fit_common_factor(histories, cutoff, fixed, **options)
    state["policy"] = asdict(policy)
    dates = state.get("factor_index", pd.DatetimeIndex([]))
    origins = dates[:-search.horizon][-search.lookback:]
    grid = np.asarray(search.sensitivity_grid)
    reference = list(grid).index(1.)
    scores, rejected = [], []

    def collect(rotation):
        by_name = {}
        for origin in origins:
            key = ("search", rotation, origin, search.horizon)
            if key not in cache:
                try:
                    cache[key] = _losses(histories, origin, policy, engine, cache, rotation)
                except IneligibleModelError as exc:
                    cache[key] = str(exc)
            result = cache[key]
            if isinstance(result, str):
                raise IneligibleModelError(result)
            for name, losses in result.items():
                by_name.setdefault(name, {})[origin] = losses
        return by_name

    diagnostics = {"scores": scores, "rejections": rejected, "rotation": (0., 0.),
                   "multipliers": {}, "origins": {}, "pilot": "empirical_level"}
    state["search"] = diagnostics
    if len(origins) < search.min_origins:
        diagnostics["fallback"] = "poucas origens completas"
        return training, state
    try:
        baseline = collect((0., 0.))
    except IneligibleModelError as exc:
        diagnostics["fallback"] = str(exc)
        return training, state
    paired = {name: tuple(rows) for name, rows in baseline.items() if len(rows) >= search.min_origins}
    diagnostics["origins"] = paired
    if not paired:
        diagnostics["fallback"] = "sobreposição insuficiente para a busca"
        return training, state
    for rotation in product(search.coordinates, repeat=2):
        try:
            if any(rotation):
                # An axis must be identifiable at issue time as well as in every fold.
                fit_common_factor(histories, cutoff, replace(fixed, factor_forecast="seasonal_ar1"),
                                  rotation=rotation)
            losses = collect(rotation)
            best, errors, weights = {}, {}, []
            for name, dates_for_input in paired.items():
                if not set(dates_for_input) <= losses.get(name, {}).keys():
                    raise IneligibleModelError(f"{name}: origens incomparáveis")
                mae = np.mean([losses[name][t] for t in dates_for_input], axis=0)
                cost = mae + search.sensitivity_penalty * (grid - 1.)**2
                idx = min(range(len(grid)), key=lambda i: (cost[i], abs(grid[i] - 1.), grid[i]))
                if not np.isfinite(cost[idx]):
                    raise IneligibleModelError(f"{name}: erro não finito")
                best[name] = float(grid[idx])
                errors[name] = float(cost[idx])
                weights.append(search.input_weights.get(name, 1.))
            penalty = search.rotation_penalty * sum(x*x for x in rotation)
            scores.append({"rotation": rotation, "multipliers": best, "cost_by_input": errors,
                           "objective": float(np.average(list(errors.values()), weights=weights) + penalty)})
        except IneligibleModelError as exc:
            rejected.append({"rotation": rotation, "reason": str(exc)})
    if not scores:
        diagnostics["fallback"] = "nenhuma direção elegível"
        return training, state
    winner = min(scores, key=lambda row: (row["objective"], sum(x*x for x in row["rotation"]), row["rotation"]))
    diagnostics.update(winner)
    diagnostics["selected_losses"] = {
        n: tuple(float(loss[search.sensitivity_grid.index(winner["multipliers"][n])])
                 for t, loss in rows.items() if t in paired[n])
        for n, rows in collect(winner["rotation"]).items() if n in paired
    }
    diagnostics["baseline_objective"] = float(np.average(
        [np.mean([baseline[n][t][reference] for t in dates_]) for n, dates_ in paired.items()],
        weights=[search.input_weights.get(n, 1.) for n in paired],
    ))
    training, state = fit_common_factor(histories, cutoff, fixed, **options,
                                        rotation=winner["rotation"], multipliers=winner["multipliers"])
    state.update(policy=asdict(policy), search=diagnostics)
    return training, state
