"""Shapley attribution of a composed forecast and its realized error."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import comb, fsum, isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np
import pandas as pd

from .composition import ComposedForecast, ForecastVariable, collect_leaves, evaluate_outputs
from .contracts import ValidationError


_EXACT_LIMIT = 8


@dataclass(frozen=True)
class ProjectionAttribution:
    """Contribuições na unidade da saída, relativas à referência das entradas."""

    forecast_id: str
    output: str
    target: pd.Timestamp
    horizon: int
    baseline_values: Mapping[str, float]
    baseline_mean: float
    forecast_mean: float
    contributions: Mapping[str, float]
    method: Literal["exact", "permutation"]
    n_paths: int
    n_permutations: int | None
    seed: int | None

    @property
    def delta(self) -> float:
        return self.forecast_mean - self.baseline_mean

    @property
    def reconciliation_error(self) -> float:
        return self.delta - fsum(self.contributions.values())


@dataclass(frozen=True)
class ProjectionErrorAttribution:
    """Atribuição do erro assinado (realizado menos média publicada)."""

    forecast_id: str
    output: str
    target: pd.Timestamp
    horizon: int
    actual_values: Mapping[str, float]
    actual: float
    forecast_mean: float
    replaced_mean: float
    contributions: Mapping[str, float]
    method: Literal["exact", "permutation"]
    n_paths: int
    n_permutations: int | None
    seed: int | None

    @property
    def error(self) -> float:
        return self.actual - self.forecast_mean

    @property
    def context_gap(self) -> float:
        return self.actual - self.replaced_mean

    @property
    def reconciliation_error(self) -> float:
        return self.error - self.context_gap - fsum(self.contributions.values())


def _target_position(targets: pd.DatetimeIndex, period: int | str | pd.Timestamp) -> int:
    if isinstance(period, Integral) and not isinstance(period, bool):
        if 1 <= period <= len(targets):
            return int(period) - 1
    elif not isinstance(period, (Real, bool)):
        try:
            target = pd.Timestamp(period)
            target = (target.tz_localize(targets.tz, ambiguous="NaT", nonexistent="NaT")
                      if target.tz is None else target.tz_convert(targets.tz))
            if pd.notna(target):
                return int(targets.get_loc(target))
        except (TypeError, ValueError, KeyError):
            pass
    raise ValidationError("period deve ser um alvo do forecast ou horizonte de 1 até o número de alvos")


def _shapley_exact(value, n_inputs):
    weights = [1 / (n_inputs * comb(n_inputs - 1, size)) for size in range(n_inputs)]
    return [
        fsum(weights[mask.bit_count()] * (value(mask | bit) - value(mask))
             for mask in range(1 << n_inputs) if not mask & bit)
        for bit in (1 << i for i in range(n_inputs))
    ]


def _shapley_permutations(value, n_inputs, n_permutations, seed):
    rng = np.random.default_rng(seed)
    effects = np.zeros(n_inputs)
    for _ in range(n_permutations):
        mask, before = 0, value(0)
        for index in rng.permutation(n_inputs):
            mask |= 1 << int(index)
            after = value(mask)
            effects[index] += (after - before) / n_permutations
            before = after
    return effects


def explain_projection(
    forecast: ComposedForecast,
    expression: ForecastVariable,
    *,
    output: str,
    period: int | str | pd.Timestamp,
    baseline: Mapping[str, float],
    n_permutations: int,
    seed: int,
) -> ProjectionAttribution:
    report = _attribute(forecast, expression, output=output, period=period, reference=baseline,
                        n_permutations=n_permutations, seed=seed, to_realized=False)
    return ProjectionAttribution(
        baseline_values=report["reference_values"], baseline_mean=report["reference_mean"],
        **report["common"],
    )


def explain_projection_error(
    forecast: ComposedForecast,
    expression: ForecastVariable,
    *,
    output: str,
    period: int | str | pd.Timestamp,
    actuals: Mapping[str, float],
    n_permutations: int,
    seed: int,
    actual: float | None = None,
) -> ProjectionErrorAttribution:
    report = _attribute(forecast, expression, output=output, period=period, reference=actuals,
                        n_permutations=n_permutations, seed=seed, to_realized=True)
    values = report["reference_values"]
    if actual is None:
        leaves = collect_leaves({output: expression})
        point = {leaf.expression_id: np.array([[values[name] if name in values else leaf.source]])
                 for name, leaf in leaves.items()}
        actual = float(evaluate_outputs({output: expression}, point)[output][0, 0])
    if not isinstance(actual, Real) or isinstance(actual, (bool, np.bool_)) or not isfinite(actual):
        raise ValidationError("realizado da saída deve ser finito")
    return ProjectionErrorAttribution(
        actual_values=values, actual=float(actual), replaced_mean=report["reference_mean"],
        **report["common"],
    )


def _attribute(forecast, expression, *, output, period, reference, n_permutations, seed, to_realized):
    if output not in forecast.distributions:
        raise ValidationError(f"saída ausente no forecast: {output}")
    if not isinstance(expression, ForecastVariable) or forecast.expression_ids[output] != expression.expression_id:
        raise ValidationError("a expressão informada difere da saída publicada")
    position = _target_position(forecast.targets, period)
    if not forecast.input_paths:
        raise ValidationError("previsão arquivada sem trajetórias de entrada; publique uma nova previsão para atribuir")
    leaves = collect_leaves({output: expression})
    drivers = {name: leaf for name, leaf in sorted(leaves.items()) if leaf.mode != "constant"}
    field = "actuals" if to_realized else "baseline"
    if not isinstance(reference, Mapping):
        raise ValidationError(f"{field} deve mapear nomes de entradas a valores")
    missing = drivers.keys() - reference.keys()
    unknown = reference.keys() - forecast.input_paths.keys()
    if missing or unknown:
        raise ValidationError(f"{field} incompatível; faltantes={sorted(missing)}, desconhecidas={sorted(unknown, key=str)}")
    reference_values = {}
    for name in drivers:
        value = reference[name]
        if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or not isfinite(value):
            raise ValidationError(f"{field} de {name} deve ser um número finito")
        reference_values[name] = float(value)
    if (not isinstance(n_permutations, Integral) or isinstance(n_permutations, bool)
            or not 1 <= n_permutations <= 4096):
        raise ValidationError("n_permutations deve ser um inteiro entre 1 e 4096")

    distribution = forecast.distributions[output]
    positionwise = _is_positionwise(expression)
    column = 0 if positionwise else position
    shape = (len(distribution.paths), 1) if positionwise else distribution.paths.shape
    fixed = {leaf.expression_id: np.full(shape, float(leaf.source))
             for leaf in leaves.values() if leaf.mode == "constant"}
    inputs = {}
    for name, leaf in drivers.items():
        if name not in forecast.input_paths:
            raise ValidationError(f"trajetórias de entrada ausentes para {name}")
        published = forecast.input_paths[name]
        if positionwise:
            published = published[:, position:position + 1]
        if np.all(published[:, column] == reference_values[name]):
            fixed[leaf.expression_id] = published
            continue
        replacement = published.copy()
        replacement[:, column] = reference_values[name]
        inputs[name] = (leaf.expression_id, published, replacement)

    def evaluate(mask):
        values = {expression_id: replacement if mask & (1 << i) else published
                  for i, (expression_id, published, replacement) in enumerate(inputs.values())}
        return evaluate_outputs({output: expression}, fixed | values)[output]

    full_mask = (1 << len(inputs)) - 1
    expected = distribution.paths[:, position:position + 1] if positionwise else distribution.paths
    if not np.allclose(evaluate(0), expected, rtol=1e-10, atol=1e-12):
        raise ValidationError("a fórmula reavaliada difere das trajetórias publicadas; confira sua versão")
    forecast_mean = float(distribution.mean[position])

    @lru_cache(maxsize=256)
    def coalition_mean(mask):
        if mask == 0:
            return forecast_mean
        try:
            return float(evaluate(mask)[:, column].mean())
        except ValidationError as exc:
            names = [name for i, name in enumerate(inputs) if mask & (1 << i)]
            raise ValidationError(f"referência inválida para a combinação {names}: {exc}") from exc

    exact = len(inputs) <= _EXACT_LIMIT
    effects = (_shapley_exact(coalition_mean, len(inputs)) if exact else
               _shapley_permutations(coalition_mean, len(inputs), n_permutations, seed))
    contributions = dict.fromkeys(drivers, 0.0)
    direction = 1 if to_realized else -1
    contributions.update((name, direction * float(effect)) for name, effect in zip(inputs, effects, strict=True))
    return {
        "reference_values": reference_values, "reference_mean": coalition_mean(full_mask),
        "common": {
            "forecast_id": forecast.forecast_id, "output": output,
            "target": forecast.targets[position], "horizon": position + 1, "forecast_mean": forecast_mean,
            "contributions": contributions, "method": "exact" if exact else "permutation",
            "n_paths": len(distribution.paths), "n_permutations": None if exact else int(n_permutations),
            "seed": None if exact else seed,
        },
    }


def _is_positionwise(expression):
    pending, visited = [expression], set()
    while pending:
        node = pending.pop()
        if node.expression_id in visited:
            continue
        if node.kind == "transform" and node.function is not identity:
            return False
        visited.add(node.expression_id)
        pending.extend(node.operands)
    return True


def identity(values):
    """Identity wrapper used to register monthly formula names and versions."""
    return values
