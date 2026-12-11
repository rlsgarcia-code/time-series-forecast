from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from examples.memory_repository import MemoryRepository
from time_series_lab import ComposedForecast, DependencyDiagnostics, EmpiricalDistribution, ForecastEngine, ValidationError
from time_series_lab.composition import collect_leaves, evaluate_outputs


@pytest.fixture
def engine():
    return ForecastEngine(repository=MemoryRepository())


def _forecast(expression, paths):
    matrices = {name: np.asarray(path, dtype=float) for name, path in paths.items()}
    shape = next(iter(matrices.values())).shape
    leaves = collect_leaves({"y": expression})
    leaf_values = {leaf.expression_id: (np.full(shape, leaf.source) if leaf.mode == "constant" else matrices[name])
                   for name, leaf in leaves.items()}
    output = evaluate_outputs({"y": expression}, leaf_values)["y"]
    return ComposedForecast(
        "f-1", "run-1", pd.date_range("2026-01-31", periods=shape[1], freq="ME", tz="America/Bahia"),
        {"y": EmpiricalDistribution(output)}, {"y": expression.expression_id}, {}, {},
        DependencyDiagnostics((), np.eye(0), 0, 1, False, "teste"), input_paths=matrices,
    )


def test_exact_shapley_shares_interaction_and_uses_aligned_paths(engine):
    x = engine.variable("x", 0, mode="known")
    y = engine.variable("y", 0, mode="known")
    z = engine.variable("z", 0, mode="known")
    expression = x * y + z + 10
    forecast = _forecast(expression, {"x": [[1, 2], [2, 4]], "y": [[2, 3], [4, 5]], "z": [[3, 10], [4, 10]]})
    engine.repository.save_composed_forecast(forecast)
    report = engine.explain_projection(
        "f-1", expression, output="y", period="2026-02-28", baseline={"x": 1, "y": 2, "z": 4},
    )
    assert report.forecast_mean == 33  # E[XY] = 13, enquanto E[X] * E[Y] = 12.
    assert report.baseline_mean == 16
    assert report.contributions == pytest.approx({"x": 6.5, "y": 4.5, "z": 6.0})
    assert report.reconciliation_error == pytest.approx(0)
    assert report.horizon == 2 and report.target == forecast.targets[1]
    assert report.method == "exact" and report.n_permutations is None


def test_shapley_uses_full_context_for_vectorized_transforms(engine):
    x = engine.variable("x", 0, mode="known")
    expression = engine.transform(
        "acumulado", lambda values: values.cumsum(axis=1), x, version="1",
    )
    forecast = _forecast(expression, {"x": [[3, 7], [5, 9]]})
    report = engine.explain_projection(forecast, expression, output="y", period=2, baseline={"x": 2})
    assert report.forecast_mean == 12
    assert report.baseline_mean == 6
    assert report.contributions == {"x": 6}
    error = engine.explain_projection_error(forecast, expression, output="y", period=2, actuals={"x": 11})
    assert error.actual == 11
    assert error.forecast_mean == 12
    assert error.replaced_mean == 15
    assert error.context_gap == -4
    assert error.contributions == {"x": 3}
    assert error.error == -1 and error.reconciliation_error == 0


def test_signed_error_assigns_interactions_and_accounts_for_covariance(engine):
    x = engine.variable("x", 0, mode="known")
    y = engine.variable("y", 0, mode="known")
    expression = x * y
    forecast = _forecast(expression, {"x": [[2], [4]], "y": [[3], [5]]})
    error = engine.explain_projection_error(forecast, expression, output="y", period=1,
                                            actuals={"x": 4, "y": 2})
    assert error.forecast_mean == 13
    assert error.actual == error.replaced_mean == 8
    assert error.error == -5
    assert error.contributions == {"x": 2.5, "y": -7.5}
    assert error.context_gap == error.reconciliation_error == 0

    at_means = engine.explain_projection_error(forecast, expression, output="y", period=1,
                                               actuals={"x": 3, "y": 4})
    assert at_means.error == -1
    assert at_means.contributions == {"x": -.5, "y": -.5}


def test_permutation_shapley_is_reproducible_and_reconciles(engine):
    inputs = [engine.variable(f"x{i}", 0, mode="known") for i in range(9)]
    expression = sum(inputs)
    baseline = {leaf.name: 0 for leaf in inputs}
    forecast = _forecast(expression, {leaf.name: [[i], [i + 2]] for i, leaf in enumerate(inputs)})
    options = dict(output="y", period=1, baseline=baseline, seed=7, n_permutations=16)
    report = engine.explain_projection(forecast, expression, **options)
    assert report == engine.explain_projection(forecast, expression, **options)
    assert report.method == "permutation" and report.n_permutations == 16
    assert report.contributions == {leaf.name: i + 1 for i, leaf in enumerate(inputs)}
    assert report.reconciliation_error == pytest.approx(0)


def test_equal_reference_has_zero_contribution(engine):
    x = engine.variable("x", 0, mode="known")
    forecast = _forecast(x, {"x": [[5], [5]]})
    report = engine.explain_projection(forecast, x, output="y", period=1, baseline={"x": 5})
    assert report.contributions == {"x": 0}
    assert report.baseline_mean == report.forecast_mean == 5


def test_projection_attribution_rejects_missing_or_invalid_references(engine):
    x = engine.variable("x", 0, mode="known")
    expression = 1 / x
    forecast = _forecast(expression, {"x": [[1], [2]]})
    options = dict(output="y", period=1)
    for baseline, pattern in [({}, "faltantes"), ({"x": np.nan}, "finito"),
                              ({"x": 2, "wrong": 2}, "desconhecidas"), ({"x": 0}, "referência inválida")]:
        with pytest.raises(ValidationError, match=pattern):
            engine.explain_projection(forecast, expression, baseline=baseline, **options)
    with pytest.raises(ValidationError, match="period"):
        engine.explain_projection(forecast, expression, output="y", period=0, baseline={"x": 1})
    with pytest.raises(ValidationError, match="expressão"):
        engine.explain_projection(forecast, x, baseline={"x": 1}, **options)
    with pytest.raises(ValidationError, match="arquivada"):
        engine.explain_projection(replace(forecast, input_paths={}), expression, baseline={"x": 1}, **options)
