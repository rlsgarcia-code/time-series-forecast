import numpy as np
import pandas as pd
import pytest

from examples.memory_repository import MemoryRepository
from time_series_lab import (
    AR1Spec, BacktestConfig, CandidatePolicy, CompositionPolicy, ConstantSpec,
    EmpiricalLevelSpec, ForecastEngine, HierarchyNode, HierarchyVersion,
    MonthlyWorkflow, ThresholdRisk, ValidationError, open_engine,
)


BACKTEST = BacktestConfig(12, horizon=24, step=2)
CANDIDATES = CandidatePolicy(max_candidates=4, garch="never", markov_switching="never")
COMPOSITION = CompositionPolicy(preselect_top_k=1, max_combinations=2, n_backtest_paths=100,
                                coverage_range=None)


def test_univariate_backtest_rejects_rank_deficient_origins_and_preserves_zeros():
    engine = ForecastEngine(repository=MemoryRepository())
    dates = pd.date_range("2024-01-31", periods=8, freq="ME", tz="UTC")
    engine.variable("x", pd.Series([0., 0., 0., 0., 4., 0., 2., 0.], index=dates))
    report = engine.backtest("x", [AR1Spec(), EmpiricalLevelSpec()], BacktestConfig(4, horizon=24))
    assert {row["origin"] for row in report.rejections} == {4, 5}
    empirical = next(score for score in report.scores if score.by_horizon[1]["n"] == 4)
    assert [empirical.by_horizon[h]["n"] for h in (1, 4, 24)] == [4, 1, 0]
    run = engine.fit("x", EmpiricalLevelSpec())
    forecast = engine.forecast("x", horizon=24, model_ref=run.model_run_id)
    np.testing.assert_array_equal(forecast.distribution.cdf(0), np.full(24, .75))
    assert set(np.unique(forecast.distribution.paths)) == {0., 2., 4.}
    assert engine.assess_risk(forecast, ThresholdRisk(0, direction="below")).marginal_probability[0] == 0
    with pytest.raises(ValidationError, match="vetor finito"):
        engine.variable("missing", pd.Series([0., np.nan], index=dates[:2]))


def test_composition_scores_outputs_on_their_own_calendar_and_keeps_dependence_finite():
    engine = ForecastEngine(repository=MemoryRepository())
    dates = pd.date_range("2023-01-31", periods=23, freq="ME", tz="UTC")
    rng = np.random.default_rng(45)
    long = engine.variable("long", pd.Series(rng.normal(size=23), index=dates))
    late = engine.variable("late", pd.Series([0., 0., 0., 4., 0., 2., 0.], index=dates[-7:]))
    zero = engine.variable("zero", pd.Series(0., index=dates[-2:]))
    unseen = engine.variable("unseen", pd.Series(0., index=dates[-1:]))
    outputs = {"long": long, "intermittent": late, "zero": zero, "unseen": unseen,
               "total": long + late + zero + unseen}
    run = engine.backtest_expression(outputs, backtest=BACKTEST, candidate_policy=CANDIDATES, policy=COMPOSITION)
    winner = next(score for score in run.scores if score["specifications"] ==
                  {name: repr(spec) for name, spec in run.selected_specs.items()})
    scores = winner["by_output"]
    assert scores["long"]["by_horizon"][1]["n"] == 6
    assert 0 < scores["intermittent"]["by_horizon"][1]["n"] < 6
    assert scores["zero"]["by_horizon"][1]["n"] == 1 and scores["zero"]["crps"] == 0
    assert scores["long"]["by_horizon"][24] == {"n": 0}
    assert {"total", "unseen"}.isdisjoint(scores)
    assert run.selected_specs["zero"] == run.selected_specs["unseen"] == ConstantSpec()
    assert any(row["input"] == "late" and row["family"] == "ar1" and row["fallback"] == "constant"
               for row in run.rejections)
    assert all(engine.get_model_run(run.selected_model_runs[name]).diagnostics["nobs"] >= n
               for name, n in {"long": 22, "late": 6}.items())
    forecast = engine.compose(outputs, model_ref=run, horizon=24, n_paths=128)
    assert len(forecast.targets) == 24
    assert np.isfinite(forecast.dependency.realized_rank_correlation).all()
    np.testing.assert_array_equal(forecast.distributions["zero"].variance, np.zeros(24))
    np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["long"] + forecast.paths["intermittent"])
    assert engine.get_backtest_metrics(forecast, output="total")["reason"] == "output_not_scored"


def test_all_zero_workflow_can_start_before_backtest_and_transitions_after_first_occurrence(tmp_path):
    path = tmp_path / "forecast.sqlite3"
    dates = pd.date_range("2024-01-31", periods=4, freq="ME", tz="UTC")
    tree = HierarchyVersion((HierarchyNode("leaf", None, "leaf", "y", "identity", "1"),))
    formulas = {("identity", "1"): lambda x: x["x"]}
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        baseline = app.start_workflow("sparse", tree, {"x": pd.Series([0.], index=dates[:1])},
                                      backtest=BACKTEST, candidate_policy=CANDIDATES, composition_policy=COMPOSITION,
                                      n_paths=300)
        assert app.get_backtest_metrics("sparse", output="y")["reason"] == "no_archived_scores"
        assert engine.get_model_run(baseline.selected_model_runs["x"]).spec == ConstantSpec()
        diagnostics = engine.diagnose("sparse/x", model_ref=baseline.selected_model_runs["x"])
        assert diagnostics.residuals.tolist() == [0.]
        assert diagnostics.conditional_variance.tolist() == [0.]
        on_target = app.close_month("sparse", dates[1], {"x": 0.}, {})
        assert on_target["scores"][0]["pit"] == .5
        assert on_target["scores"][0]["z"] == 0.
        assert on_target["scores"][0]["signals"] == ()
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        changed = app.close_month("sparse", dates[2], {"x": 9.}, {})
        assert "point_anomaly" in changed["scores"][0]["signals"]
        assert changed["scores"][0]["attribution"]["error"]["contributions"] == {"x": 9.}
        latest = app.get_latest_forecast("sparse")
        selected = engine.get_composition_run(latest.metadata["selection_run_id"])
        fitted = engine.get_composition_run(latest.composition_run_id)
        assert selected.selected_specs["x"] == ConstantSpec()
        assert fitted.selected_specs["x"] == EmpiricalLevelSpec()
        assert set(np.unique(latest.input_paths["x"])) == {0., 9.}
        assert len(latest.targets) == 24
        replay = app.close_month("sparse", dates[2], {"x": 9.}, {})
        assert replay == {**changed, "idempotent_replay": True}
        snapshot = app.get_actuals_as_of("sparse")["x"]
        snapshot.loc[dates[2]] = 0.
        receipt = app.reload_history("sparse", batch_id="remove-spurious-occurrence",
                                     available_at=dates[2], histories={"x": snapshot}, known_actuals={})
        reverted = app.get_latest_forecast("sparse")
        assert receipt["retroactive"] and receipt["closed_month"] is None
        assert engine.get_model_run(reverted.selected_model_runs["x"]).spec == ConstantSpec()
        np.testing.assert_array_equal(reverted.paths["y"], np.zeros((300, 24)))


def test_invalid_formula_still_fails_composed_backtest():
    engine = ForecastEngine(repository=MemoryRepository())
    dates = pd.date_range("2024-01-31", periods=13, freq="ME", tz="UTC")
    zero = engine.variable("zero", pd.Series(0., index=dates))
    with pytest.raises(ValidationError, match="produziu forma/valores inválidos"):
        engine.backtest_expression(1 / zero, backtest=BACKTEST, policy=COMPOSITION)
