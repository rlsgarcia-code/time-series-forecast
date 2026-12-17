from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from examples.replay_monthly import ALTERNATIVE, initialize, synthetic
from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, ConstantSpec, EmpiricalLevelSpec,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, MonthlyWorkflow, PublicationPolicy,
    ReplayPolicy, ValidationError, calibrate_intervals, open_engine,
)


def monthly_series():
    x = synthetic()
    rng = np.random.default_rng(342)
    return {"x": x, "y": 2 + .01 * pd.Series(rng.normal(size=len(x)), index=x.index),
            "z": 3 + .01 * pd.Series(rng.normal(size=len(x)), index=x.index)}


def start(engine, series, policy, *, n=50, only_x=True, combinations=32, top_k=2, declarations=None):
    names = sorted(series)
    hierarchy = HierarchyVersion((HierarchyNode("r", None, "total", "total"),) + tuple(
        HierarchyNode(name, "r", "leaf", name, name, "1") for name in names
    ))
    formulas = {(name, "1"): (lambda v, n=name: v[n]) for name in names}
    app = MonthlyWorkflow(engine, formulas=formulas)
    forecast = app.start_workflow(
        "demo", hierarchy, {name: s.iloc[:n] for name, s in series.items()}, n_paths=500, seed=11,
        backtest=BacktestConfig(30, horizon=24, seed=11),
        input_policies=declarations if declarations is not None else {
            name: InputCandidatePolicy((AR1Spec(), EmpiricalLevelSpec()))
            for name in names if not only_x or name != "x"
        },
        composition_policy=CompositionPolicy(dependency="independent", n_backtest_paths=100, coverage_range=None,
                                            preselect_top_k=top_k, max_combinations=combinations),
        publication_policy=policy,
    )
    return app, forecast, formulas


def close(app, series, i):
    return app.close_month("demo", series["x"].index[i], {k: s.iloc[i] for k, s in series.items()}, {})


@pytest.mark.parametrize("prior", [0., 2.])
def test_constant_activates_with_policy_and_one_attempt(tmp_path, prior):
    series = monthly_series()
    series["x"] = pd.Series(prior, index=series["x"].index)
    series["x"].iloc[50] = prior + 4.
    # The checked input is distinct from the one that loses eligibility.
    policy = PublicationPolicy(inputs={"y": {"finite": True}}, max_candidate_attempts=1,
                               allow_qualified_alternatives=False)
    path = tmp_path / "operational.sqlite"
    with open_engine(path) as engine:
        app, initial, formulas = start(engine, series, policy)
        champion = engine.get_composition_run(initial.metadata["selection_run_id"])
        assert champion.selected_specs["x"] == ConstantSpec()
        assert {a["specs"]["x"] for a in champion.search_diagnostics["alternatives"]} == {ConstantSpec()}
        result = close(app, series, 50)
        publication = result["publication"]
        assert publication["status"] == "published_with_alternative"
        assert publication["attempts"][0]["evidence"] == "eligibility_fallback"
        assert publication["attempts"][0]["rejections"][0]["input"] == "x"
        assert publication["substitutions"][0]["cause"] == "ineligible_model"
        forecast = app.get_latest_forecast("demo")
        assert set(np.unique(forecast.input_paths["x"])) == {prior, prior + 4.}
        assert len(forecast.targets) == 24
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["x"] + forecast.paths["y"] + forecast.paths["z"])
        assert app.get_backtest_metrics("demo", output="total")["reason"] == "no_archived_scores"
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        assert close(app, series, 50)["idempotent_replay"]
        second = close(app, series, 51)
        assert second["previous_forecast_id"] == forecast.forecast_id
        assert second["publication"]["selection_run_id"] == champion.composition_run_id
        assert second["publication"]["review_recommended"]
        assert np.all(engine.get_composed_forecast(initial.forecast_id).input_paths["x"] == prior)


def test_directed_search_recovers_h2_and_h1_with_two_attempts():
    series = monthly_series()
    with open_engine(":memory:") as engine:
        app, initial, _ = start(engine, series, replace(ALTERNATIVE, max_candidate_attempts=2), only_x=False)
        for i, horizon in ((50, 2), (51, 1)):
            p = close(app, series, i)["publication"]
            assert p["status"] == "published_with_alternative"
            assert len(p["attempts"]) == 2
            violations = p["attempts"][0]["violations"]
            assert any(v["input"] == "x" and v["target"] == series["x"].index[52]
                       and v["horizon"] == horizon for v in violations)
            effective = engine.get_composition_run(p["attempts"][1]["composition_run_id"]).selected_specs
            baseline = engine.get_composition_run(initial.metadata["selection_run_id"]).selected_specs
            assert effective["x"].family == "empirical_level"
            assert {name for name in baseline if baseline[name] != effective[name]} == {"x"}


def test_local_search_evaluates_a_combination_that_was_never_archived():
    series = {"x": synthetic()}
    with open_engine(":memory:") as engine:
        policy = replace(ALTERNATIVE, max_candidate_attempts=3, max_local_candidates=2)
        app, initial, _ = start(engine, series, policy, only_x=False, combinations=1, top_k=1)
        assert engine.get_model_run(initial.selected_model_runs["x"]).spec.family == "ar1"
        p = close(app, series, 50)["publication"]
        assert p["qualified_alternatives"] == 0
        assert p["status"] == "published_with_alternative"
        validation = p["attempts"][1]["current_qualification"]
        assert validation["qualified"] and validation["origins_h1"] >= policy.min_origins
        metrics = app.get_backtest_metrics("demo", output="total")
        assert metrics["metrics_run_id"] == validation["comparison_run_id"]
        assert metrics["metrics"] is not None


def test_calendar_accumulation_and_later_actuals_do_not_affect_issue():
    with open_engine(":memory:") as engine:
        app = initialize(engine)
        series = {"x": synthetic()}
        for i in range(50, 56):
            close(app, series, i)
        base = {"workflow_id": "demo", "policies": {"candidate": ReplayPolicy(ALTERNATIVE)},
                "end": "2025-04-30", "output": "total", "fiscal_year_end_month": 6}
        before = app.replay(**base)
        after = app.replay(**base, evaluation_end="2025-08-31")
        assert before.publications.forecast_id.tolist() == after.publications.forecast_id.tolist()
        windows = after.cells.query("kind == 'cumulative'")
        assert windows.horizon.tolist() == [4, 3, 2]
        assert windows.actual.notna().all() and before.cells.query("kind == 'cumulative'").actual.isna().all()
        assert np.all(windows.observed_sequence > windows.sequence)
        keys = ["cutoff", "target", "output", "kind", "first_horizon", "horizon"]
        reference = after.cells[keys + ["mean"]].copy()
        reference["mean"] += 1
        paired = after.compare_reference(reference)
        np.testing.assert_allclose(paired.loc[paired.paired, "reference_error"],
                                   paired.loc[paired.paired, "error"] - 1)
        ranked = after.select_policy(output="total", min_publication_rate=1., min_h1=1, min_cumulative=1)
        assert bool(ranked.iloc[0].eligible)
        assert not after.select_policy(output="total", min_publication_rate=1., min_h1=1,
                                       min_cumulative=4).eligible.any()


def test_signed_calibration_uses_only_recent_disclosed_realizations():
    rows = pd.DataFrame([dict(policy="p", output="y", kind="point", horizon=1, cutoff=i,
                              sequence=i, observed_sequence=i+1, upper=4., lower=-4.,
                              actual=20. if i == 0 else 0.) for i in range(21)])
    result = calibrate_intervals(rows, min_samples=19, lookback=19, allow_shrink=True)
    assert result.iloc[19].offset == 16.
    assert result.iloc[20].offset == -4.
    assert result.iloc[20].calibrated_lower == result.iloc[20].calibrated_upper == 0.
    with pytest.raises(ValidationError, match="lookback"):
        calibrate_intervals(rows, min_samples=19, lookback=1)


def test_two_ineligible_entries_and_one_contract_violation_can_be_resolved_in_the_same_cut(tmp_path):
    series = monthly_series()
    for name in ("y", "z"):
        series[name].iloc[:50] = 0.
        series[name].iloc[50] = 3.
    with open_engine(tmp_path / "mixed.sqlite") as engine:
        policy = replace(ALTERNATIVE, max_candidate_attempts=2, max_local_candidates=1, min_coverage=0.)
        declared = {"x": InputCandidatePolicy((AR1Spec(), EmpiricalLevelSpec()))}
        app, initial, _ = start(engine, series, policy, combinations=1, declarations=declared)
        original = engine.get_composition_run(initial.metadata["selection_run_id"])
        assert original.selected_specs["y"].family == original.selected_specs["z"].family == "constant"
        p = close(app, series, 50)["publication"]
        assert p["status"] == "published_with_alternative"
        first = p["attempts"][0]
        assert {r["input"] for r in first["rejections"]} == {"y", "z"}
        assert any(v["input"] == "x" for v in first["violations"])
        assert p["attempts"][1]["current_qualification"]["qualified"]
        assert p["selection_run_id"] == original.composition_run_id
        forecast = app.get_latest_forecast("demo")
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["x"] + forecast.paths["y"] + forecast.paths["z"])


def test_reload_can_recover_an_ineligible_model_at_same_cutoff():
    series = monthly_series()
    series["x"].iloc[:50] = 0.
    with open_engine(":memory:") as engine:
        policy = PublicationPolicy(inputs={"x": {"mean_min": 0}}, max_candidate_attempts=1)
        app, initial, _ = start(engine, series, policy)
        histories = {name: value.iloc[:50].copy() for name, value in series.items()}
        histories["x"].iloc[-1] = 3.
        reload = app.reload_history("demo", batch_id="revision", available_at=series["x"].index[49],
                                    histories=histories, known_actuals={})
        assert reload["republished"]
        assert reload["publication"]["substitutions"][0]["cause"] == "ineligible_model"
        assert reload["publication"]["selection_run_id"] == initial.metadata["selection_run_id"]
        assert np.all(engine.get_composed_forecast(initial.forecast_id).paths["x"] == 0.)


def test_contract_failure_receipt_distinguishes_budget_and_missing_alternatives():
    series = monthly_series()
    for budget in (1, 2):
        with open_engine(":memory:") as engine:
            policy = replace(ALTERNATIVE, max_candidate_attempts=budget)
            app, initial, _ = start(engine, series, policy, only_x=False)
            p = close(app, series, 50)["publication"]
            if budget == 1:
                assert p["failure"] == "attempt_budget_exhausted"
                assert p["attempts"][0]["status"] == "contract_violation"
                assert p["forecast_id"] is None and p["last_valid_forecast_id"] == initial.forecast_id
            else:
                assert p["failure"] is None and p["forecast_id"] is not None


def test_intermittent_activation_preserves_22_competencies():
    dates = pd.date_range("2021-12-31", periods=59, freq="ME", tz="UTC")
    rng = np.random.default_rng(23)
    series = {"x": pd.Series([0.] * 39 + [4.] + [0.] * 18 + [2.], index=dates),
              "y": pd.Series(10 + rng.normal(size=59), index=dates),
              "z": pd.Series(20 + rng.normal(size=59), index=dates)}
    policy = PublicationPolicy(inputs={"y": {"finite": True}})
    with open_engine(":memory:") as engine:
        app, initial, _ = start(engine, series, policy, n=38)
        assert initial is not None
        published = [initial.forecast_id]
        for i in range(38, 59):
            receipt = close(app, series, i)
            forecast = app.get_latest_forecast("demo")
            assert forecast.forecast_id == receipt["forecast_id"]
            assert len(forecast.targets) == 24
            assert receipt["publication"]["selection_run_id"] == initial.metadata["selection_run_id"]
            published.append(forecast.forecast_id)
        assert len(set(published)) == 22
