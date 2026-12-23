from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from examples.replay_monthly import ALTERNATIVE, BLOCK, FORMULAS, initialize, synthetic
from time_series_lab import (
    BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, KnownVintage, MonthlyWorkflow, PublicationError, PublicationPolicy,
    ReplayPolicy, ValidationError, calibrate_intervals, interval_adjustment, open_engine,
)


def close(app, i):
    series = synthetic()
    return app.close_month("demo", series.index[i], {"x": series.iloc[i]}, {})


def test_same_target_h2_h1_restart_recovery_and_idempotent_gaps(tmp_path):
    db = tmp_path / "demo.db"
    dates = synthetic().index
    with open_engine(db) as engine:
        app = initialize(engine)
        initial = app.get_latest_forecast("demo")
        assert np.min(initial.input_paths["x"]) < 0
        assert np.min(initial.input_paths["x"].mean(axis=0)) > 0
        first = close(app, 50)
        assert first["forecast_id"] is None
        assert first["previous_forecast_id"] == initial.forecast_id
        assert first["publication"]["status"] == "not_published"
        assert first["publication"]["violations"][0]["horizon"] == 2
        assert first["publication"]["violations"][0]["target"] == dates[52]
        assert close(app, 50)["idempotent_replay"]
        assert engine.repository._sql("SELECT count(*) FROM composed_forecasts").fetchone() == (1,)
        report = app.evaluate_selected_models("demo", historical="published")
        assert report.reference_cutoff == dates[49] and report.closing_cutoff == dates[50]
        assert {graph["cutoff"] for graph in report.graphs} == {dates[49]}
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        second = close(app, 51)
        violation = second["publication"]["violations"][0]
        assert violation["target"] == dates[52] and violation["horizon"] == 1
        assert violation["mean"] == pytest.approx(violation["marginal_mean"])
        assert not violation["sampling_discrepancy"]
        assert second["previous_forecast_id"] is second["forecast_id"] is None
        assert app.get_latest_forecast("demo").forecast_id == initial.forecast_id
        assert app.score_revised_month("demo", dates[51])["status"] == "missing_h1"
        assert all(s["z"] is None and not s["signals"] for s in second["scores"])
        recovered = close(app, 52)
        assert recovered["forecast_id"] and recovered["previous_forecast_id"] is None
        assert close(app, 53)["previous_forecast_id"] == recovered["forecast_id"]
        assert engine.get_series("demo/x").revision == 4


def test_qualified_substitution_is_temporary_and_coherent():
    with open_engine(":memory:") as engine:
        app = initialize(engine, ALTERNATIVE)
        champion = app.get_publication("demo")["selection_run_id"]
        for i in (50, 51):
            result = close(app, i)
            publication = result["publication"]
            assert publication["status"] == "published_with_alternative"
            assert len(publication["attempts"]) == 2 and publication["substitutions"][0]["temporary"]
            assert publication["attempts"][1]["qualification"]["origins"]["total"] >= 4
            issued = app.get_latest_forecast("demo")
            assert issued.metadata["selection_run_id"] == champion
            assert not ALTERNATIVE.check(issued)
            metrics = app.get_backtest_metrics("demo", output="total")
            assert metrics["combination_id"] != metrics["approved_combination_id"]
            assert metrics["combination_id"] == publication["attempts"][1]["combination_id"]
            np.testing.assert_array_equal(issued.paths["total"], issued.paths["base"] + issued.paths["product"])
        assert result["review_recommended"]
        assert close(app, 52)["publication"]["status"] == "published"
        assert app._state("demo")["champion_id"] == champion


@pytest.mark.parametrize("policy", [replace(ALTERNATIVE, min_origins=999),
                                     replace(ALTERNATIVE, max_candidate_attempts=1)])
def test_failed_qualification_or_budget_does_not_force_an_issue(policy):
    with open_engine(":memory:") as engine:
        publication = close(initialize(engine, policy), 50)["publication"]
        assert len(publication["attempts"]) == 1 and publication["forecast_id"] is None


def test_first_issue_can_be_missing_and_contract_errors_roll_back():
    with open_engine(":memory:") as engine:
        app = initialize(engine, PublicationPolicy(outputs={"total": {"mean_min": 100}}))
        assert app.get_latest_forecast("demo") is None
        with pytest.raises(ValidationError, match="desconhecidas"):
            app.set_publication_policy("demo", PublicationPolicy(outputs={"typo": {"mean_min": 0}}))
        with pytest.raises(ValidationError):
            app.close_month("demo", synthetic().index[50], {"x": np.nan}, {})
        assert engine.get_series("demo/x").revision == 0
        app.set_publication_policy("demo", None)
        result = close(app, 50)
        assert result["forecast_id"] and result["scores"][0]["status"] == "missing_h1"


def test_direct_api_checks_all_horizons_before_persistence():
    with open_engine(":memory:") as engine:
        x = engine.variable("x", synthetic().iloc[:50])
        known = pd.Series([1.] * 23 + [-1.], index=pd.date_range("2025-03-31", periods=24, freq="ME", tz="UTC"))
        # The calendar is deterministic. Supply vintage records covering training targets as well.
        both = pd.concat([pd.Series(1., index=synthetic().index[:50]), known])
        vintages = pd.DataFrame({"as_of": both.index[0], "target": both.index, "value": both.values})
        outputs = {"y": x * 0 + engine.variable("b", both, mode="known", vintages=vintages)}
        run = engine.backtest_expression(outputs, backtest=BacktestConfig(30, horizon=24),
                                         fixed_specs={"x": EmpiricalLevelSpec()})
        with pytest.raises(PublicationError) as caught:
            engine.compose(outputs, model_ref=run, horizon=24, n_paths=100,
                           publication_policy=PublicationPolicy(outputs={"y": {"mean_min": 0}}))
        assert [item["horizon"] for item in caught.value.violations] == [24]
        assert engine.repository._sql("SELECT count(*) FROM composed_forecasts").fetchone() == (0,)


@pytest.mark.parametrize("entrypoint", ["run_monthly_backtest", "replay"])
def test_replay_is_isolated_paired_includes_gaps_and_replays_review(entrypoint):
    with open_engine(":memory:") as engine:
        app = initialize(engine)
        for i in range(50, 58):
            close(app, i)
        before = app.get_latest_forecast("demo").forecast_id
        changes = engine.repository._connection.total_changes
        report = getattr(app, entrypoint)("demo", output="total", cumulative_window=(1, 3), policies={
            "block": ReplayPolicy(BLOCK), "candidate": ReplayPolicy(ALTERNATIVE, review_every=3,
                                                                   approve_if_qualified=True),
        })
        assert len(report.publications) == 18 and len(report.reviews) == 2
        assert engine.repository._connection.total_changes == changes
        assert app.get_latest_forecast("demo").forecast_id == before
        summary = report.summary.set_index("policy")
        assert summary.loc["block", "longest_gap"] == 2 and summary.loc["candidate", "gaps"] == 0
        assert (summary.n_h1 == 6).all() and (summary.n_cumulative == 4).all()
        assert summary.coverage_13_24.isna().all()
        cells = report.cells.query("policy == 'block' and sequence == 0")
        window = cells[cells.kind == "cumulative"].iloc[0]
        points = cells.query("kind == 'point' and horizon <= 3")
        assert window.error == pytest.approx(points.error.sum())
        assert not report.cells.query("sequence == 8").actual.notna().any()


def test_causal_reload_vintages_and_new_hierarchy_with_tied_availability():
    dates = pd.date_range("2020-01-31", periods=64, freq="ME", tz="America/Bahia")
    x = pd.Series(np.arange(36.) + 1, index=dates[:36])
    b = pd.Series(1., index=dates[:36])
    tree = HierarchyVersion((HierarchyNode("r", None, "leaf", "y", "y", "1"),))
    rules = PublicationPolicy(inputs={"b": {"mean_min": 0}})
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas={("y", "1"): lambda v: v["x"] * v["b"],
                                               ("y", "2"): lambda v: v["x"] + v["b"]})
        app.start_workflow(
            "w", tree, {"x": x}, known_actuals={"b": b}, publication_policy=rules,
            vintages=tuple(KnownVintage("b", target, dates[0], 1.) for target in dates[:62]),
            backtest=BacktestConfig(30, horizon=24), n_paths=100,
            input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(),))},
        )
        app.close_month("w", dates[36], {"x": 37.}, {"b": 1.})
        x.loc[dates[36]] = 99.
        b.loc[dates[36]] = 1.
        receipt = app.reload_history("w", batch_id="edit", available_at=dates[36], histories={"x": x},
                                     known_actuals={"b": b}, vintages=(KnownVintage("b", dates[37], dates[36], -1),))
        assert receipt["retroactive"] and not receipt["republished"] and receipt["forecast_id"] is None
        app.activate_hierarchy("w", HierarchyVersion((replace(tree.root, formula_version="2"),)))
        app.close_month("w", dates[37], {"x": 38.}, {"b": 1.})
        report = app.replay("w", policies={"r": ReplayPolicy(rules)})
        assert list(report.events.status) == ["published", "published", "not_published", "not_published", "published"]
        assert len(report.publications) == 3
        assert report.cells.iloc[0].actual == 37.
        assert report.cells.query("sequence == 3 and horizon == 1").iloc[0].actual == 39.


def test_calibration_uses_only_disclosed_scores_and_is_horizon_specific():
    cells = pd.DataFrame([dict(policy="p", output="y", kind=kind, horizon=1,
                               cutoff=i, sequence=i, observed_sequence=i + 2, lower=0., upper=1.,
                               actual=(2. if kind == "point" else 6.) if i < 19 else 1e6)
                          for kind in ("point", "cumulative") for i in range(21)])
    calibrated = calibrate_intervals(cells, min_samples=19)
    assert calibrated.iloc[19].calibration_status == "insufficient_history"
    assert calibrated.iloc[20].calibrated_upper == 2.
    assert calibrated.iloc[-1].calibrated_upper == 6.
    assert interval_adjustment([], [], [], min_samples=2)["status"] == "insufficient_history"
    with pytest.raises(ValidationError):
        interval_adjustment([2.], [1.], [0.])


def test_output_order_balanced_sampling_and_boundary_diagnostic():
    with open_engine(":memory:") as engine:
        history = synthetic().iloc[:50]
        x = engine.variable("x", pd.Series(np.tile([-1., 1.], 25), index=history.index))
        other = engine.variable("y", history)
        outputs = {"x_only": x, "sum": other + x}
        run = engine.backtest_expression(outputs, backtest=BacktestConfig(30, horizon=24),
                                         policy=CompositionPolicy(coverage_range=None, n_backtest_paths=100),
                                         fixed_specs={"x": EmpiricalLevelSpec(), "y": EmpiricalLevelSpec()})
        first = engine.compose(outputs, model_ref=run, horizon=24, n_paths=5000, publication_policy=BLOCK)
        reversed_outputs = dict(reversed(list(outputs.items())))
        second = engine.compose(reversed_outputs, model_ref=run, horizon=24, n_paths=5000, publication_policy=BLOCK)
        np.testing.assert_array_equal(first.input_paths["x"].mean(axis=0), np.zeros(24))
        for name, paths in first.paths.items():
            np.testing.assert_array_equal(paths, second.paths[name])
        with pytest.raises(PublicationError) as caught:
            engine.compose(outputs, model_ref=run, horizon=24, n_paths=101, seed=17,
                           publication_policy=replace(BLOCK, balanced=False))
        assert all(v["sampling_discrepancy"] for v in caught.value.violations)


def test_publication_errors_are_distinct_from_broken_formulas_and_model_ineligibility(monkeypatch):
    from time_series_lab.contracts import IneligibleModelError

    with open_engine(":memory:") as engine:
        app = initialize(engine, BLOCK)
        with monkeypatch.context() as patch:
            def broken(*args, **kwargs):
                raise ValidationError("expressão inválida")
            patch.setattr(engine, "compose", broken)
            with pytest.raises(ValidationError, match="expressão inválida"):
                close(app, 50)
            assert engine.get_series("demo/x").revision == 0

        def rejected(*args, **kwargs):
            raise IneligibleModelError("modelo inelegível")
        monkeypatch.setattr(engine, "_make_run", rejected)
        publication = close(app, 50)["publication"]
        assert publication["status"] == "not_published"
        assert "modelo inelegível" in publication["attempts"][0]["reason"]
        assert engine.get_series("demo/x").revision == 1
