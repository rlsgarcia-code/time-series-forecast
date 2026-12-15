from dataclasses import replace
import importlib

import numpy as np
import pandas as pd
import pytest

from scripts.benchmark_forecasting import ar1_fixture, CANDIDATES, POLICY
from time_series_lab import (
    AR1Spec, BacktestConfig, CandidatePolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    IneligibleModelError, KnownVintage, MonthlyWorkflow, ValidationError, open_engine,
)
from time_series_lab.contracts import content_id


def test_explosive_ar1_is_rejected_on_fit_forecast_and_simulation():
    values = ar1_fixture().iloc[:40]
    with open_engine(":memory:") as engine:
        engine.variable("x", values)
        with pytest.raises(IneligibleModelError, match=r"explosivo.*-56\.53"):
            engine.fit("x", AR1Spec())
        stable = engine._make_run(engine.get_series("x"), EmpiricalLevelSpec())
        legacy = replace(stable, spec=AR1Spec(), adapter_version="1.0",
                         state={"phi": -56.53, "intercept": 57., "sigma": .16, "last_value": 0.})
        engine.repository.save_model_run(legacy)
        with pytest.raises(IneligibleModelError, match="explosivo"):
            engine.forecast("x", 16, model_ref=legacy.model_run_id)
        with pytest.raises(IneligibleModelError, match="explosivo"):
            engine.simulate("x", 16, 10, model_ref=legacy.model_run_id)
        report = engine.backtest("x", [AR1Spec(), EmpiricalLevelSpec()], BacktestConfig(30, horizon=24))
        assert report.scores
        # Use the longer fixture to make the 40th cutoff an observable origin.
        engine.variable("long", ar1_fixture())
        report = engine.backtest("long", [AR1Spec(), EmpiricalLevelSpec()], BacktestConfig(30, horizon=24))
        assert any(row["cutoff"] == values.index[-1] and "explosivo" in row["reason"] for row in report.rejections)


@pytest.mark.parametrize(("step", "expected", "late", "known"), [
    (1, 26, False, False), (2, 13, False, False),
    (1, 8, True, False), (1, 26, False, True),
])
def test_ar1_tree_preserves_origins_and_coherence(step, expected, late, known):
    values = ar1_fixture()
    with open_engine(":memory:") as engine:
        a = engine.variable("a", values)
        b = pd.Series(np.random.default_rng(77).normal(2, .2, len(values)), index=values.index)
        b = engine.variable("b", b.iloc[-9:] if late else b)
        if known:
            targets = pd.date_range(values.index[0], periods=80, freq="ME", tz="UTC")
            releases = [KnownVintage("plan", stamp, values.index[0], 1.2) for stamp in targets]
            vintages = pd.DataFrame([(x.target, x.as_of, x.value) for x in releases],
                                    columns=["target", "as_of", "value"])
            a_out = a * engine.variable("plan", pd.Series(1.2, index=targets), mode="known", vintages=vintages)
        else:
            a_out = a
        outputs = {"A": a_out, "B": b, "total": a_out + b}
        report = engine.backtest_expression(
            outputs, backtest=BacktestConfig(30, horizon=24, step=step),
            fixed_specs={"a": AR1Spec(), "b": EmpiricalLevelSpec()}, policy=replace(POLICY, store_backtest_rows=True),
        )
        totals = report.scores[0]["by_output"]["total"]
        assert totals["by_horizon"][1]["n"] == expected
        if late:
            assert totals["by_horizon"][24] == {"n": 0}
        assert any(row["input"] == "a" and row["cutoff"] == values.index[39]
                   and row["fallback"] == "empirical_level" and "explosivo" in row["reason"]
                   for row in report.rejections)
        forecast = engine.compose(outputs, model_ref=report, horizon=24, n_paths=128)
        assert all(paths.shape == (128, 24) for paths in forecast.paths.values())
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["A"] + forecast.paths["B"])


def test_monthly_refit_records_explosive_fallback_and_preserves_champion(tmp_path):
    values = ar1_fixture()
    with open_engine(tmp_path / "workflow.sqlite3") as engine:
        a = engine.variable("workflow/a", values.iloc[:39])
        tree = HierarchyVersion((HierarchyNode("a", None, "leaf", "A", "identity", "1"),))
        workflow = MonthlyWorkflow(engine, formulas={("identity", "1"): lambda v: v["a"]})
        # Fit the same versioned graph that start_workflow will publish.
        variable = engine.variable("a", a.source)
        outputs = workflow._build_graph(tree, {"a": variable})
        selected = engine.backtest_expression(outputs, fixed_specs={"a": AR1Spec()},
                                              backtest=BacktestConfig(30, horizon=24), policy=POLICY)
        workflow.start_workflow("workflow", tree, {"a": values.iloc[:39]}, selected_run=selected, n_paths=128)
        workflow.close_month("workflow", values.index[39], {"a": values.iloc[39]}, {})
        forecast = workflow.get_latest_forecast("workflow")
        refit = engine.get_composition_run(forecast.composition_run_id)
        assert refit.selected_specs["a"] == EmpiricalLevelSpec()
        assert forecast.metadata["selection_run_id"] == selected.composition_run_id
        assert refit.rejections[0]["fallback"] == "empirical_level"
        assert forecast.paths["A"].shape == (128, 24)
        assert len(workflow.get_closing("workflow", values.index[39])["scores"]) == 1


def test_automatic_selection_keeps_competing_combination_after_ar1_rejection(monkeypatch):
    values = ar1_fixture()
    propose = CandidatePolicy.propose

    def candidates(self, profile, **kwargs):
        return replace(propose(self, profile, **kwargs),
                       candidates=(AR1Spec(), EmpiricalLevelSpec()) if profile.series_id == "a"
                       else (EmpiricalLevelSpec(),))

    monkeypatch.setattr(CandidatePolicy, "propose", candidates)
    with open_engine(":memory:") as engine:
        a = engine.variable("a", values)
        b = engine.variable("b", pd.Series(np.random.default_rng(77).normal(size=56), index=values.index))
        report = engine.backtest_expression({"total": a + b}, backtest=BacktestConfig(30, horizon=24), policy=POLICY)
        assert len(report.scores) == 2
        assert all(row["by_output"]["total"]["by_horizon"][1]["n"] == 26 for row in report.scores)
        assert any(row["cutoff"] == values.index[39] and row["family"] == "ar1" for row in report.rejections)


def test_combinations_are_order_invariant_and_archive_cumulative_scores(monkeypatch):
    module = importlib.import_module("time_series_lab.composition")
    values = ar1_fixture()
    with open_engine(":memory:") as engine:
        rng = np.random.default_rng(413)
        a, b = [engine.variable(name, pd.Series(rng.normal(size=48).cumsum(), index=values.index[:48]))
                for name in ("a", "b")]
        outputs = {"total": a + b, "a": a, "b": b}
        options = dict(backtest=BacktestConfig(30, horizon=6, step=3, seed=11), candidate_policy=CANDIDATES,
                       policy=replace(POLICY, n_backtest_paths=100, store_backtest_rows=True))
        forward = engine.backtest_expression(outputs, **options)
        search = module._best_combinations
        monkeypatch.setattr(module, "_best_combinations", lambda *args: list(reversed(search(*args))))
        backward = engine.backtest_expression(dict(reversed(tuple(outputs.items()))), **options)
        assert len(forward.scores) == 2 and forward.search_diagnostics["inputs_varied"] >= 1
        assert forward.selected_specs == backward.selected_specs
        assert forward.scores == backward.scores
        assert forward.backtest_rows == backward.backtest_rows
        rows = engine.get_backtest_rows(forward.composition_run_id, output="total")
        cumulative = engine.get_backtest_rows(forward.composition_run_id, output="total", cumulative=True)
        np.testing.assert_allclose(cumulative.actual, rows.groupby("cutoff").actual.cumsum())
        np.testing.assert_allclose(cumulative.error, rows.groupby("cutoff").error.cumsum())
        assert not np.allclose(cumulative.upper, rows.groupby("cutoff").upper.cumsum())
        assert engine.get_backtest_rows(forward.composition_run_id, output="total", combination_id=content_id(
            "combination", forward.selected_specs,
        )).equals(rows)


def test_contract_errors_are_not_treated_as_rejections():
    with open_engine(":memory:") as engine:
        x = engine.variable("x", ar1_fixture())
        with pytest.raises(ValidationError, match="produziu forma/valores inválidos"):
            engine.backtest_expression(x / (x - x), backtest=BacktestConfig(30, horizon=24),
                                       fixed_specs={"x": AR1Spec()}, policy=POLICY)


def test_post_fit_ineligibility_is_caught_only_for_affected_origin(monkeypatch):
    values = pd.Series(np.random.default_rng(1).normal(size=20), index=ar1_fixture().index[:20])
    with open_engine(":memory:") as engine:
        x = engine.variable("x", values)
        adapter = engine.models.get("ar1")
        original = adapter.forecast

        def forecast(run, horizon, *, seed):
            if run.cutoff == values.index[12]:
                raise IneligibleModelError("perda de precisão no forecast")
            return original(run, horizon, seed=seed)

        monkeypatch.setattr(adapter, "forecast", forecast)
        scored = engine.backtest_expression(
            x, backtest=BacktestConfig(12, horizon=6), fixed_specs={"x": AR1Spec()}, policy=POLICY,
        )
        assert scored.scores[0]["by_output"]["x"]["by_horizon"][1]["n"] == 8
        assert any(row["cutoff"] == values.index[12] and row["reason"] == "perda de precisão no forecast"
                   for row in scored.rejections)


def test_fixed_holdout_and_insufficient_dependence_use_same_cells(tmp_path):
    dates = ar1_fixture().index
    rng = np.random.default_rng(409)
    x, noise = rng.normal(size=(2, len(dates)))
    start = dates[46]
    path = tmp_path / "evidence.sqlite3"
    with open_engine(path) as engine:
        a = engine.variable("a", pd.Series(x, index=dates))
        b = engine.variable("b", pd.Series(.85 * x + .53 * noise, index=dates))
        options = dict(backtest=BacktestConfig(24, horizon=5), evaluation_start=start,
                       fixed_specs={"a": EmpiricalLevelSpec(), "b": EmpiricalLevelSpec()})
        policy = replace(POLICY, store_backtest_rows=True, max_dependency_errors=8)
        independent = engine.backtest_expression(a + b, **options, policy=replace(policy, dependency="independent"))
        fallback = engine.backtest_expression(a + b, **options, policy=policy)
        estimated = engine.backtest_expression(a + b, **options, policy=replace(policy, max_dependency_errors=None))
        output = next(iter(independent.expression_ids))
    with open_engine(path) as engine:
        lhs = engine.get_backtest_rows(independent.composition_run_id, output=output)
        rhs = engine.get_backtest_rows(fallback.composition_run_id, output=output)
        copula = engine.get_backtest_rows(estimated.composition_run_id, output=output)
        pd.testing.assert_frame_equal(lhs, rhs)
        assert rhs["dependency_fallback"].all() and (rhs["paired_errors"] < 12).all()
        assert not copula["dependency_fallback"].any() and (copula["paired_errors"] >= 12).all()
        assert rhs.target.min() == start and rhs.cutoff.min() == dates[45]
        pd.testing.assert_series_equal(rhs.target, copula.target)
        assert len(rhs) == 40  # six complete windows and four partial ones
