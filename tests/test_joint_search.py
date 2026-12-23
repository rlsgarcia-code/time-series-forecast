from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec, FactorSearchPolicy,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, JointSearchPolicy, MedianSpec,
    MonthlySelectionObjective, MonthlyWorkflow, PublicationPolicy, ReplayPolicy, ValidationError, open_engine,
)
from time_series_lab.common_factor import fit_common_factor


TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("l", "root", "leaf", "left", "product", "1"),
    HierarchyNode("r", "root", "leaf", "right", "sum", "1"),
))
FORMULAS = {("product", "1"): lambda v: v["a"] * v["b"], ("sum", "1"): lambda v: v["c"] + v["d"]}
CONFIG = BacktestConfig(37, horizon=24)
CONTRACT = PublicationPolicy(inputs={"a": {"mean_min": 0}})
NAMES = ("a", "b", "c")


def data():
    rng = np.random.default_rng(27)
    dates = pd.date_range("2019-01-31", periods=70, freq="ME", tz="UTC")
    seasonal = np.sin(2 * np.pi * dates.month.to_numpy() / 12)
    deviations = np.zeros(len(dates))
    for i in range(1, len(dates)):
        deviations[i] = .65 * deviations[i - 1] + rng.normal(0, .5)
    return {n: pd.Series(100 + np.cumsum(1 + loading * (seasonal + deviations)
                                          + rng.standard_t(6, len(dates)) * .14), index=dates)
            for n, loading in zip((*NAMES, "d"), (1., 2., .5, 0.), strict=True)}


def policy(limit=14, min_origins=4):
    return CompositionPolicy(
        common_factor=CommonFactorPolicy(NAMES, factor_forecast="engine",
                                         factor_candidates=("empirical_level", "seasonal_ar1")),
        joint_search=JointSearchPolicy(MonthlySelectionObjective("total", (1, 3), min_origins),
                                       max_evaluations=limit, local_combinations=2),
        coverage_range=None, store_backtest_rows=True, n_backtest_paths=100,
    )


def declarations():
    return {name: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8))) for name in (*NAMES, "d")}


def start(engine, config, raw, contract=CONTRACT):
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    forecast = app.start_workflow(
        "demo", TREE, {n: s.iloc[:49] for n, s in raw.items()}, backtest=CONFIG,
        composition_policy=config, input_policies=declarations(), n_paths=180, publication_policy=contract,
    )
    return app, forecast


def test_joint_enumeration_and_operational_refit(tmp_path):
    raw = data()
    config = replace(policy(), store_backtest_paths=True)
    assert CompositionPolicy(**asdict(config)) == config
    db = tmp_path / "joint.db"
    with open_engine(db) as engine:
        app, forecast = start(engine, config, raw)
        run = engine.get_composition_run(forecast.composition_run_id)
        diag = run.search_diagnostics["joint_search"]
        rows = diag["candidates"]
        assert diag["evaluations"] == len(rows) == 14
        assert len({r["joint_id"] for r in rows}) == 14
        assert len({r["pairs_id"] for r in rows}) == 1
        assert any(r["variant"]["multipliers"] for r in rows)
        assert {r["variant"]["model"] for r in rows} == {"seasonal_ar1", "empirical_level"}
        assert len({r["variant"]["rotation"] for r in rows}) > 1
        assert len({r["combination_id"] for r in rows}) > 1
        assert all(set(r["specs"]) == set(raw) for r in rows)
        baseline = next(r for r in rows if r["joint_id"] == diag["reference_id"])
        winner = min((r for r in rows if not r["rejections"]), key=lambda r: r["loss"])
        assert winner["joint_id"] == diag["selected_id"] != diag["reference_id"]
        assert winner["variant"]["rotation"] != (0., 0.)
        assert winner["central"]["h1"]["n"] == 12
        assert winner["central"]["cumulative"]["n"] == 10
        for kind in ("h1", "cumulative"):
            assert winner["central"][kind]["mae"] <= baseline["central"][kind]["mae"]
        scale = diag["reference_score"]["by_output"]["total"]["scale"]
        expected = (winner["central"]["h1"]["mae"]/scale
                    + winner["central"]["cumulative"]["mae"]/(3*scale) + winner["crps"])/3
        assert winner["loss"] == pytest.approx(expected + winner["penalty"])
        assert len(app.get_backtest_rows("demo", output="total")) == 78
        archive = engine.repository.get_selection_backtest_paths(run.composition_run_id)
        assert len(archive["origins"]) == 12
        for origin in archive["origins"].values():
            paths = origin["output_paths"]
            np.testing.assert_array_equal(paths["total"], paths["left"] + paths["right"])
        assert app.get_model_config("demo")["factor_variant"] == diag["selected"]
        assert app.get_backtest_metrics("demo", output="total")["metrics"] is not None
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["left"] + forecast.paths["right"])
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        app.close_month("demo", raw["a"].index[49], {n: s.iloc[49] for n, s in raw.items()}, {})
        latest = app.get_latest_forecast("demo")
        assert latest.metadata["common_factor"]["variant"] == diag["selected"]
        assert latest.metadata["common_factor"]["cutoff"] == raw["a"].index[49]
        review = app.review_models("demo")
        details = review["search_diagnostics"]["joint_search"]
        assert details["incumbent_id"] == diag["selected_id"]
        assert review["incumbent"] == details["incumbent_score"]
        assert app.get_latest_forecast("demo").forecast_id == latest.forecast_id
        assert app.get_model_config("demo")["factor_variant"] == diag["selected"]
        preview = app.preview_model_override("demo", "a", MedianSpec(10))
        assert preview["forecast"].metadata["common_factor"]["variant"] == diag["selected"]


def test_joint_replay_isolated_causal_and_repeatable():
    raw = data()
    config = policy(6)
    with open_engine(":memory:") as engine:
        app, original = start(engine, config, raw)
        orig = engine.get_composition_run(original.composition_run_id).search_diagnostics["joint_search"]
        app.close_month("demo", raw["a"].index[49], {n: s.iloc[49] * 2 for n, s in raw.items()}, {})
        active = app.get_latest_forecast("demo").forecast_id
        report = app.replay("demo", policies={
            "local": ReplayPolicy(disable_common_factor=True, publication_policy=CONTRACT),
            "joint": ReplayPolicy(composition_policy=config, publication_policy=CONTRACT, review_every=1),
        })
        first = report.publications.query("policy=='joint'").iloc[0]
        assert first.joint_search["selected_id"] == orig["selected_id"]
        assert first.joint_search["candidates"] == orig["candidates"]
        assert first.forecast_id == original.forecast_id
        assert report.reviews.iloc[0].joint_search["incumbent_id"] == orig["selected_id"]
        assert app.get_latest_forecast("demo").forecast_id == active


def test_constraints_and_insufficient_evidence_do_not_manufacture_a_winner():
    with open_engine(":memory:") as engine:
        contract = PublicationPolicy(inputs={"a": {"mean_min": 1e6}}, max_candidate_attempts=1)
        app, forecast = start(engine, policy(4, min_origins=12), data(), contract)
        assert forecast is None
        receipt = app.get_publication("demo")
        assert receipt["status"] == "not_published"
        diag = engine.get_composition_run(receipt["selection_run_id"]).search_diagnostics["joint_search"]
        assert diag["decision"] == "reference_fallback"
        assert diag["selected_id"] == diag["reference_id"]
        for row in diag["candidates"]:
            assert len(row["violations"]) == 24
            assert "cumulative: evidência insuficiente" in row["rejections"]
            assert row["loss"] is None


def test_search_rejects_invalid_axes_and_keeps_auditable_candidate_order():
    raw = data()
    raw["b"] = raw["a"] * 2
    raw["c"] = raw["a"] * 3
    config = policy(8)
    with open_engine(":memory:") as engine:
        app, fc = start(engine, config, raw)
        diag = engine.get_composition_run(fc.composition_run_id).search_diagnostics["joint_search"]
        assert diag["rejections"] and all("PC" in r["reason"] for r in diag["rejections"])
        assert diag["selected"]["rotation"] == (0., 0.)
        assert diag["evaluations"] <= 8
        assert app.get_publication("demo")["status"] == "published"


def test_local_candidate_order_and_extra_variable_compete():
    values = data()
    config = policy(8)
    factor = replace(config.common_factor, search=FactorSearchPolicy(coordinates=(0.,), sensitivity_grid=(1.,)))
    config = replace(config, common_factor=factor)
    with open_engine(":memory:") as engine:
        v = {n: engine.variable(n, s.iloc[:49]) for n, s in values.items()}
        outputs = {"total": v["a"] * v["b"] + v["c"] + 1000 * v["d"]}
        a = engine.backtest_expression(outputs, backtest=CONFIG, policy=config, input_policies=declarations())
        b = engine.backtest_expression(outputs, backtest=CONFIG, policy=config,
            input_policies={n: InputCandidatePolicy(tuple(reversed(p.models))) for n, p in declarations().items()})
        one, two = (run.search_diagnostics["joint_search"] for run in (a, b))
        assert one["selected_id"] == two["selected_id"]
        assert one["candidates"] == two["candidates"]
        assert len({r["specs"]["d"] for r in one["candidates"]}) == 2
        source = {n: engine.get_series(n) for n in values}
        chosen = CommonFactorPolicy(**a.common_factor["policy"])
        _, context = fit_common_factor(source, values["a"].index[40], chosen, engine=engine)
        altered = {n: replace(s, values=np.r_[s.values[:41], s.values[41:] * 8]) for n, s in source.items()}
        _, same = fit_common_factor(altered, values["a"].index[40], chosen, engine=engine)
        np.testing.assert_array_equal(context["factor_values"], same["factor_values"])


@pytest.mark.parametrize("arguments", [{"max_evaluations": 1}, {"local_combinations": 0},
                                      {"crps_weight": -1}, {"cumulative_weight": np.nan},
                                      {"cumulative_weight": 0, "h1_weight": 0}])
def test_policy_validation(arguments):
    with pytest.raises(ValidationError):
        JointSearchPolicy(MonthlySelectionObjective("total"), **arguments)


def test_short_history_returns_reference_without_scores():
    raw = data()
    with open_engine(":memory:") as engine:
        app, forecast = start(engine, policy(4), {n: s.iloc[:30] for n, s in raw.items()})
        run = engine.get_composition_run(forecast.composition_run_id)
        assert run.search_diagnostics["decision"] == "reference_fallback"
        assert not run.scores and not run.metrics
        assert app.get_publication("demo")["status"] == "published"


def test_ineligible_factor_uses_only_qualified_archived_reference(monkeypatch):
    from time_series_lab.contracts import IneligibleModelError
    from time_series_lab import monthly_workflow

    raw = data()
    with open_engine(":memory:") as engine:
        contract = replace(CONTRACT, min_coverage=0., max_relative_crps=2.)
        app, original = start(engine, policy(), raw, contract)
        selection = engine.get_composition_run(original.composition_run_id)
        joint = selection.search_diagnostics["joint_search"]
        assert joint["selected_id"] != joint["reference_id"]

        def fail_selected(histories, cutoff, config, **kwargs):
            if config.variant == joint["selected"]:
                raise IneligibleModelError("eixo indisponível")
            return fit_common_factor(histories, cutoff, config, **kwargs)

        monkeypatch.setattr(monthly_workflow, "fit_common_factor", fail_selected)
        app.close_month("demo", raw["a"].index[49], {n: s.iloc[49] for n, s in raw.items()}, {})
        receipt = app.get_publication("demo")
        assert receipt["status"] == "published_with_alternative"
        assert receipt["attempts"][-1]["source"] == "factor_reference"
        assert receipt["substitutions"][0]["cause"] == "ineligible_factor"
        assert app.get_model_config("demo")["factor_variant"] == joint["selected"]
        assert app.get_backtest_metrics("demo", output="total")["metrics"] == joint["reference_score"]["by_output"]["total"]
        assert len(app.get_backtest_rows("demo", output="total")) == 78
        app.set_publication_policy("demo", replace(contract, allow_qualified_alternatives=False))
        app.close_month("demo", raw["a"].index[50], {n: s.iloc[50] for n, s in raw.items()}, {})
        assert app.get_publication("demo")["failure"] == "ineligible_factor"
        assert app.get_publication("demo")["forecast_id"] is None
