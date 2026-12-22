from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec, FactorSearchPolicy,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, LocalLevelSpec, MonthlyWorkflow,
    PublicationPolicy, ReplayPolicy, TimeSeries, ValidationError, open_engine,
)
from time_series_lab.common_factor import fit_common_factor, observed_factor, reconstruct_levels


NAMES = ("a", "b", "c")
TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("l", "root", "leaf", "left", "left", "1"),
    HierarchyNode("r", "root", "leaf", "right", "right", "1"),
))
FORMULAS = {("left", "1"): lambda v: v["a"] + v["d"], ("right", "1"): lambda v: v["b"] + v["c"]}


def falling():
    dates = pd.date_range("2019-01-31", periods=61, freq="ME", tz="UTC")
    x = np.arange(len(dates))
    rng = np.random.default_rng(6)
    history = {
        name: pd.Series(offset - x*.2 + .2*np.sin(2*np.pi*x/12) + rng.normal(0, .02, len(x)), index=dates)
        for name, offset in zip(NAMES, (12.4, 20, 30), strict=True)
    }
    history["d"] = pd.Series(500 + rng.normal(0, 50, len(x)), index=dates)
    return history


def start(app, history, factor, contract):
    return app.start_workflow(
        "w", TREE, {name: s.iloc[:60] for name, s in history.items()},
        backtest=BacktestConfig(36, horizon=24, step=3),
        composition_policy=CompositionPolicy(common_factor=factor, n_backtest_paths=100, coverage_range=None),
        input_policies={n: InputCandidatePolicy((EmpiricalLevelSpec() if n == "d" else LocalLevelSpec(),))
                        for n in history}, n_paths=500, seed=7, publication_policy=contract,
    )


def test_recover_levels_keeps_other_factor_paths_and_champion(tmp_path):
    raw = falling()
    policy = CommonFactorPolicy(NAMES, factor_forecast="engine")
    contract = PublicationPolicy(inputs={"a": {"mean_min": 0}}, max_candidate_attempts=2)
    path = tmp_path / "lab.sqlite"
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        forecast = start(app, raw, policy, contract)
        receipt = app.get_publication("w")
        assert receipt["status"] == "published_with_alternative", receipt["attempts"][-1]
        original, recovered = receipt["attempts"]
        assert original["violations"][0]["horizon"] == 4
        assert recovered["source"] == "factor_level" and recovered["level_inputs"] == ("a",)
        evidence = recovered["current_qualification"]
        assert evidence["qualified"] and evidence["origins_h1"] == 8
        assert evidence["reference_run_id"] != evidence["comparison_run_id"]
        assert evidence["paired_cells"] == 3 * 108
        metrics = engine.get_backtest_metrics(forecast, output="total")
        assert metrics["metrics_run_id"] == evidence["comparison_run_id"] and metrics["metrics"]
        assert receipt["substitutions"][0]["cause"] == "factor_level_fallback"
        assert len(forecast.targets) == 24 and (forecast.input_paths["a"].mean(axis=0) >= 0).all()
        assert set(forecast.metadata["common_factor"]["loadings"]) == {"b", "c"}
        baseline = engine.get_composition_run(receipt["selection_run_id"])
        np.testing.assert_array_equal(forecast.metadata["common_factor"]["factor_values"],
                                      baseline.common_factor["factor_values"])
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["left"] + forecast.paths["right"])
        assert "a" in baseline.common_factor["loadings"]
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        app.close_month("w", raw["a"].index[-1], {n: s.iloc[-1] for n, s in raw.items()}, {})
        new = app.get_publication("w")
        assert new["selection_run_id"] == receipt["selection_run_id"]
        assert new["status"] == "published_with_alternative"
        assert new["attempts"][0]["source"] == "approved"
        assert new["forecast_id"] != forecast.forecast_id
        np.testing.assert_array_equal(engine.get_composed_forecast(forecast.forecast_id).paths["total"],
                                      forecast.paths["total"])
        report = app.replay("w", policies={
            "control": ReplayPolicy(publication_policy=replace(contract, allow_factor_level_fallback=False)),
            "recovery": ReplayPolicy(publication_policy=contract),
        })
        assert report.input_levels.query("policy=='recovery' and input=='a'").factor_level_fallback.all()
        assert set(report.publications.query("policy=='control'").status) == {"not_published"}
        assert set(report.publications.query("policy=='recovery'").status) == {"published_with_alternative"}


def test_level_recovery_does_not_bypass_quality_or_budget():
    raw = falling()
    raw["d"] *= .0001
    contract = PublicationPolicy(inputs={"a": {"mean_min": 0}})
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        assert start(app, raw, CommonFactorPolicy(NAMES, factor_forecast="engine"), contract) is None
        receipt = app.get_publication("w")
        assert receipt["attempts"][-1]["status"] == "qualification_failed"
        assert receipt["attempts"][-1]["current_qualification"]["coverage"] < contract.min_coverage
        assert not receipt["substitutions"]
        app.set_publication_policy("w", replace(contract, max_candidate_attempts=1))
        app.close_month("w", raw["a"].index[-1], {n: s.iloc[-1] for n, s in raw.items()}, {})
        assert len(app.get_publication("w")["attempts"]) == 1


def histories(raw):
    return {n: TimeSeries.from_pandas(n, s, frequency="ME") for n, s in raw.items()}


def test_logarithmic_reconstruction_frozen_projection_and_invalid_history():
    raw = falling()
    cutoff = raw["a"].index[-2]
    policy = CommonFactorPolicy(NAMES, log_inputs=("a",))
    own, state = fit_common_factor(histories(raw), cutoff, policy)
    delta = own["a"].values + state["factor_values"] * state["loadings"]["a"]
    np.testing.assert_allclose(delta, np.diff(np.log(raw["a"].iloc[:-1])))
    projection = state["projection"]
    last = {n: s.iloc[-2] for n, s in raw.items()}
    current = {n: s.iloc[-1] for n, s in raw.items()}
    expected = sum(((np.log(current[n]/last[n]) if n == "a" else current[n]-last[n])
                    - projection["center"][n]) / projection["scale"][n] * projection["weights"][n]
                   for n in NAMES)
    assert observed_factor(state, current, last) == pytest.approx(
        (expected - projection["offset"]) / projection["std"])
    paths = reconstruct_levels(np.array([[1.], [-1.]]), np.zeros((2, 1)), 0., 1., logarithmic=True)
    assert paths.mean() == pytest.approx(np.cosh(1)) and paths.mean() > 1
    raw["a"].iloc[-1] = 0
    fit_common_factor(histories(raw), cutoff, policy)
    with pytest.raises(ValidationError, match="estritamente positivo"):
        fit_common_factor(histories(raw), raw["a"].index[-1], policy)


def test_log_paths_with_search_survive_replay_and_reopen(tmp_path):
    raw = falling()
    policy = CommonFactorPolicy(NAMES, log_inputs=("a",), search=FactorSearchPolicy(
        lookback=4, coordinates=(0., .25), input_weights={"a": 4.}))
    assert CommonFactorPolicy(**asdict(policy)) == policy
    path = tmp_path / "lab.sqlite"
    contract = PublicationPolicy(inputs={"a": {"mean_min": 0}}, max_candidate_attempts=1)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        forecast = start(app, raw, policy, contract)
        assert (forecast.input_paths["a"] > 0).all()
        parts = forecast.metadata["factor_contributions"]["a"]
        np.testing.assert_allclose(parts["last"] + parts["factor"] + parts["own"],
                                   forecast.input_paths["a"].mean(axis=0))
        np.testing.assert_array_equal(forecast.paths["total"], forecast.paths["left"] + forecast.paths["right"])
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        state = app.get_latest_forecast("w").metadata["common_factor"]
        assert len(state["search"]["scores"]) == 4
        report = app.replay("w", policies={"log": ReplayPolicy(common_factor=policy, publication_policy=contract)})
        levels = report.input_levels.query("input=='a'")
        np.testing.assert_allclose(levels["mean"], forecast.input_paths["a"].mean(axis=0))


def test_search_uses_only_complete_prefixes_and_reestimates_own_components():
    raw = falling()
    cutoff = raw["a"].index[-2]
    search = FactorSearchPolicy(input_weights={"a": 10}, rotation_penalty=0., sensitivity_penalty=0.)
    policy = CommonFactorPolicy(NAMES, search=search)
    own, state = fit_common_factor(histories(raw), cutoff, policy)
    diag = state["search"]
    assert len(diag["scores"]) == 9
    assert diag["objective"] <= diag["baseline_objective"]
    assert len(diag["selected_losses"]["a"]) == search.lookback
    assert set(state["own_factor_correlations"]) == set(NAMES)
    assert diag["rotation"] != (0., 0.)
    assert any(m != 1 for m in diag["multipliers"].values())
    for n in NAMES:
        assert diag["origins"][n][-1] == raw[n].index[-2-search.horizon]
        assert state["loadings"][n] == pytest.approx(state["ols_loadings"][n] * diag["multipliers"][n])
        np.testing.assert_allclose(own[n].values + state["loadings"][n] * state["factor_values"],
                                   np.diff(raw[n].iloc[:-1]))
    for s in raw.values():
        s.iloc[-1] *= 100
    _, twin = fit_common_factor(histories(raw), cutoff, policy)
    assert twin["search"] == diag
    np.testing.assert_array_equal(twin["factor_values"], state["factor_values"])


def test_search_restricts_rank_and_nested_temporal_selection():
    raw = falling()
    raw["b"] = 2 * raw["a"]
    policy = CommonFactorPolicy(("a", "b"), search=FactorSearchPolicy(lookback=4), factor_forecast="engine")
    with open_engine(":memory:") as engine:
        _, state = fit_common_factor(histories(raw), raw["a"].index[-1], policy, engine=engine)
        assert state["search"]["rotation"] == (0., 0.)
        assert len(state["search"]["rejections"]) == 8
        assert state["temporal_model"] in policy.factor_candidates
        _, early = fit_common_factor(histories(raw), raw["a"].index[25], policy, engine=engine)
        assert early["search"]["fallback"]


@pytest.mark.parametrize("kwargs", [
    {"coordinates": (.25,)}, {"sensitivity_grid": (0.,)}, {"horizon": 25},
    {"lookback": 2}, {"input_weights": {"a": np.nan}}, {"sensitivity_penalty": -1},
])
def test_search_contract(kwargs):
    with pytest.raises(ValidationError):
        FactorSearchPolicy(**kwargs)


def test_factor_contract():
    with pytest.raises(ValidationError):
        CommonFactorPolicy(NAMES, extractor="median", search=FactorSearchPolicy())
    with pytest.raises(ValidationError):
        CommonFactorPolicy(NAMES, log_inputs=("outside",))
    with pytest.raises(ValidationError):
        CommonFactorPolicy(NAMES, search=FactorSearchPolicy(input_weights={"outside": 1.}))
