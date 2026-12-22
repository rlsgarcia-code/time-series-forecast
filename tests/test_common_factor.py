from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode,
    HierarchyVersion, InputCandidatePolicy, MedianSpec, MonthlyWorkflow, PublicationPolicy,
    ReplayPolicy, TimeSeries, ValidationError, open_engine,
)
from time_series_lab.common_factor import fit_common_factor


NAMES = ("a", "b", "c")
FORMULAS = {
    ("left", "1"): lambda v: v["a"] * v["b"],
    ("right", "1"): lambda v: v["c"] + v["d"],
}
TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("l", "root", "leaf", "left", "left", "1"),
    HierarchyNode("r", "root", "leaf", "right", "right", "1"),
))


def data(n=70):
    rng = np.random.default_rng(27)
    dates = pd.date_range("2019-01-31", periods=n, freq="ME", tz="UTC")
    seasonal = np.sin(2 * np.pi * dates.month.to_numpy() / 12)
    deviations = np.zeros(n)
    for i in range(1, n):
        deviations[i] = .65 * deviations[i - 1] + rng.normal(0, .5)
    factor = seasonal + deviations
    return {name: pd.Series(100 + np.cumsum(1 + loading * factor + rng.standard_t(6, n) * .14), index=dates)
            for name, loading in zip((*NAMES, "d"), (1., 2., .5, 0.), strict=True)}


def start(engine, histories, *, common=None, n=60):
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    forecast = app.start_workflow(
        "demo", TREE, {name: s.iloc[:n] for name, s in histories.items()},
        backtest=BacktestConfig(37, horizon=24, step=3),
        composition_policy=CompositionPolicy(common_factor=common, n_backtest_paths=100, coverage_range=None),
        input_policies={name: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8)))
                        for name in histories},
        n_paths=300, seed=7, publication_policy=PublicationPolicy(inputs={"a": {"mean_min": 0}}),
    )
    return app, forecast


@pytest.mark.parametrize("extractor", ["pca", "median", "factor_analysis"])
def test_fit_uses_only_the_prefix_and_reconstructs_differences(extractor):
    raw = data()
    source = {n: TimeSeries.from_pandas(n, s, frequency="ME") for n, s in raw.items()}
    cutoff = raw["a"].index[51]
    policy = CommonFactorPolicy(NAMES, extractor=extractor)
    training, context = fit_common_factor(source, cutoff, policy)
    injected = {n: replace(s, values=np.r_[s.values[:52], s.values[52:] * 1000]) for n, s in source.items()}
    _, same = fit_common_factor(injected, cutoff, policy)
    np.testing.assert_array_equal(same["factor_values"], context["factor_values"])
    assert same["loadings"] == context["loadings"]
    assert context["rho"] > 0
    assert context["seasonal_counts"].sum() == 51
    if extractor == "pca":
        assert context["explained_variance"] > .8
    else:
        assert context["explained_variance"] is None
    assert set(context["loadings"]) == set(NAMES)
    for name in NAMES:
        np.testing.assert_allclose(training[name].values + context["loadings"][name] * context["factor_values"],
                                   np.diff(raw[name].iloc[:52]))
    np.testing.assert_array_equal(training["d"].values, raw["d"].values[:52])


@pytest.mark.parametrize("extractor", ["pca", "factor_analysis"])
def test_composition_reopens_and_refits_factor_and_override(tmp_path, extractor):
    raw = data()
    policy = CommonFactorPolicy(NAMES, extractor=extractor)
    path = tmp_path / "factor.sqlite"
    with open_engine(path) as engine:
        app, initial = start(engine, raw, common=policy)
        factor = initial.metadata["common_factor"]
        assert factor["policy"]["inputs"] == NAMES and set(factor["loadings"]) == set(NAMES)
        if extractor == "factor_analysis":
            assert set(factor["factor_analysis"]["noise_variances"]) == set(NAMES)
        training_run = engine.get_model_run(initial.selected_model_runs["a"])
        assert training_run.diagnostics["common_factor_residual"]
        assert len(training_run.diagnostics["training_values"]) == 59
        assert set(engine.get_composition_run(initial.composition_run_id).selected_model_runs) == set(raw)
        original = initial.input_paths["a"].copy()
        assert len(engine.diagnose("demo/a", model_ref=training_run.model_run_id).residuals) > 0
        with pytest.raises(ValidationError, match="compose"):
            engine.forecast("demo/a", 24, model_ref=training_run.model_run_id)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        np.testing.assert_array_equal(original, app.get_latest_forecast("demo").input_paths["a"])
        next_month = raw["a"].index[60]
        app.close_month("demo", next_month, {n: s.loc[next_month] for n, s in raw.items()}, {})
        next_fc = app.get_latest_forecast("demo")
        assert next_fc.metadata["common_factor"]["cutoff"] == next_month
        np.testing.assert_array_equal(next_fc.paths["total"], next_fc.paths["left"] + next_fc.paths["right"])
        assert np.corrcoef(next_fc.input_paths["a"][:, 0], next_fc.input_paths["b"][:, 0])[0, 1] > .65
        preview = app.preview_model_override("demo", "a", MedianSpec(9))
        assert preview["forecast"].metadata["common_factor"]["cutoff"] == next_month


def test_replay_comparison_and_evaluation_only_targets():
    raw = data()
    policy = CommonFactorPolicy(NAMES, extractor="median", factor_forecast="seasonal")
    with open_engine(":memory:") as engine:
        app, _ = start(engine, raw, common=policy)
        for i in range(60, 64):
            app.close_month("demo", raw["a"].index[i], {n: s.iloc[i] for n, s in raw.items()}, {})
        configs = {"base": ReplayPolicy(disable_common_factor=True),
                   "shared": ReplayPolicy(common_factor=policy),
                   "control": ReplayPolicy(common_factor=replace(policy, shared=False))}
        end = raw["a"].index[61]
        report = app.replay("demo", policies=configs, end=end, evaluation_end=raw["a"].index[63],
                            fiscal_year_end_month=12)
        assert len(report.publications) == 3 * 3
        diag = report.factor_diagnostics.query("horizon == 1 and input == 'a'")
        assert diag.groupby("policy").factor_active.any().to_dict() == {"base": False, "control": True, "shared": True}
        ranks = diag.groupby("policy").simulated_rank_median.mean()
        assert ranks["shared"] > ranks["control"] + .35
        assert report.factor_diagnostics.target.max() > end
        assert report.cells.query("kind == 'point' and horizon == 1").common.all()
        assert report.factor_diagnostics.query("horizon == 24").actual_delta.isna().all()


def test_insufficient_overlap_falls_back_and_invalid_names_fail():
    raw = data()
    with open_engine(":memory:") as engine:
        with pytest.raises(ValidationError, match="entradas forecast"):
            start(engine, raw, common=CommonFactorPolicy(("a", "missing")))
        _, forecast = start(engine, raw, common=CommonFactorPolicy(NAMES, min_overlap=80))
        factor = forecast.metadata["common_factor"]
        assert not factor["loadings"] and set(factor["fallback"]) == set(NAMES)


def test_late_and_constant_entries_do_not_block_fitting_the_factor():
    raw = data()
    raw["b"] = raw["b"].iloc[-13:]
    raw["c"] = raw["c"] * 0 + 10
    source = {n: TimeSeries.from_pandas(n, s, frequency="ME") for n, s in raw.items()}
    common = CommonFactorPolicy(tuple(raw))
    training, context = fit_common_factor(source, raw["a"].index[-1], common)
    assert set(context["loadings"]) == {"a", "d"}
    assert set(context["fallback"]) == {"b", "c"}
    np.testing.assert_array_equal(training["b"].values, raw["b"].values)
    np.testing.assert_array_equal(training["c"].values, raw["c"].values)


@pytest.mark.parametrize("extractor", ["pca", "factor_analysis"])
def test_selection_folds_are_invariant_to_later_observations(extractor):
    raw = data()
    cutoff = raw["a"].index[39]
    # Keep the targets scored at this origin unchanged and perturb only subsequent months.
    mutated = {name: s.where(s.index <= raw["a"].index[41], s + np.arange(len(s)) * .7)
               for name, s in raw.items()}
    rows = []
    for source in (raw, mutated):
        with open_engine(":memory:") as engine:
            leaves = {name: engine.variable(name, s) for name, s in source.items()}
            result = engine.backtest_expression(
                {"a": leaves["a"], "total": leaves["a"] + leaves["b"] + leaves["c"]},
                backtest=BacktestConfig(40, horizon=2, step=6),
                policy=CompositionPolicy(common_factor=CommonFactorPolicy(NAMES, extractor=extractor),
                                         coverage_range=None, store_backtest_rows=True, n_backtest_paths=150),
                fixed_specs={name: EmpiricalLevelSpec() for name in NAMES},
            )
            rows.append([row for row in result.backtest_rows if row["cutoff"] == cutoff])
    assert rows[0] and rows[0] == rows[1]


def test_factor_analysis_estimates_different_noise_variances():
    raw = data(300)
    rng = np.random.default_rng(45)
    raw["c"] += np.cumsum(rng.normal(0., 2., len(raw["c"])))
    panel = {n: TimeSeries.from_pandas(n, s, frequency="ME") for n, s in raw.items()}
    cutoff = raw["a"].index[-1]
    fa = CommonFactorPolicy(NAMES, extractor="factor_analysis")
    _, context = fit_common_factor(panel, cutoff, fa)
    diagnostics = context["factor_analysis"]
    noise = diagnostics["noise_variances"]
    assert noise["c"] > 4 * max(noise["a"], noise["b"])
    assert 0 < diagnostics["posterior_variance"] < 1
    # Compare each estimate with the same independently generated common signal.
    rng = np.random.default_rng(27)
    deviation = np.zeros(len(raw["a"]))
    for i in range(1, len(deviation)):
        deviation[i] = .65 * deviation[i-1] + rng.normal(0, .5)
    true_factor = np.sin(2 * np.pi * raw["a"].index.month.to_numpy() / 12) + deviation
    _, pca = fit_common_factor(panel, cutoff, replace(fa, extractor="pca"))
    assert np.corrcoef(context["factor_values"], true_factor[1:])[0, 1] > np.corrcoef(
        pca["factor_values"], true_factor[1:],
    )[0, 1]


def test_factor_analysis_falls_back_when_the_core_has_only_two_entries():
    raw = data()
    policy = CommonFactorPolicy(("a", "b"), extractor="factor_analysis")
    with open_engine(":memory:") as engine:
        _, forecast = start(engine, raw, common=policy)
        factor = forecast.metadata["common_factor"]
        assert not factor["loadings"]
        assert set(factor["fallback"]) == {"a", "b"}
        assert all("3 entradas variáveis" in reason for reason in factor["fallback"].values())


def test_replay_compares_the_three_extractors_with_the_same_temporal_model():
    raw = data()
    policy = CommonFactorPolicy(NAMES, factor_forecast="seasonal_ar1")
    with open_engine(":memory:") as engine:
        app, _ = start(engine, raw, common=policy)
        for i in range(60, 63):
            app.close_month("demo", raw["a"].index[i], {n: s.iloc[i] for n, s in raw.items()}, {})
        report = app.replay(
            "demo", end=raw["a"].index[61], evaluation_end=raw["a"].index[62],
            policies={method: ReplayPolicy(common_factor=replace(policy, extractor=method))
                      for method in ("pca", "median", "factor_analysis")},
            fiscal_year_end_month=12,
        )
    assert report.publications.groupby("policy").size().eq(3).all()
    for row in report.publications.itertuples():
        assert row.common_factor["policy"]["extractor"] == row.policy
        assert row.common_factor["policy"]["factor_forecast"] == "seasonal_ar1"
        assert set(row.common_factor["loadings"]) == set(NAMES)
    h1 = report.cells.query("horizon == 1 and kind == 'point'")
    assert h1.common.all()
    assert h1.groupby("policy").error.count().nunique() == 1
    assert report.factor_diagnostics.groupby("policy").factor_active.all().all()


@pytest.mark.parametrize("extractor", ["pca", "median", "factor_analysis"])
def test_frozen_projection_reproduces_training_scores_and_ignores_future(extractor):
    from time_series_lab.common_factor import observed_factor

    raw = data()
    histories = {name: TimeSeries.from_pandas(name, series) for name, series in raw.items()}
    policy = CommonFactorPolicy(NAMES, extractor=extractor, factor_forecast="engine")
    cutoff = raw["a"].index[45]
    with open_engine(":memory:") as engine:
        _, state = fit_common_factor(histories, cutoff, policy, engine=engine)
        future = {name: replace(s, values=np.where(s.timestamps <= cutoff, s.values, s.values * 10))
                  for name, s in histories.items()}
        _, again = fit_common_factor(future, cutoff, policy, engine=engine)
    assert state["temporal_scores"] == again["temporal_scores"]
    assert len(state["temporal_origins"]) == 12 and max(state["temporal_origins"]) < cutoff
    assert state["temporal_model"] == min(state["temporal_scores"], key=state["temporal_scores"].get)
    for date, expected in zip(state["factor_index"], state["factor_values"], strict=True):
        current = {name: series[date] for name, series in raw.items()}
        prior = {name: series[date - pd.offsets.MonthEnd()] for name, series in raw.items()}
        assert observed_factor(state, current, prior) == pytest.approx(expected)


def test_engine_temporal_fit_is_reproducible_after_reopen_and_monthly_review(tmp_path):
    policy = CommonFactorPolicy(NAMES, factor_forecast="engine", factor_candidates=("local_level", "ar1"))
    raw = data()
    path = tmp_path / "factor_engine.sqlite"
    with open_engine(path) as engine:
        app, forecast = start(engine, raw, common=policy)
        state = forecast.metadata["common_factor"]
        assert state["temporal_fit"]["spec"].family == state["temporal_model"]
        assert set(state["temporal_scores"]) == {"local_level", "ar1"}
        for name, parts in forecast.metadata["factor_contributions"].items():
            assert np.allclose(forecast.input_paths[name].mean(axis=0),
                               parts["last"] + parts["factor"] + parts["own"])
            assert np.allclose(forecast.metadata["marginal_means"][name], forecast.input_paths[name].mean(axis=0),
                               atol=.1)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        assert app.get_latest_forecast("demo").forecast_id == forecast.forecast_id
        outputs = app._archived_outputs(app._state("demo"), forecast)
        repeated = engine.compose(outputs, model_ref=forecast.composition_run_id, horizon=24,
                                  n_paths=300, seed=7, publication_policy=PublicationPolicy(inputs={"a": {"mean_min": 0}}))
        np.testing.assert_array_equal(repeated.paths["total"], forecast.paths["total"])
        app.close_month("demo", raw["a"].index[60], {key: s.iloc[60] for key, s in raw.items()}, {})
        assert app.get_publication("demo")["common_factor"]["temporal_origins"][-1] == raw["a"].index[59]
        app.review_models("demo")
        preview = app.preview_model_override("demo", "a", MedianSpec(9))
        assert preview["forecast"].metadata["common_factor"]["temporal_model"] in policy.factor_candidates


def test_temporal_fallback_and_candidate_contract():
    raw = data()
    source = {n: TimeSeries.from_pandas(n, s) for n, s in raw.items()}
    with pytest.raises(ValidationError, match="candidatos"):
        CommonFactorPolicy(NAMES, factor_forecast="engine", factor_candidates=("unknown",))
    with open_engine(":memory:") as engine:
        _, state = fit_common_factor(source, raw["a"].index[25],
                                     CommonFactorPolicy(NAMES, factor_forecast="engine"), engine=engine)
    assert state["temporal_model"] == "seasonal_ar1"
    assert "quatro" in state["temporal_fallback"]


def test_replay_input_levels_economic_vintages_and_rejected_contributions():
    raw = data()
    dates = raw["a"].index
    # Force negative levels while retaining the same standardized differences.
    raw["a"] -= 500
    policy = CommonFactorPolicy(NAMES, factor_forecast="engine")
    banned = PublicationPolicy(inputs={"a": {"mean_min": 0}}, max_candidate_attempts=1)
    budgets = pd.DataFrame([
        {"output": "left", "target": dates[60], "as_of": dates[59], "value": 90.},
        {"output": "right", "target": dates[60], "as_of": dates[59], "value": 10.},
        {"output": "right", "target": dates[60], "as_of": dates[60], "value": 910.},
    ])
    with open_engine(":memory:") as engine:
        app, _ = start(engine, raw)
        for i in (60, 61, 62):
            app.close_month("demo", dates[i], {name: series.iloc[i] for name, series in raw.items()}, {})
        before = engine.repository._connection.total_changes
        report = app.replay(
            "demo", policies={"local": ReplayPolicy(disable_common_factor=True),
                              "engine": ReplayPolicy(common_factor=policy),
                              "blocked": ReplayPolicy(common_factor=policy, publication_policy=banned)},
            reference="local", end=dates[61], evaluation_end=dates[62], output="total", budgets=budgets,
        )
        assert before == engine.repository._connection.total_changes
    assert set(report.cells.output) == {"total"}
    comparison = report.input_comparison.query("horizon == 1 and input == 'a'").set_index("policy")
    assert comparison.loc["engine", "n"] == 3
    assert comparison.loc["blocked", "issued"] == 0 and comparison.loc["blocked", "n"] == 0
    rows = report.input_levels.query("horizon == 1 and policy == 'engine' and input == 'a'")
    assert comparison.loc["engine", "mae"] == pytest.approx(rows.error.abs().mean())
    np.testing.assert_allclose(rows.actual, raw["a"].iloc[60:63])
    assert report.factor_performance.query("horizon == 1").actual.notna().all()
    assert report.factor_performance.query("horizon == 24").actual.isna().all()
    rejected = report.factor_contributions.query("status == 'rejected'")
    assert rejected.shape[0] == 3 * 24 and (rejected["mean"] < 0).all()
    np.testing.assert_allclose(rejected["mean"], rejected["last"] + rejected.factor + rejected.own)
    econ = report.economic_comparison.query("policy == 'engine' and horizon == 1")
    assert econ.iloc[0].total_budget == 100.
    assert econ.iloc[0].budget_share_improved in {0., .1, .9, 1.}
    assert econ.iloc[1:].budget_share_improved.isna().all()
    np.testing.assert_allclose(econ.net_error, report.cells.query(
        "policy == 'engine' and kind == 'point' and horizon == 1").error)


def test_six_policy_replay_has_comparable_published_inputs_and_factor_scores():
    from examples.replay_common_factor import synthetic_replay

    result = synthetic_replay()
    assert set(result.summary.policy) == {
        "local", "pca_seasonal", "pca_ar1", "median_ar1", "fa_ar1", "pca_engine",
    }
    assert result.summary.n_h1.eq(8).all()
    scores = result.factor_performance.query("policy == 'pca_engine' and horizon == 1")
    assert scores.actual.notna().sum() == 8
    np.testing.assert_allclose(scores.mae_gain_vs_persistence, scores.persistence_error - scores.error.abs())
    assert result.input_comparison.query("horizon == 1").n.eq(8).all()
    assert result.input_comparison.query("horizon == 24").gain.isna().all()
    assert result.economic_comparison.query("horizon == 1 and paired == 2").total_budget.eq(100.).all()
