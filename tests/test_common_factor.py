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


@pytest.mark.parametrize("extractor", ["pca", "median"])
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


def test_composition_reopens_and_refits_factor_and_override(tmp_path):
    raw = data()
    policy = CommonFactorPolicy(NAMES)
    path = tmp_path / "factor.sqlite"
    with open_engine(path) as engine:
        app, initial = start(engine, raw, common=policy)
        factor = initial.metadata["common_factor"]
        assert factor["policy"]["inputs"] == NAMES and set(factor["loadings"]) == set(NAMES)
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


def test_selection_folds_are_invariant_to_later_observations():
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
                policy=CompositionPolicy(common_factor=CommonFactorPolicy(NAMES),
                                         coverage_range=None, store_backtest_rows=True, n_backtest_paths=150),
                fixed_specs={name: EmpiricalLevelSpec() for name in NAMES},
            )
            rows.append([row for row in result.backtest_rows if row["cutoff"] == cutoff])
    assert rows[0] and rows[0] == rows[1]
