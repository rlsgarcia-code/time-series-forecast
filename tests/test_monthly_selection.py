from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CompositionPolicy, ConfiguredSpec,
    DampedTrendSpec, EmpiricalDistribution, EmpiricalLevelSpec, ForecastEngine,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, KnownVintage, MedianSpec,
    MonthlySelectionObjective, MonthlyWorkflow, ValidationError, open_engine,
)
from time_series_lab.adapters import built_in_adapters
from time_series_lab.composition_selection import central_challengers, central_metrics
from time_series_lab.contracts import ModelCapabilities, ModelRegistry, content_id
from time_series_lab.sqlite_repository import SQLiteRepository


def test_central_metrics_preserve_partial_h1_and_sum_signed_errors_before_absolute():
    cutoffs = pd.date_range("2024-01-31", periods=3, freq="ME", tz="UTC")
    rows = [
        {"cutoff": cutoff, "horizon": index, "error": error}
        for cutoff, values in zip(cutoffs, [(4, -4), (-2, 0), (10,)], strict=True)
        for index, error in enumerate(values, 1)
    ]
    metrics = central_metrics(rows, MonthlySelectionObjective(
        "total", cumulative_window=(1, 2), half_life_months=1,
    ))
    assert metrics["h1"] == pytest.approx({"n": 3, "mae": 12 / 1.75, "bias": 10 / 1.75})
    assert metrics["cumulative"] == pytest.approx({"n": 2, "mae": 2 / 1.5, "bias": -2 / 1.5})


def test_challenger_must_match_both_point_forecast_baselines():
    specs = [MedianSpec(), EmpiricalLevelSpec(), DampedTrendSpec(), DampedTrendSpec(damping=.8)]

    def score(spec, h1, cumulative, crps):
        return {"combination_id": content_id("combination", {"x": spec}),
                "central_objective": {"h1": {"mae": h1, "n": 8}, "cumulative": {"mae": cumulative, "n": 5}},
                "aggregate_normalized_crps": crps}

    reference, incumbent, rejected, winner = (
        score(spec, *metrics) for spec, metrics in zip(
            specs, [(1, 2, .6), (2, 1, .8), (1, 1.5, .1), (1, 1, .5)], strict=True,
        )
    )
    valid, _, _ = central_challengers(
        [reference, incumbent, rejected, winner], objective=MonthlySelectionObjective("total"),
        names=("x",), reference=(specs[0],), incumbent={"x": specs[1]},
    )
    assert valid == [winner]
    assert rejected["central_rejections"][0].startswith("cumulative:")


def test_configured_models_use_fold_local_history_original_units_and_stl_without_seasonal():
    dates = pd.date_range("2020-01-31", periods=49, freq="ME", tz="UTC")
    indices = np.arange(len(dates))
    pure_seasonality = 100 + 10 * np.sin(2 * np.pi * indices / 12)
    observed = pd.Series(pure_seasonality, index=dates)
    observed.iloc[30] = 500
    observed.iloc[-1] = 1_000
    with open_engine(":memory:") as engine:
        engine.variable("x", observed)
        spec = ConfiguredSpec(MedianSpec(simulation_paths=100), window=24,
                              outlier_mad=3, support="positive", scale="log")
        run = engine.fit("x", spec, cutoff=dates[-2])
        assert run.diagnostics["training_observations"] == 24
        assert run.diagnostics["training_outliers_treated"] == 1
        assert engine.get_series("x").values[-1] == 1_000
        assert engine.get_series("x").values[30] == 500
        report = engine.backtest("x", [spec], BacktestConfig(47, horizon=24, seed=9))
        assert any(row["actual"] == 1_000 for row in report.rows)
        assert all(80 < row["mean"] < 120 for row in report.rows)
        engine.variable("clean", pd.Series(pure_seasonality, index=dates))
        stl = engine.fit("clean", DampedTrendSpec(seasonal_period=12, simulation_paths=100))
        forecast = engine.forecast("clean", 24, model_ref=stl.model_run_id)
        np.testing.assert_allclose(forecast.distribution.mean, 100, atol=1e-10)
        log_model = engine.fit("x", spec)
        forecast = engine.forecast("x", 24, model_ref=log_model.model_run_id)
        assert np.all(forecast.distribution.paths > 0)


@dataclass(frozen=True)
class NegativeAtEnd:
    family = "negative_at_end"


class NegativeAtEndAdapter:
    family = "negative_at_end"
    version = "1"
    capabilities = ModelCapabilities()

    def fit(self, series, spec):
        return {}, {}

    def forecast(self, run, horizon, *, seed):
        paths = np.ones((2, horizon))
        if horizon >= 24:
            paths[:, 23] = -1
        return EmpiricalDistribution(paths)


def test_candidate_is_rejected_for_full_horizon_without_losing_partial_scores():
    dates = pd.date_range("2020-01-31", periods=39, freq="ME", tz="UTC")
    with SQLiteRepository(":memory:") as repository:
        engine = ForecastEngine(repository=repository,
                                models=ModelRegistry((*built_in_adapters(), NegativeAtEndAdapter())))
        x = engine.variable("x", pd.Series(10 + np.sin(np.arange(39)), index=dates))
        policy = InputCandidatePolicy((NegativeAtEnd(), MedianSpec(simulation_paths=100)),
                                      support="positive")
        config = BacktestConfig(30, horizon=24)
        report = engine.backtest("x", policy.specifications(), config)
        assert len(report.rejections) == 9
        run = engine.backtest_expression(
            {"total": x + 1}, backtest=config, input_policies={"x": policy},
            policy=CompositionPolicy(coverage_range=None, n_backtest_paths=100),
        )
        assert run.selected_specs["x"].family == "median"
        assert any(row["family"] == "negative_at_end" and row["cutoff"] == dates[-1] for row in run.rejections)
        output = run.scores[0]["by_output"]["total"]
        assert output["by_horizon"][1]["n"] == 9
        assert output["by_horizon"][24]["n"] == 0
        assert len(engine.compose({"total": x + 1}, model_ref=run, horizon=24).targets) == 24


def test_monthly_review_keeps_publications_and_exposes_evidence_after_reopen(tmp_path):
    path = tmp_path / "monthly.sqlite"
    dates = pd.date_range("2020-01-31", periods=69, freq="ME", tz="UTC")
    index = np.arange(len(dates))
    values = {"a": 30 + index * .3 + np.sin(index), "c": 2 + .2 * np.sin(index),
              "d": np.where(index % 6 == 0, -.6, 0)}
    b_values = 1 + index * .01
    b = pd.Series(b_values, index=dates)
    formulas = {("product", "1"): lambda x: x["a"] * x["b"] * x["c"] + x["d"],
                ("offset", "1"): lambda x: x["d"]}
    hierarchy = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("y", "root", "leaf", "y", "product", "1"),
        HierarchyNode("offset", "root", "leaf", "offset", "offset", "1"),
    ))
    specs = {
        "a": InputCandidatePolicy((MedianSpec(simulation_paths=100), DampedTrendSpec(simulation_paths=100)),
                                  windows=(None, 36), support="positive", scale="log"),
        "c": InputCandidatePolicy((MedianSpec(simulation_paths=100), DampedTrendSpec(simulation_paths=100)),
                                  support="positive", scale="log"),
        "d": InputCandidatePolicy((EmpiricalLevelSpec(),)),
    }
    vintages = tuple(KnownVintage("b", t, dates[0], float(b.loc[t])) for t in dates[:67])
    revision = KnownVintage("b", dates[40], dates[39], float(b.loc[dates[40]]) + .25)
    new_vintage = KnownVintage("b", dates[67], dates[43], float(b.loc[dates[67]]) + .25)
    config = BacktestConfig(30, horizon=24, seed=42)
    composition = CompositionPolicy(preselect_top_k=2, max_combinations=4, n_backtest_paths=100,
                                    dependency="independent", coverage_range=None, store_backtest_rows=True)

    with open_engine(path) as engine:
        workflow = MonthlyWorkflow(engine, formulas=formulas)
        published = workflow.start_workflow(
            "review", hierarchy, {k: pd.Series(v[:43], index=dates[:43]) for k, v in values.items()},
            known_actuals={"b": b.iloc[:43]}, vintages=(*vintages, revision), backtest=config,
            input_policies=specs, composition_policy=composition, n_paths=100,
        )
        np.testing.assert_array_equal(published.distributions["total"].paths,
                                      published.distributions["y"].paths + published.distributions["offset"].paths)

    with open_engine(path) as engine:
        workflow = MonthlyWorkflow(engine, formulas=formulas)
        workflow.close_month("review", dates[43], {k: float(v[43]) for k, v in values.items()},
                             {"b": float(b.iloc[43])}, vintages=(new_vintage,))
        previous = workflow.get_latest_forecast("review")
        objective = MonthlySelectionObjective("total", (1, 3), min_origins=4, half_life_months=6)
        review = workflow.review_models("review", objective=objective)
        assert workflow.get_review("review", review["review_id"])["search_diagnostics"] == review["search_diagnostics"]
        assert review["search_diagnostics"]["combinations"] <= 4
        assert review["search_diagnostics"]["impact_probes"]
        assert review["search_diagnostics"]["inputs_varied"] == 2
        refs = {row["central_objective"]["h1"]["n"] for row in review["scores"]}
        accumulated = {row["central_objective"]["cumulative"]["n"] for row in review["scores"]}
        assert refs == {14}
        assert accumulated == {12}
        keys_by_combination = []
        for row in review["scores"]:
            paired = engine.get_backtest_rows(
                review["challenger_id"], output="total", combination_id=row["combination_id"],
            )
            assert not paired.empty
            keys_by_combination.append(frozenset(zip(paired["cutoff"], paired["target"], strict=True)))
        assert len(set(keys_by_combination)) == 1
        published_plan = previous.input_paths["b"]
        np.testing.assert_allclose(published_plan[:, -1], new_vintage.value)
        # The revised plan at target 40 can affect predictions, never the realized output.
        actual_y = values["a"][40] * b.iloc[40] * values["c"][40] + 2 * values["d"][40]
        np.testing.assert_allclose(paired.loc[paired["target"] == dates[40], "actual"], actual_y)
        assert workflow.get_latest_forecast("review").forecast_id == previous.forecast_id
        assert engine.get_composed_forecast(published.forecast_id).forecast_id == published.forecast_id
        assert len(previous.targets) == 24

        insufficient = workflow.review_models("review", objective=MonthlySelectionObjective("total", (1, 24)))
        assert insufficient["decision"] == "no_qualified_challenger"
        assert insufficient["challenger"] is None
        with pytest.raises(ValidationError, match="challenger elegível"):
            workflow.approve_selection("review", insufficient["review_id"], analyst="analyst",
                                       rationale="checked", long_horizon_adequate=True)
        assert workflow.get_latest_forecast("review").forecast_id == previous.forecast_id
