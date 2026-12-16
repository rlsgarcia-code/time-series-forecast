from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, ConfiguredSpec, DampedTrendSpec,
    EmpiricalLevelSpec, EnsembleSpec, HierarchyNode, HierarchyVersion, InputCandidatePolicy,
    LocalLevelSpec, LocalLinearTrendSpec, MedianSpec, MonthlyWorkflow, ReplayPolicy,
    ValidationError, open_engine,
)


def series():
    dates = pd.date_range("2020-01-31", periods=60, freq="ME", tz="UTC")
    values = np.abs(np.arange(60) - 26) + 4 + np.random.default_rng(17).normal(0, .2, 60)
    return pd.Series(values, index=dates)


def test_fit_scale_window_and_original_revision_in_diagnostics():
    with open_engine(":memory:") as engine:
        original = series()
        engine.variable("x", original)
        specs = [ConfiguredSpec(spec, window=36, support="positive", scale="log")
                 for spec in (MedianSpec(), DampedTrendSpec(seasonal_period=12), LocalLevelSpec(),
                              LocalLinearTrendSpec(), EnsembleSpec((MedianSpec(), AR1Spec())))]
        fits = [engine.fit("x", spec) for spec in specs]
        engine.repository.update_series(replace(engine.get_series("x"), revision=1, values=original.values + 100),
                                        expected_revision=0)
        for fit in fits:
            diagnostic = engine.diagnose("x", model_ref=fit.model_run_id, max_lag=4)
            assert diagnostic.scale == "log"
            assert len(diagnostic.timestamps) <= 36
            np.testing.assert_allclose(diagnostic.observed, np.log(original.loc[diagnostic.timestamps]))
            np.testing.assert_allclose(diagnostic.residuals, diagnostic.observed - diagnostic.fitted_values, atol=1e-12)


def test_local_trend_turning_point_joint_covariance_and_mixture_weights(tmp_path):
    db = tmp_path / "states.sqlite3"
    with open_engine(db) as engine:
        x = series()
        engine.variable("x", x)
        trend = LocalLinearTrendSpec(observation_variance=.05)
        assert engine.fit("x", trend, cutoff=x.index[20]).diagnostics["slope"] < 0
        run = engine.fit("x", trend)
        assert run.diagnostics["slope"] > 0
        dist = engine.forecast("x", 24, model_ref=run.model_run_id).distribution
        assert np.all(np.diff(dist.variance) > 0)
        assert dist.covariance[0, 1] > 0
        assert np.linalg.eigvalsh(dist.covariance).min() > 0
        np.testing.assert_allclose(np.diff(dist.mean), run.diagnostics["slope"])
        spec = EnsembleSpec((trend, EmpiricalLevelSpec()), validation_months=6, regularization=.2)
        ensemble = engine.fit("x", spec)
        weights = ensemble.state["weights"]
        assert weights.sum() == pytest.approx(1) and .5 < weights[0] <= .9
        ref = ensemble.model_run_id
        first = engine.simulate("x", 6, 400, model_ref=ref, seed=7).paths
        assert np.all(np.isfinite(first))
    with open_engine(db) as engine:
        again = engine.simulate("x", 6, 400, model_ref=ref, seed=7)
        np.testing.assert_array_equal(again.paths, first)
        assert engine.get_model_run(ref).spec == spec
    with pytest.raises(ValidationError):
        EnsembleSpec((trend, AR1Spec()), weights=(1.1, -.1))
    with pytest.raises(ValidationError):
        LocalLinearTrendSpec(slope_variance=-1)


def test_mixture_picks_one_component_per_path_and_common_seeds():
    with open_engine(":memory:") as engine:
        # The centered bootstrap supports of the two models are disjoint.
        x = series()
        x.iloc[:-2], x.iloc[-2:] = 0., 10.
        engine.variable("x", x)
        first, second = MedianSpec(2), MedianSpec(60)
        ensemble = EnsembleSpec((first, second), weights=(.5, .5))
        fitted = engine.fit("x", ensemble)
        paths = engine.simulate("x", 24, 1500, model_ref=fitted.model_run_id, seed=12).paths
        assert .45 < np.mean((paths == 10).all(axis=1)) < .55
        assert np.all((paths == 10).all(axis=1) | (paths < 10).all(axis=1))
        specs = [MedianSpec(4), EmpiricalLevelSpec()]
        config = BacktestConfig(40, horizon=4)
        a = engine.backtest("x", specs, config)
        b = engine.backtest("x", specs[::-1], config)
        key = lambda row: (row["candidate_id"], row["origin"], row["horizon"])
        assert sorted(a.rows, key=key) == sorted(b.rows, key=key)


def test_long_horizons_and_calibration_after_warmup():
    with open_engine(":memory:") as engine:
        x = series()
        app = MonthlyWorkflow(engine, formulas={("formula", "1"): lambda v: v["x"] + 1})
        app.start_workflow(
            "demo", HierarchyVersion((HierarchyNode("r", None, "leaf", "y", "formula", "1"),)),
            {"x": x.iloc[:32]}, backtest=BacktestConfig(22, horizon=24), n_paths=100,
            input_policies={"x": InputCandidatePolicy((LocalLinearTrendSpec(),))},
            composition_policy=CompositionPolicy(n_backtest_paths=100, coverage_range=None),
        )
        for t, value in x.iloc[32:].items():
            app.close_month("demo", t, {"x": value}, {})
        report = app.replay("demo", policies={"p": ReplayPolicy()}, cumulative_window=(1, 3))
        assert report.summary.iloc[0].n_long == sum(range(5, 17))
        point = report.by_horizon.query("kind == 'point'").set_index("horizon")
        assert point.loc[24, "n"] == 5
        assert point.loc[1, "n_calibrated"] == 8
        assert point.loc[24, "n_calibrated"] == 0
        assert report.by_horizon.query("kind == 'cumulative'").iloc[0].n_calibrated == 4
        assert (report.cells.calibrated_upper >= report.cells.upper).all()
