import json
import re

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    AR1Spec, ARIMASpec, BacktestConfig, CommonFactorPolicy, CompositionPolicy, ConfiguredSpec, DampedTrendSpec,
    EmpiricalLevelSpec, HierarchyNode, HierarchyVersion, InputCandidatePolicy, LocalLevelSpec,
    MedianSpec, MonthlyWorkflow, PublicationPolicy, RefitPolicy, ReplayPolicy, open_engine,
)
from time_series_lab.contracts import TimeSeries
from time_series_lab.refit import update_fitted_state


DATES = pd.date_range("2021-01-31", periods=42, freq="ME", tz="UTC")
VALUES = 100 + .25 * np.arange(len(DATES)) + 2 * np.sin(np.arange(len(DATES)) / 2)
TREE = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "identity", "1"),))
FORMULAS = {("identity", "1"): lambda v: v["x"]}


def start(engine, spec, cadence, *, first=36, publication=None):
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    app.start_workflow(
        "demo", TREE, {"x": pd.Series(VALUES[:first + 1], index=DATES[:first + 1])},
        backtest=BacktestConfig(30, horizon=24),
        composition_policy=CompositionPolicy(preselect_top_k=1, max_combinations=1,
                                             coverage_range=None, n_backtest_paths=100),
        input_policies={"x": InputCandidatePolicy((spec,))},
        n_paths=150, refit_policy=cadence, publication_policy=publication,
    )
    return app


def close(app, position, value=None):
    return app.close_month("demo", DATES[position], {"x": VALUES[position] if value is None else value}, {})


def current_model(engine, app):
    forecast = app.get_latest_forecast("demo")
    return engine.get_model_run(forecast.selected_model_runs["x"])


@pytest.mark.parametrize(("spec", "parameters", "state_key"), [
    (AR1Spec(), ("intercept", "phi", "sigma"), "last_value"),
    (ConfiguredSpec(AR1Spec(), window=24, scale="log", support="positive"),
     ("intercept", "phi", "sigma"), "last_value"),
    (ARIMASpec(order=(1, 0, 0), simulation_paths=100), ("parameters",), "history"),
    (LocalLevelSpec(), ("state_variance", "observation_variance"), "filtered_mean"),
    (DampedTrendSpec(), ("slope", "damping", "residuals"), "level"),
    (MedianSpec(12), ("level", "residuals"), None),
    (EmpiricalLevelSpec(), ("values",), None),
])
def test_update_conditions_on_new_value_without_reestimation(spec, parameters, state_key):
    previous = TimeSeries("x", DATES[:37], VALUES[:37], "ME")
    current = TimeSeries("x", DATES[:38], VALUES[:38], "ME", revision=1)
    with open_engine(":memory:") as engine:
        fit = engine._make_run(previous, spec)
        run = update_fitted_state(engine, current, fit)
    for parameter in parameters:
        np.testing.assert_array_equal(run.state[parameter], fit.state[parameter])
    if state_key:
        assert not np.array_equal(run.state[state_key], fit.state[state_key])
    assert run.diagnostics["parameter_cutoff"] == DATES[36]
    assert run.series_revision == 1 and run.cutoff == DATES[37]


@pytest.mark.parametrize("publication", [None, PublicationPolicy(outputs={"y": {"mean_min": 0}})])
def test_quarterly_survives_restart_and_compares_monthly_on_same_pairs(tmp_path, publication):
    db = tmp_path / "forecast.sqlite"
    with open_engine(db) as engine:
        app = start(engine, AR1Spec(), RefitPolicy(every_months=3, on_persistent_drift=False),
                    publication=publication)
        prior = current_model(engine, app)
        feb = close(app, 37)
        assert feb["publication"]["refit"]["x"]["action"] == "state_updated"
        feb_run = current_model(engine, app)
        assert feb_run.state["phi"] == prior.state["phi"]
        assert feb_run.state["last_value"] == VALUES[37]
        expected = feb_run.state["intercept"] + feb_run.state["phi"] * VALUES[37]
        assert app.get_latest_forecast("demo").distributions["y"].mean[0] == pytest.approx(expected, abs=.25)

    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        march = close(app, 38)
        april = close(app, 39)
        assert march["publication"]["refit"]["x"]["reason"] == "scheduled"
        assert april["publication"]["refit"]["x"]["parameter_cutoff"] == DATES[38]
        report = app.run_monthly_backtest(
            "demo", include_graph=True, policies={
                "monthly": ReplayPolicy(publication, refit_policy=RefitPolicy()),
                "quarterly": ReplayPolicy(
                    publication, refit_policy=RefitPolicy(every_months=3, on_persistent_drift=False),
                ),
            },
        )
        h1 = report.by_horizon.query("kind == 'point' and horizon == 1")
        assert set(h1["policy"]) == {"monthly", "quarterly"} and h1["n"].eq(3).all()
        events = report.events[report.events.cutoff == DATES[37]].set_index("policy")
        assert events.loc["monthly", "refit"]["x"]["reason"] == "monthly"
        assert events.loc["quarterly", "refit"]["x"]["action"] == "state_updated"
        path = tmp_path / "replay.html"
        html = report.to_html(path)
        assert path.read_text(encoding="utf-8") == html
        payload = re.search(r'<script type="application/json" id="replay-data">(.*?)</script>', html)[1]
        graph_data = json.loads(payload)
        assert graph_data["policy_updates"]["monthly"]["refit_policy"]["every_months"] == 1
        assert graph_data["policy_updates"]["quarterly"]["refit_policy"]["every_months"] == 3
        quarter = next(graph for graph in graph_data["graphs"] if graph["policy"] == "quarterly"
                       and graph["cutoff"].startswith(DATES[37].strftime("%Y-%m-%d")))
        assert quarter["update"]["refit"]["x"]["action"] == "state_updated"
        groups = graph_data["series"]
        assert {(g["policy"], g["label"], g["name"]) for g in groups} == {
            (scope, kind, name)
            for scope in ("monthly", "quarterly") for kind, name in (("Entrada", "x"), ("Saída", "y"))
        }
        inputs = next(g["rows"] for g in groups if g["policy"] == "quarterly" and g["name"] == "x")
        first = next(row for row in inputs if row[0] == DATES[36].isoformat() and row[2] == 1)
        assert first[3] == VALUES[37]
        assert any(row[3] is None for row in inputs)
        baseline = app.run_monthly_backtest("demo")
        assert baseline.events.iloc[1]["refit"]["x"]["action"] == "state_updated"
        archived = app.get_publication("demo")
        app.set_refit_policy("demo", RefitPolicy())
        assert app.get_publication("demo") == archived
        assert close(app, 40)["publication"]["refit_policy"]["every_months"] == 1


def test_drift_uses_original_h1_then_reestimates_for_the_next_forecast():
    with open_engine(":memory:") as engine:
        app = start(engine, EmpiricalLevelSpec(), RefitPolicy(every_months=3), first=34)
        close(app, 35, 1_000.)  # December has a scheduled refit.
        close(app, 36, 2_000.)
        previous = app.get_latest_forecast("demo")
        feb = close(app, 37, 3_000.)
        assert feb["previous_forecast_id"] == previous.forecast_id
        assert feb["scores"][0]["persistent"]
        assert feb["publication"]["refit"]["x"]["reason"] == "persistent_drift"
        assert feb["publication"]["refit"]["x"]["parameter_cutoff"] == DATES[37]


def test_revision_threshold_controls_early_reestimation():
    with open_engine(":memory:") as engine:
        app = start(engine, LocalLevelSpec(), RefitPolicy(every_months=3, revision_relative_tolerance=.05))
        close(app, 37)
        original = app.get_latest_forecast("demo")
        old = current_model(engine, app)
        history = app.get_actuals_as_of("demo")["x"]
        history.iloc[-4] += 1
        small = app.reload_history("demo", batch_id="small", available_at=DATES[37] + pd.Timedelta(days=2),
                                   histories={"x": history}, known_actuals={})
        history.iloc[-4] += 20
        material = app.reload_history("demo", batch_id="large", available_at=DATES[37] + pd.Timedelta(days=3),
                                      histories={"x": history}, known_actuals={})
        assert small["publication"]["refit"]["x"]["action"] == "state_updated"
        assert material["publication"]["refit"]["x"]["reason"] == "material_revision"
        assert material["publication"]["refit"]["x"]["parameter_cutoff"] == DATES[37]
        assert current_model(engine, app).state["state_variance"] != old.state["state_variance"]
        assert app.get_closing("demo", DATES[37])["forecast_id"] == original.forecast_id
        replay = app.run_monthly_backtest("demo")
        reloads = replay.events.query("kind == 'reload'")
        assert [row["x"]["reason"] for row in reloads["refit"]] == [None, "material_revision"]


@pytest.mark.parametrize("factor_forecast", ["seasonal_ar1", "engine"])
def test_shared_factor_keeps_loadings_and_refreshes_the_current_factor(factor_forecast):
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "sum", "1"),))
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas={("sum", "1"): lambda v: v["x"] + v["z"]})
        app.start_workflow(
            "demo", tree, {name: pd.Series(multiplier * VALUES[:37], index=DATES[:37])
                           for name, multiplier in (("x", 1.), ("z", 2.))},
            backtest=BacktestConfig(30, horizon=24),
            composition_policy=CompositionPolicy(
                preselect_top_k=1, max_combinations=1, coverage_range=None, n_backtest_paths=100,
                common_factor=CommonFactorPolicy(
                    ("x", "z"), factor_forecast=factor_forecast, factor_candidates=("local_level",),
                ),
            ),
            input_policies={name: InputCandidatePolicy((EmpiricalLevelSpec(),)) for name in ("x", "z")},
            n_paths=100, refit_policy=RefitPolicy(every_months=3, on_persistent_drift=False),
        )
        first = app.get_latest_forecast("demo").metadata["common_factor"]
        result = app.close_month("demo", DATES[37], {"x": VALUES[37], "z": 2 * VALUES[37]}, {})
        state = app.get_latest_forecast("demo").metadata["common_factor"]
        assert state["parameter_cutoff"] == DATES[36] and state["factor_index"][-1] == DATES[37]
        assert state["loadings"] == first["loadings"] and state["rho"] == first["rho"]
        np.testing.assert_allclose(state["factor_values"][:-1], first["factor_values"])
        if factor_forecast == "engine":
            assert state["temporal_fit"]["diagnostics"]["parameter_cutoff"] == DATES[36]
        assert all(item["action"] == "state_updated" for item in result["publication"]["refit"].values())
