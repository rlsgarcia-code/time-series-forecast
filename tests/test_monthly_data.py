import logging
from os import getpid

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, MonthlyData, MonthlyWorkflow, ReplayPolicy, RepositoryConflictError,
    ValidationError, open_engine, run_monthly_backtest,
)


def example():
    months = pd.date_range("2022-01-31", periods=64, freq="ME", tz="America/Bahia")
    realized = pd.DataFrame({
        "volume": 12 + np.arange(40) % 4,
        "schedule": 2.0,
        "offset": np.arange(40) % 3,
    }, index=months[:40])
    realized.loc[months[:3], "offset"] = np.nan
    vintages = pd.DataFrame({
        "input_name": "schedule", "target": months,
        "as_of": [months[0]] * 62 + [months[38], months[39]],
        "value": 2.0,
    })
    # Revisão do valor conhecido para o segundo alvo de teste.
    vintages.loc[len(vintages)] = ["schedule", months[39], months[38], 3.0]
    realized.loc[months[39], "schedule"] = 3.0
    return months, realized, vintages


def test_monthly_data_splits_each_input_and_versions():
    months, realized, vintages = example()
    data = MonthlyData(realized.to_dict("series"), initial_cutoff=months[37],
                       known=("schedule",), vintages=vintages)
    initial = data.initial_inputs()
    assert len(initial["histories"]["volume"]) == 38
    assert initial["histories"]["offset"].index[0] == months[3]
    assert set(initial["known_actuals"]) == {"schedule"}
    assert all(v.as_of <= months[37] for v in initial["vintages"])
    first, second = data.iter_closings()
    assert first["month"] == months[38] and second["month"] == months[39]
    assert first["known_actuals"] == {"schedule": 2}
    assert second["known_actuals"] == {"schedule": 3}
    assert [v.target for v in first["vintages"]] == [months[62], months[39]]
    assert [v.target for v in second["vintages"]] == [months[63]]


def test_monthly_data_rejects_a_gap_in_an_input():
    months, realized, vintages = example()
    realized.loc[months[25], "offset"] = np.nan
    with pytest.raises(ValidationError, match="gaps"):
        MonthlyData(realized, initial_cutoff=months[37], known=("schedule",), vintages=vintages)


def test_direct_and_recorded_backtests_agree_on_generic_formulas():
    months, realized, vintages = example()
    data = MonthlyData(realized, initial_cutoff=months[37], known=("schedule",), vintages=vintages)
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("g1", "root", "group", "grupo"),
        HierarchyNode("a", "g1", "leaf", "y1", "linear", "1"),
        HierarchyNode("b", "root", "leaf", "y2", "ratio", "1"),
    ))
    formulas = {
        ("linear", "1"): lambda v: v["volume"] - v["offset"],
        ("ratio", "1"): lambda v: v["volume"] / v["schedule"],
    }
    backtest = BacktestConfig(30, horizon=24)
    composition = CompositionPolicy(preselect_top_k=1, max_combinations=1, coverage_range=None,
                                    n_backtest_paths=100, dependency="independent")
    inputs = {n: InputCandidatePolicy((EmpiricalLevelSpec(),)) for n in ("volume", "offset")}
    policy = ReplayPolicy(backtest=backtest, composition_policy=composition, input_policies=inputs)
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        writes = engine.repository._connection.total_changes
        direct = app.run_monthly_backtest(
            "demo", data=data, hierarchy=tree, policies={"top1": policy}, n_paths=150,
            end=months[38], evaluation_end=months[39], include_graph=True,
        )
        assert engine.repository._connection.total_changes == writes

        app.start_workflow("demo", tree, data, backtest=backtest, composition_policy=composition,
                           input_policies=inputs, n_paths=150)
        receipts = app.close_months("demo", data)
        assert len(receipts) == 2
        assert all(receipt["idempotent_replay"] for receipt in app.close_months("demo", data))
        recorded = app.run_monthly_backtest(
            "demo", policies={"top1": policy}, end=months[38], evaluation_end=months[39],
        )

    pd.testing.assert_frame_equal(direct.by_horizon, recorded.by_horizon)
    pd.testing.assert_frame_equal(direct.summary, recorded.summary)
    planned = direct.input_levels.query("input == 'schedule' and horizon == 1")
    assert planned["mode"].eq("known").all()
    assert planned["mean"].tolist() == [2., 3.]
    assert planned["actual"].tolist() == [2., 3.]
    assert not recorded.graphs and len(direct.graphs) == 2
    last = direct.graphs[-1]
    nodes = {n["name"]: n for n in last["nodes"]}
    assert nodes["volume"]["kind"] == "forecast" and nodes["schedule"]["kind"] == "known"
    assert nodes["schedule"]["value"] == 2.  # Realized at the cutoff, even though H1 is planned at 3.
    at_cutoff = realized.loc[months[38]]
    assert nodes["total"]["value"] == pytest.approx(
        at_cutoff.volume - at_cutoff.offset + at_cutoff.volume / at_cutoff.schedule,
    )
    assert {"− · 1", "− · 2", "÷ · 1", "÷ · 2", "+"} <= {edge["label"] for edge in last["edges"]}
    assert sum(edge["source"] == nodes["volume"]["id"] for edge in last["edges"]) == 2
    summary = last["aggregate"]
    assert dict(summary["observed"])[months[38]] == pytest.approx(nodes["total"]["value"])
    assert months[39] not in dict(summary["observed"])
    cells = direct.cells.query("output == 'total' and kind == 'point'").query("cutoff == @last['cutoff']")
    assert summary["windows"][0][1][0] == pytest.approx(cells.iloc[:2]["mean"].sum())
    accumulations = last["accumulations"]
    input_summary = accumulations["Entrada"]["volume"]
    assert dict(input_summary["observed"])[months[38]] == at_cutoff.volume
    assert months[39] not in dict(input_summary["observed"])
    inputs_at_cutoff = direct.input_levels.query("input == 'volume' and cutoff == @last['cutoff']")
    assert input_summary["windows"][0][1][0] == pytest.approx(inputs_at_cutoff.iloc[:2]["mean"].sum())
    assert accumulations["Entrada"]["schedule"]["windows"][0][0] == [3., 3., 3.]
    group_summary = accumulations["Saída"]["grupo"]
    assert dict(group_summary["observed"])[months[38]] == at_cutoff.volume - at_cutoff.offset
    assert group_summary["windows"][0][0][0] == pytest.approx(
        direct.cells.query("output == 'grupo' and kind == 'point' and horizon == 1 and cutoff == @last['cutoff']")
        .iloc[0]["mean"]
    )
    fit = last["inspection"]["Entrada"]["volume"]
    assert fit["history"][-1][:2] == [months[38].strftime("%Y-%m"), at_cutoff.volume]
    assert all(row[0] <= months[38].strftime("%Y-%m") for row in fit["history"])
    published = next(row for row in fit["models"] if row["published"])
    assert published["detail"]["equations"]
    choices = published["sliders"]["location"]
    assert sum(bool(choice.get("reference")) for choice in choices) == 1
    scenario = next(choice for choice in choices if not choice.get("reference"))
    assert len(scenario["future"]) == 24
    assert np.isfinite(scenario["future"][0][3])
    assert np.isnan(scenario["future"][1][3])  # Only H1 was observed after this cutoff.
    assert scenario["future"][0][0] != inputs_at_cutoff.iloc[0]["mean"]
    leaf = last["inspection"]["Saída"]["y1"]
    assert leaf["history"][-1][1] == at_cutoff.volume - at_cutoff.offset
    assert any(row["input"] == "volume" and row["sliders"] for row in leaf["models"])
    evidence = direct.graph_selections[last["selection_id"]]
    assert {row["input"] for row in evidence["inputs"]} == {"volume", "offset"}
    assert evidence["combinations"][0]["outputs"]["grupo"]["n"] > 0
    html = direct.to_html()
    assert 'id="cutoff-slider"' in html and 'id="graph-viewport"' in html
    assert 'id="aggregate-start"' in html and 'id="mae-window"' in html and 'id="series-window"' in html
    assert 'aria-controls="aggregate-chart-window"' in html and 'id="aggregate-chart-rows"' in html
    assert 'id="replay-expand"' in html and 'id="parameter-slider"' in html
    assert 'id="arrange-windows"' in html and 'id="window-switcher"' in html
    assert 'id="model-preview-horizon"' in html
    assert 'id="screening-window"' in html
    screening = last["screening"]
    assert screening["inputs"]["volume"]["cutoff"] == months[38]
    assert screening["inputs"]["volume"]["views"]["level"]["n"] == 39
    assert screening["inputs"]["volume"]["views"]["difference"]["n"] == 38
    assert screening["outputs"]["grupo"] == ["volume", "offset"]
    assert published["by_horizon"][0]["n"] > 0
    assert len(published["by_horizon"]) < 24
    assert 'id="aggregate-chart-window"' not in recorded.to_html()
    rows = direct.cells.query("kind == 'point' and horizon == 1")
    assert set(rows.output) == {"y1", "y2", "grupo", "total"}
    ratio = rows.loc[rows.output == "y2"].set_index("target").loc[months[39]]
    assert ratio.actual == pytest.approx(realized.loc[months[39], "volume"] / 3)


def test_marginal_horizon_metrics_exclude_substitutions_and_partial_targets():
    from time_series_lab.composition import _marginal_by_horizon

    def record(actual, mean, crps, fallback=False):
        return dict(actual=actual, mean=mean, crps=crps, lower=np.array(mean) - 2,
                    upper=np.array(mean) + 2, used_fallback=fallback)

    scores = _marginal_by_horizon([
        record([4, 10], [3, 6], [0.5, 3]),
        record([1], [3], [1]),
        record([99, 99], [3, 3], [9, 9], fallback=True),
    ])
    assert scores == [
        {"n": 2, "mae": 1.5, "crps": .75, "bias": -.5, "coverage": 1.},
        {"n": 1, "mae": 4., "crps": 3., "bias": 4., "coverage": 0.},
    ]


def test_accumulated_quantiles_use_pathwise_sums():
    from types import SimpleNamespace

    from time_series_lab import ForecastVariable
    from time_series_lab.replay_graph import history_and_windows

    month = pd.Timestamp("2025-12-31", tz="UTC")
    expression = ForecastVariable.leaf("x", mode="forecast", source="x") * 2
    forecast = SimpleNamespace(paths={"total": np.array([[0., 100.], [100., 0.]])})
    result = history_and_windows(expression, {"x": {month: 7.}}, forecast, "total")
    assert result["observed"] == [[month, 14.]]
    assert result["windows"][0][0] == [50., 2.5, 97.5]
    assert result["windows"][0][1] == [100., 100., 100.]


def test_run_monthly_backtest_defaults_to_top1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    months = pd.date_range("2022-01-31", periods=34, freq="ME", tz="UTC")
    data = MonthlyData(pd.DataFrame({"x": np.ones(len(months))}, index=months), initial_cutoff=months[31])
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "formula", "1"),))
    report = run_monthly_backtest(data, tree, formulas={("formula", "1"): lambda v: 2 * v["x"]},
                                  n_paths=100, end=months[32], evaluation_end=months[33], include_graph=True)
    assert set(report.publications["policy"]) == {"top1"}
    h1 = report.by_horizon.query("kind == 'point' and horizon == 1").iloc[0]
    assert h1["n"] == 2 and h1["mae"] == 0
    evidence = report.graph_selections[report.graphs[0]["selection_id"]]
    assert {row["family"] for row in evidence["inputs"]} == {
        "constant", "empirical_level", "median", "damped_trend", "ar1", "arima",
        "local_level", "local_linear_trend", "ensemble", "garch11", "markov_switching",
    }
    assert len(evidence["inputs"]) > 14
    assert len(evidence["combinations"]) == 1
    assert next(row for row in evidence["inputs"] if row["family"] == "ar1")["origins"] == 0
    assert not list(tmp_path.iterdir())


def test_monthly_screening_adds_seasonality_and_preserves_catalog(monkeypatch):
    from time_series_lab import CandidatePolicy
    from time_series_lab import composition

    earliest = {}
    evaluate = composition._univariate_records

    def record_origins(*args, **kwargs):
        records, paths = evaluate(*args, **kwargs)
        for model, origin in (kwargs.get("candidate_origins") or {}).items():
            samples = records.get(composition._spec_id(model), ())
            assert all(sample["origin"] >= origin for sample in samples)
            if samples:
                earliest[model] = min(sample["origin"] for sample in samples)
        return records, paths

    monkeypatch.setattr(composition, "_univariate_records", record_origins)
    months = pd.date_range("2021-01-31", periods=61, freq="ME", tz="UTC")
    time = np.arange(len(months))
    values = 30 + .2 * time + 4 * np.sin(time * 2 * np.pi / 5) + np.random.default_rng(90).normal(0, .5, len(time))
    data = MonthlyData(pd.DataFrame({"x": values}, index=months), initial_cutoff=months[35])
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "formula", "1"),))
    top1 = CompositionPolicy(preselect_top_k=1, max_combinations=1, coverage_range=None, n_backtest_paths=100)
    report = run_monthly_backtest(
        data, tree, formulas={("formula", "1"): lambda v: 2 * v["x"]},
        policies={"triagem": ReplayPolicy(composition_policy=top1),
                  "fixo": ReplayPolicy(composition_policy=top1, candidate_policy=CandidatePolicy(
                      exhaustive=True, max_candidates=None))},
        n_paths=100, end=months[35], evaluation_end=months[-1], include_graph=True,
    )
    by_policy = {graph["policy"]: report.graph_selections[graph["selection_id"]] for graph in report.graphs}
    expanded, fixed = by_policy["triagem"], by_policy["fixo"]
    assert len(fixed["inputs"]) == 27
    assert {row["candidate_id"] for row in expanded["inputs"]} > {row["candidate_id"] for row in fixed["inputs"]}
    season = next(row for row in expanded["decisions"]["x"] if row["rule"] == "screening_seasonal")
    assert "5 meses" in season["reason"] and season["cutoff"] <= months[35]
    score = next(row for row in expanded["inputs"] if row["specification"] == season["specification"])
    assert score["origins"] > 0 and score["screening_comparison"]["paired_origins"] >= 3
    assert earliest
    assert len(expanded["combinations"]) == len(fixed["combinations"]) == 1
    assert report.by_horizon.query("kind == 'point' and horizon == 24")["n"].eq(1).all()
    assert "Picos repetidos" in report.to_html()


def test_sync_workflow_creates_and_resumes_in_the_same_database(tmp_path):
    months, realized, vintages = example()
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "formula", "1"),))
    formulas = {("formula", "1"): lambda v: v["volume"] * v["schedule"] + v["offset"]}
    options = dict(initial_cutoff=months[37], known=("schedule",), vintages=vintages)
    first = MonthlyData(realized.iloc[:-1], **options)
    updated = MonthlyData(realized, **options)
    database = tmp_path / "forecast.sqlite3"

    with open_engine(database) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        receipts = app.sync_workflow("demo", tree, first, n_paths=100)
        assert len(receipts) == 1
        original = app.get_publication("demo")
        assert original["cutoff"] == months[38]
        assert len(app.inspect_execution("demo").combinations()) == 1
        assert app._state("demo")["candidate_policy"]["exhaustive"]
        selection_id = original["selection_run_id"]
        assert engine.repository.get_selection_backtest_paths(selection_id)["origins"]

    with open_engine(database) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        assert app.sync_workflow("demo", tree, first) == []
        assert app.get_publication("demo") == original
        graph = app.evaluate_selected_models("demo", base_date=first.initial_cutoff, historical="archived")
        assert len(graph.graphs) > 1 and graph.graphs[-1]["cutoff"] == first.initial_cutoff
        assert 'id="cutoff-slider"' in graph.to_html(tmp_path / "backtest.html")
        assert len(app.sync_workflow("demo", tree, updated)) == 1
        assert app.sync_workflow("demo", tree, updated) == []
        assert app.get_closing("demo", months[38])["publication"] == original
        report = app.run_monthly_backtest("demo")
        assert set(report.publications["policy"]) == {"baseline"}
        assert report.by_horizon.query("kind == 'point' and horizon == 1").iloc[0]["n"] == 2

        corrected = realized.copy()
        corrected.loc[months[8], "volume"] += 1
        with pytest.raises(RepositoryConflictError, match="reload_history"):
            app.sync_workflow("demo", tree, MonthlyData(corrected, **options))
        corrected = realized.copy()
        corrected.loc[months[38], "volume"] += 1
        with pytest.raises(RepositoryConflictError, match="reload_history"):
            app.sync_workflow("demo", tree, MonthlyData(corrected, **options))
        changed_tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "other", "formula", "1"),))
        with pytest.raises(RepositoryConflictError, match="activate_hierarchy"):
            app.sync_workflow("demo", changed_tree, updated)


def test_parallel_marginals_match_sequential_replay_and_report_progress(caplog):
    months, realized, vintages = example()
    data = MonthlyData(realized, initial_cutoff=months[37], known=("schedule",), vintages=vintages)
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "formula", "1"),))
    formulas = {("formula", "1"): lambda v: v["volume"] * v["schedule"] + v["offset"]}
    inputs = {n: InputCandidatePolicy((EmpiricalLevelSpec(),)) for n in ("volume", "offset")}
    policy = ReplayPolicy(
        backtest=BacktestConfig(30, horizon=24),
        composition_policy=CompositionPolicy(1, 1, n_backtest_paths=100, coverage_range=None),
        input_policies=inputs,
    )
    options = dict(formulas=formulas, policies={"top1": policy}, n_paths=100)
    window = ("2025-03", "2025-04")
    serial = run_monthly_backtest(data, tree, **options, calendar_window=window)

    caplog.set_level(logging.INFO, logger="time_series_lab.execution")
    with open_engine(":memory:", n_cpus=2) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        receipts = app.sync_workflow(
            "monthly", tree, data, source_label="snapshot de teste", backtest=policy.backtest,
            composition_policy=policy.composition_policy, input_policies=inputs, n_paths=100,
        )
        assert len(receipts) == 2
        assert app.get_latest_forecast("monthly").forecast_id == serial.publications.forecast_id.iloc[-1]
        sync_events = [record.lab for record in caplog.records]
        caplog.clear()
        parallel = app.run_monthly_backtest("monthly", policies={"top1": policy}, calendar_window=window)

    pd.testing.assert_frame_equal(serial.cells, parallel.cells)
    pd.testing.assert_frame_equal(serial.by_horizon, parallel.by_horizon)
    assert serial.publications.forecast_id.tolist() == parallel.publications.forecast_id.tolist()
    manifest = next(row for row in sync_events if row["event"] == "sync.input")
    assert manifest["source_label"] == "snapshot de teste"
    assert manifest["columns"][-1]["observations"] == 37
    assert manifest["vintages"] == len(vintages)
    assert [row["completed"] for row in sync_events if row["event"] == "sync.month.completed"] == [1, 2]

    events = [record.lab for record in caplog.records]
    assert len({row["run_id"] for row in events}) == 1
    graph = next(row for row in events if row["event"] == "graph.validated")
    assert graph["nodes"][0]["inputs"] == ["offset", "schedule", "volume"]
    marginal = next(row for row in events if row["event"] == "marginal.started")
    assert (marginal["workers"], marginal["execution_mode"], marginal["replay_policy"]) == (2, "processes", "top1")
    completed = [row for row in events if row["event"] == "marginal.input.completed"]
    assert {row["input"] for row in completed} == {"volume", "offset"}
    assert [row["completed"] for row in completed] == [1, 2]
    assert all(row["worker_pid"] != getpid() for row in completed)
    assert all("EmpiricalLevelSpec(" in row["preselected_model"] for row in completed)
    assert all(row["calendar_window"] == window for row in completed)
    assert all(row["n_cuts"] == 0 and row["mae_cumulative"] is None and row["mape_cumulative_pct"] is None
               for row in completed)
    chosen = next(row["selected_models"] for row in events if row["event"] == "selection.applied")
    assert {row["input"]: row["preselected_model"] for row in completed} == chosen
    assert [row["completed"] for row in events if row["event"] == "replay.batch.completed"] == [1, 2, 3]
    assert any(row["event"] == "replay.scoring.completed" for row in events)
    replay_done = next(row for row in events if row["event"] == "replay.completed")
    root_score = replay_done["calendar_scores"]["top1"]["y"]
    points = parallel.cells.query("kind == 'point' and cutoff == @months[37] and horizon <= 2")
    actual = points.actual.sum()
    error = abs(actual - points["mean"].sum())
    assert replay_done["calendar_window"] == window
    assert root_score == pytest.approx(dict(n_cuts=1, n_pct_cuts=1, mae_cumulative=error,
                                            absolute_cumulative_error=error,
                                            mape_cumulative_pct=100 * error / abs(actual)))


def test_calendar_log_sums_errors_before_scoring_and_counts_zero_denominators(caplog):
    months = pd.date_range("2022-01-31", periods=10, freq="ME", tz="UTC")
    realized = pd.DataFrame({"x": [10.] * 5 + [0., 20., 30., -30., 20.]}, index=months)
    data = MonthlyData(realized, initial_cutoff=months[8])
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "linear", "1"),))
    policy = ReplayPolicy(
        backtest=BacktestConfig(4, horizon=24),
        composition_policy=CompositionPolicy(1, 1, n_backtest_paths=100, coverage_range=None),
        input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(),))},
    )
    options = dict(formulas={("linear", "1"): lambda v: v["x"]}, policies={"top1": policy}, n_paths=100)
    caplog.set_level(logging.INFO, logger="time_series_lab.execution")
    run_monthly_backtest(data, tree, **options, calendar_window=("2022-06", "2022-07"))
    selection = next(record.lab for record in caplog.records if record.lab["event"] == "marginal.input.completed")
    assert selection["n_cuts"] == selection["n_pct_cuts"] == 2
    assert selection["mae_cumulative"] == selection["mape_cumulative_pct"] == 0
    caplog.clear()
    run_monthly_backtest(data, tree, **options, calendar_window=("2022-08", "2022-09"))
    selection = next(record.lab for record in caplog.records if record.lab["event"] == "marginal.input.completed")
    assert selection["n_cuts"] == 4
    assert selection["mae_cumulative"] > 0
    assert selection["n_pct_cuts"] == 0
    assert selection["mape_cumulative_pct"] is None

    with pytest.raises(ValidationError, match="calendar_window"):
        run_monthly_backtest(data, tree, **options, calendar_window=("2022-09", "2022-08"))


def test_initial_sync_logs_calendar_metrics_in_plain_message(caplog):
    months = pd.date_range("2022-01-31", periods=10, freq="ME", tz="UTC")
    history = pd.DataFrame({"x": [10.] * 5 + [8., 17., 30., -30., 20.]}, index=months)
    data = MonthlyData(history, initial_cutoff=months[-1])
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "y", "linear", "1"),))
    window = ("2022-06", "2022-07")
    caplog.set_level(logging.INFO, logger="time_series_lab.execution")
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas={("linear", "1"): lambda v: v["x"]})
        assert app.sync_workflow(
            "current", tree, data, calendar_window=window,
            backtest=BacktestConfig(4, horizon=24), n_paths=100,
            input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(),))},
        ) == []
        record = next(r for r in caplog.records if r.lab["event"] == "marginal.input.completed")
        assert record.lab["calendar_window"] == window
        assert record.lab["n_cuts"] == 2
        assert record.lab["mae_cumulative"] == pytest.approx(5.)
        assert record.lab["mape_cumulative_pct"] == pytest.approx(20.)
        assert "preselected_model=" in record.getMessage()
        assert "calendar_window=2022-06..2022-07 mae_cumulative=5 mape_cumulative_pct=20" in record.getMessage()
        assert app.get_latest_forecast("current").targets[0] == months[-1] + pd.offsets.MonthEnd()
        assert not any(r.lab["event"] == "sync.month.started" for r in caplog.records)

        caplog.clear()
        assert app.sync_workflow("current", tree, data, calendar_window=window) == []
        assert "model_selection=unchanged" in caplog.text
        assert not any(r.lab["event"] == "marginal.input.completed" for r in caplog.records)

        caplog.clear()
        app.review_models("current", calendar_window=window, composition_policy=CompositionPolicy(
            2, 2, n_backtest_paths=100, coverage_range=None,
        ))
        record = next(r for r in caplog.records if r.lab["event"] == "marginal.input.completed")
        assert record.lab["calendar_window"] == window
        assert record.lab["mae_cumulative"] == pytest.approx(5.)
        assert record.lab["mape_cumulative_pct"] == pytest.approx(20.)


@pytest.mark.parametrize("n_cpus", [0, -1, 2.5, True])
def test_n_cpus_requires_a_positive_integer(n_cpus):
    with pytest.raises(ValidationError, match="n_cpus"):
        with open_engine(":memory:", n_cpus=n_cpus):
            pytest.fail("invalid n_cpus accepted")
