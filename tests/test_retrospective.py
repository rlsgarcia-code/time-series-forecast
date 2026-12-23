import json
import re

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, MedianSpec, MonthlyData, MonthlyWorkflow, open_engine,
)


def test_selected_models_reuse_archive_and_refit_only_prefixes(monkeypatch, tmp_path):
    months = pd.date_range("2023-01-31", periods=48, freq="ME", tz="UTC")
    data = MonthlyData(pd.DataFrame({"x": np.arange(12.) + 1, "known": 2.}, index=months[:12]),
                       initial_cutoff=months[11], known=("known",), vintages=pd.DataFrame({
                           "input_name": ["known"] * 48 + ["known"],
                           "target": list(months) + [months[9]],
                           "as_of": [months[0]] * 48 + [months[9]],
                           "value": [2.] * 48 + [99.],
                       }))
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("a", "root", "leaf", "leaf_a", "scale", "1"),
        HierarchyNode("b", "root", "leaf", "leaf_b", "double", "1"),
    ))
    formulas = {("scale", "1"): lambda v: v["x"] * v["known"],
                ("double", "1"): lambda v: v["x"] * 2}
    spec = EmpiricalLevelSpec()
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.sync_workflow(
            "workflow", tree, data, backtest=BacktestConfig(4, horizon=24), n_paths=100,
            composition_policy=CompositionPolicy(1, 1, dependency="independent", coverage_range=None,
                                                 n_backtest_paths=100),
            input_policies={"x": InputCandidatePolicy((spec,))},
        )
        archive = app.get_latest_forecast("workflow")
        writes = app.repository._connection.total_changes
        fit = type(engine)._make_run
        fits = []

        def tracked(self, series, spec):
            fits.append((series.cutoff, spec))
            return fit(self, series, spec)

        def unexpected_selection(*args, **kwargs):
            pytest.fail("a avaliação retrospectiva reexecutou a seleção")

        monkeypatch.setattr(type(engine), "backtest_expression", unexpected_selection)
        monkeypatch.setattr(type(engine), "_make_run", tracked)
        single = app.evaluate_selected_models("workflow")
        assert len(single.graphs) == 1
        assert fits == []
        assert single.events.forecast_id.tolist() == [archive.forecast_id]
        retrospective = app.evaluate_selected_models(
            "workflow", start=months[7], calendar_window=("2023-10", "2023-11"), n_paths=100,
        )
        assert app.repository._connection.total_changes == writes

    assert [cutoff for cutoff, _ in fits] == list(months[7:11])
    assert all(candidate.model == spec for _, candidate in fits)
    assert [graph["cutoff"] for graph in retrospective.graphs] == list(months[7:12])
    source = retrospective.cells.query("output == 'total' and kind == 'point' and cutoff == @months[11]")
    np.testing.assert_allclose(source["mean"], archive.distributions["total"].mean)
    august = retrospective.input_levels.query("input == 'known' and cutoff == @months[7] and target == @months[9]")
    assert august["mean"].item() == 2.
    columns = retrospective.cells.query("kind == 'point' and cutoff == @months[7]").pivot(
        index="target", columns="output", values="mean",
    )
    np.testing.assert_allclose(columns["total"], columns["leaf_a"] + columns["leaf_b"])
    score = retrospective.summary.query("output == 'total'").iloc[0]
    assert score.n_cuts == score.n_pct_cuts == 2
    assert score.mae_cumulative > 0 and score.mape_cumulative_pct > 0

    html = retrospective.to_html(tmp_path / "grafo.html")
    assert 'id="cutoff-slider"' in html and "Retrospectiva do modelo atual" in html
    payload = json.loads(re.search(r'id="replay-data">(.*?)</script>', html, re.S)[1])
    assert payload["reference_cutoff"].startswith("2023-12")
    assert payload["calendar_window"] == ["2023-10", "2023-11"]


def test_retrospective_loads_original_paths_and_scores_without_fitting(tmp_path, monkeypatch):
    months = pd.date_range("2024-01-31", periods=20, freq="ME", tz="UTC")
    data = MonthlyData(pd.DataFrame({"x": 1 + np.arange(20.)}, index=months), initial_cutoff=months[-1])
    formulas = {("a", "1"): lambda v: v["x"] ** 2, ("b", "1"): lambda v: v["x"] * 2}
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("a", "root", "leaf", "a", "a", "1"),
        HierarchyNode("b", "root", "leaf", "b", "b", "1"),
    ))
    db = tmp_path / "selection.sqlite3"
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.sync_workflow(
            "workflow", tree, data, backtest=BacktestConfig(8, horizon=24, step=2), n_paths=100,
            composition_policy=CompositionPolicy(2, 2, n_backtest_paths=100, coverage_range=None,
                                                 store_backtest_rows=True, store_backtest_paths=True),
            input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(5)))},
        )
        anchor = app.get_latest_forecast("workflow")
        run_id = anchor.metadata["selection_run_id"]
        expected = app.repository.get_selection_backtest_paths(run_id)["origins"]
        assert tuple(expected) == tuple(months[7:19:2])
        assert expected[months[17]]["output_paths"]["total"].shape == (100, 2)
        scores = app.get_backtest_rows("workflow", output="total")

        def no_fit(*args, **kwargs):
            pytest.fail("a exportação deve usar só as trajetórias salvas")

        monkeypatch.setattr(type(engine), "_make_run", no_fit)
        monkeypatch.setattr(type(engine), "backtest_expression", no_fit)
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        writes = engine.repository._connection.total_changes
        report = app.evaluate_selected_models("workflow", historical="archived",
                                               calendar_window=("2025-02", "2025-04"))
        assert engine.repository._connection.total_changes == writes
        assert report.historical_source == "archived"
        assert [g["cutoff"] for g in report.graphs] == [*expected, months[-1]]
        for cutoff, paths in expected.items():
            draws = paths["output_paths"]["total"]
            np.testing.assert_array_equal(draws, paths["output_paths"]["a"] + paths["output_paths"]["b"])
            cells = report.cells.query("cutoff == @cutoff and output == 'total' and kind == 'point'")
            original = scores.query("cutoff == @cutoff")
            np.testing.assert_allclose(cells["mean"].dropna(), original["mean"])
            assert cells["mean"].notna().sum() == draws.shape[1]
        auto = app.evaluate_selected_models("workflow", start=months[11])
        assert auto.historical_source == "archived"
        html = report.to_html()
        assert 'Trajetórias do backtest arquivado' in html
        assert 'Seleção mês a mês indisponível' in html
