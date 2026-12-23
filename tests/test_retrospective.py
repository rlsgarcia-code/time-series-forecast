import json
import re

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, MonthlyData, MonthlyWorkflow, open_engine,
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
