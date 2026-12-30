import json
import re

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, KnownVintage, MedianSpec, MonthlyData, MonthlyWorkflow, ValidationError, open_engine,
)


FORMULAS = {("a", "1"): lambda v: v["x"] * 2, ("b", "1"): lambda v: v["x"] + 10}
TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("a", "root", "leaf", "a", "a", "1"),
    HierarchyNode("b", "root", "leaf", "b", "b", "1"),
))
OPTIONS = dict(start="2025-01-31", end="2025-12-31", evaluation_end="2026-12-31",
               calendar_window=("2026-01", "2026-12"))


def _initialize(engine, *, issue_horizon=24):
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    months = pd.date_range("2022-01-31", "2026-12-31", freq="ME", tz="UTC")
    x = pd.Series(20 + np.arange(len(months)) / 2 + 3 * np.sin(np.arange(len(months))),
                  index=months, name="x")
    app.sync_workflow(
        "budget", TREE, MonthlyData(x.to_frame(), initial_cutoff=months[-1]),
        n_paths=100, backtest=BacktestConfig(24, horizon=24, step=3), issue_horizon=issue_horizon,
        composition_policy=CompositionPolicy(1, 1, n_backtest_paths=100, coverage_range=None),
        input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(6)))},
    )
    return app, x


def test_sync_and_report_closes_december_and_only_selects_missing_monthly_cuts(tmp_path, monkeypatch):
    months = pd.date_range("2025-03-31", "2025-12-31", freq="ME", tz="UTC")
    x = pd.Series([10., 12., 11., 13., 14., 12., 13., 14., 15., 40.], index=months, name="x")
    november, december = months[-2:]
    options = dict(monthly_start=months[4], calendar_window=("2025-11", "2025-12"))
    with open_engine(tmp_path / "budget.sqlite3") as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        _, before = app.sync_and_report(
            "budget", TREE, MonthlyData(x.iloc[:-1].to_frame(), initial_cutoff=november),
            n_paths=100, backtest=BacktestConfig(4, horizon=24), **options,
            input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(4)))},
        )
        assert before.reference_cutoff == november
        assert before.monthly_view.computed_cuts == 5
        previous = app.get_latest_forecast("budget")
        selections = []
        select = type(engine).backtest_expression

        def track(self, outputs, **kwargs):
            selections.append(self.get_series("budget/x").cutoff)
            return select(self, outputs, **kwargs)

        monkeypatch.setattr(type(engine), "backtest_expression", track)
        updated = MonthlyData(x.to_frame(), initial_cutoff=november)
        receipts, report = app.sync_and_report("budget", TREE, updated, **options)
        receipt, = receipts
        assert receipt["previous_forecast_id"] == previous.forecast_id and receipt["month"] == december
        assert receipt["review_recommended"]
        assert all(score["z"] is not None for score in receipt["scores"])
        assert receipt["publication"]["refit"]["x"]["reason"] == "monthly"
        assert report.reference_cutoff == report.closing_cutoff == december
        assert selections == [december]
        assert (report.monthly_view.computed_cuts, report.monthly_view.reused_cuts) == (1, 5)
        saved_cut = report.graphs[-1]
        assert saved_cut["update"]["review_recommended"]
        assert saved_cut["update"]["monitoring"][0]["z"] == receipt["scores"][0]["z"]
        assert saved_cut["selection_cutoff"] == november
        assert {event.kind for event in report.events.itertuples()} == {
            "reference", "publication", "archived_backtest",
        }
        past = report.cells.query("cutoff == @november and horizon == 1 and output == 'total' and kind == 'point'")
        assert past.actual.item() == 130.
        assert receipt["scores"][0]["innovation"] == pytest.approx(130. - previous.distributions["total"].mean[0])
        # The archived backtest ended in November. December closed later.
        origin = next(g for g in reversed(report.graphs) if g["update"]["kind"] == "archived_backtest")
        cut = origin["cutoff"]
        assert len(origin["aggregate"]["windows"]) == months.get_loc(november) - months.get_loc(cut)
        closed = report.cells.query("cutoff == @cut and target == @december and output == 'total' and kind == 'point'")
        assert closed.actual.item() == 130. and closed["mean"].isna().all()
        marginal = report.input_levels.query("cutoff == @cut and target == @december and input == 'x'")
        assert marginal.actual.item() == 40. and marginal["mean"].isna().all()
        monthly = report.monthly_view.cells.query(
            "cutoff == @cut and target == @december and output == 'total' and kind == 'point'"
        )
        assert monthly.actual.item() == 130. and monthly["mean"].notna().all()
        html = report.to_html(tmp_path / "backtest.html")
        payload = json.loads(re.search(r'id="replay-data">(.*?)</script>', html, re.S)[1])
        assert payload["historical_source"] == "published"
        assert payload["monthly_view"]["horizon"] == 48
        assert payload["monthly_view"]["graphs"][-1]["cutoff"].startswith("2025-12")

        receipts, repeated = app.sync_and_report("budget", TREE, updated, **options)
        assert receipts == [] and selections == [december]
        assert (repeated.monthly_view.computed_cuts, repeated.monthly_view.reused_cuts) == (0, 6)

        _, fixed = app.sync_and_report("budget", TREE, updated, monthly_end=november, **options)
        assert (fixed.monthly_view.computed_cuts, fixed.monthly_view.reused_cuts) == (0, 5)
        november_h1 = fixed.monthly_view.cells.query(
            "cutoff == @november and horizon == 1 and output == 'total' and kind == 'point'"
        )
        assert november_h1.actual.item() == 130.


def test_monthly_reselection_projects_fixed_2026_window_and_reopens(tmp_path, monkeypatch):
    database = tmp_path / "monthly.sqlite3"
    with open_engine(database) as engine:
        app, x = _initialize(engine)
        live = app.get_latest_forecast("budget").forecast_id
        selected_at = []
        select = type(engine).backtest_expression

        def track(self, outputs, **kwargs):
            selected_at.append(self.get_series("budget/x").cutoff)
            return select(self, outputs, **kwargs)

        monkeypatch.setattr(type(engine), "backtest_expression", track)
        report = app.run_monthly_reselection("budget", **OPTIONS)
        expected = pd.date_range("2025-01-31", "2025-12-31", freq="ME", tz="UTC")
        assert selected_at == list(expected)
        assert (report.computed_cuts, report.reused_cuts) == (12, 0)
        assert report.publications.selected_models.map(bool).all()
        assert app.get_latest_forecast("budget").forecast_id == live
        assert app.repository._sql("SELECT count(*) FROM workflow_publications").fetchone()[0] == 1
        total = report.cells.query("output == 'total' and kind == 'cumulative'")
        assert total.horizon.tolist() == list(range(23, 11, -1))
        assert total.first_horizon.tolist() == list(range(12, 0, -1))
        np.testing.assert_allclose(total.actual, (3 * x.loc["2026"] + 10).sum())
        row = total.iloc[0]
        forecast = app.repository.get_monthly_analysis_cut(report.events.analysis_cut_id.iloc[0])["forecast"]
        paths = forecast.paths["total"][:, row.first_horizon - 1:row.horizon].sum(axis=1)
        assert row["mean"] == pytest.approx(paths.mean())
        assert [row.lower, row.upper] == pytest.approx(np.quantile(paths, [.025, .975]))
        score = report.summary.query("output == 'total'").iloc[0]
        assert score.n_cumulative == score.n_pct_cuts == 12
        assert score.mae_cumulative == pytest.approx(total.error.abs().mean())
        assert score.mape_cumulative_pct == pytest.approx(100 * (total.error / total.actual).abs().mean())
        html = report.to_html(tmp_path / "selecao-2025.html")
        body = json.loads(re.search(r'id="replay-data">(.*?)</script>', html, re.S)[1])
        assert body["calendar_window"] == ["2026-01", "2026-12"]
        assert body["horizon"] == 48
        assert len(body["graphs"][0]["aggregate"]["windows"]) == 48
        assert body["forecast_only_window"] and len(body["graphs"]) == 12
        assert "selecionados antes de cada emissão" in html
        combined = app.evaluate_selected_models(
            "budget", calendar_window=("2026-01", "2026-12"),
        )
        assert combined.monthly_view.analysis_id == report.analysis_id
        combined_html = combined.to_html()
        combined_data = json.loads(re.search(r'id="replay-data">(.*?)</script>', combined_html, re.S)[1])
        assert combined_data["mode"] == "fixed"
        assert combined_data["horizon"] == 24 and combined_data["monthly_view"]["horizon"] == 48
        assert combined_html.index("value='monthly'") < combined_html.index('value="primary"')
        assert 'id="aggregate-year"' in combined_html and 'id="compare-year"' in combined_html
        assert combined_data["monthly_view"]["mode"] == "reselection"
        assert len(combined_data["monthly_view"]["graphs"]) == 12
        assert 'id="graph-view-note"' in combined_html
        assert selected_at == list(expected)

    selected_at.clear()
    with open_engine(database, n_cpus=2) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        writes = app.repository._connection.total_changes
        cached = app.run_monthly_reselection("budget", **OPTIONS)
        assert cached.analysis_id == report.analysis_id and cached.reused_cuts == 12
        pd.testing.assert_frame_equal(cached.cells, report.cells)
        reader = MonthlyWorkflow(engine, formulas={})
        reopened = reader.get_monthly_reselection("budget", report.analysis_id,
                                                   calendar_window=("2026-02", "2026-10"))
        assert reopened.reused_cuts == 12 and not selected_at
        assert reopened.cells.query("kind == 'cumulative'").target.dt.month.eq(10).all()
        assert app.repository._connection.total_changes == writes


def test_revisions_only_recompute_affected_prefixes_and_preserve_causal_editions(tmp_path, monkeypatch):
    with open_engine(tmp_path / "budget.sqlite3") as engine:
        app, x = _initialize(engine)
        options = OPTIONS | {"start": "2025-09-30"}
        baseline = app.run_monthly_reselection("budget", **options, history_mode="revised")
        causal = app.run_monthly_reselection("budget", **options)
        assert causal.reused_cuts == 4
        tracked = []
        select = type(engine).backtest_expression

        def track(self, outputs, **kwargs):
            tracked.append(self.get_series("budget/x").cutoff)
            return select(self, outputs, **kwargs)

        monkeypatch.setattr(type(engine), "backtest_expression", track)
        corrected = x.copy()
        corrected.loc["2026-02-28"] += 50
        app.reload_history("budget", batch_id="score-only", available_at=x.index[-1] + pd.Timedelta(days=1),
                           histories={"x": corrected}, known_actuals={})
        rescored = app.run_monthly_reselection("budget", **options, history_mode="revised")
        assert rescored.reused_cuts == 4 and not tracked
        assert rescored.parent_analysis_id == baseline.analysis_id
        assert rescored.events.forecast_id.tolist() == baseline.events.forecast_id.tolist()
        assert rescored.summary.query("output == 'total'").mae_cumulative.item() != (
            baseline.summary.query("output == 'total'").mae_cumulative.item()
        )
        corrected.loc["2025-11-30"] += 50
        app.reload_history("budget", batch_id="train-revision", available_at=x.index[-1] + pd.Timedelta(days=2),
                           histories={"x": corrected}, known_actuals={})
        revised = app.run_monthly_reselection("budget", **options, history_mode="revised")
        assert revised.parent_analysis_id == rescored.analysis_id
        assert revised.computed_cuts == 2 and revised.reused_cuts == 2
        assert tracked == list(pd.date_range("2025-11-30", "2025-12-31", freq="ME", tz="UTC"))
        assert revised.events.analysis_cut_id.iloc[:2].tolist() == baseline.events.analysis_cut_id.iloc[:2].tolist()
        assert revised.events.analysis_cut_id.iloc[2:].tolist() != baseline.events.analysis_cut_id.iloc[2:].tolist()
        tracked.clear()
        causal_again = app.run_monthly_reselection("budget", **options)
        assert causal_again.reused_cuts == 4 and not tracked
        assert causal_again.events.forecast_id.tolist() == causal.events.forecast_id.tolist()
        preserved = app.get_monthly_reselection("budget", baseline.analysis_id)
        pd.testing.assert_frame_equal(preserved.cells, baseline.cells)


def test_monthly_reselection_resumes_committed_cuts(tmp_path, monkeypatch):
    db = tmp_path / "resume.sqlite3"
    options = OPTIONS | {"end": "2025-03-31"}
    with open_engine(db) as engine:
        app, _ = _initialize(engine)
        compute = type(engine).backtest_expression

        def interrupt(self, outputs, **kwargs):
            if self.get_series("budget/x").cutoff.month == 2:
                raise RuntimeError("interrompido")
            return compute(self, outputs, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(engine), "backtest_expression", interrupt)
            with pytest.raises(RuntimeError, match="interrompido"):
                app.run_monthly_reselection("budget", **options)
        assert engine.repository._sql("SELECT count(*) FROM monthly_analysis_cuts").fetchone()[0] == 1
        assert engine.repository._sql("SELECT count(*) FROM monthly_analyses").fetchone()[0] == 0

    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        report = app.run_monthly_reselection("budget", **options)
        assert (report.computed_cuts, report.reused_cuts) == (2, 1)
        assert report.events.forecast_id.notna().all()


def test_missing_historical_vintage_creates_a_gap_without_stopping(tmp_path):
    dates = pd.date_range("2022-01-31", "2029-03-31", freq="ME", tz="UTC")
    end = pd.Timestamp("2026-12-31", tz="UTC")
    observed = dates[dates <= end]
    values = pd.DataFrame({"x": np.arange(len(observed), dtype=float) + 5., "known": 2.}, index=observed)
    issue_date = pd.Timestamp("2025-02-28", tz="UTC")
    delayed_target = pd.Timestamp("2027-01-31", tz="UTC")
    vintages = tuple(KnownVintage("known", target, issue_date if target == delayed_target else dates[0], 2.)
                     for target in dates)
    tree = HierarchyVersion((HierarchyNode("root", None, "leaf", "total", "formula", "1"),))
    with open_engine(tmp_path / "vintages.sqlite3") as engine:
        app = MonthlyWorkflow(engine, formulas={("formula", "1"): lambda v: v["x"] * v["known"]})
        app.sync_workflow(
            "budget", tree, MonthlyData(values, initial_cutoff=end, known=("known",), vintages=vintages),
            n_paths=100, backtest=BacktestConfig(24, horizon=24, step=3),
            composition_policy=CompositionPolicy(1, 1, n_backtest_paths=100, coverage_range=None),
            input_policies={"x": InputCandidatePolicy((EmpiricalLevelSpec(),))},
        )
        options = OPTIONS | {"end": "2025-03-31"}
        limited = app.run_monthly_reselection("budget", **options, horizon=24)
        assert limited.events.status.tolist() == ["not_published", "published", "published"]
        report = app.run_monthly_reselection("budget", **options)
        assert report.events.status.tolist() == ["not_published", "published", "published"]
        assert "calendário" in report.events.failure.iloc[0] and "48 meses" in report.events.failure.iloc[0]
        assert report.cells.loc[report.cells.cutoff.dt.month == 1, "mean"].isna().all()
        assert report.graphs[0]["calendar_gaps"] == {"known": [delayed_target]}
        assert "calendar_gaps" not in report.graphs[1]
        assert len(report.graphs) == 3


def test_late_vintage_availability_is_preserved_in_selection_folds():
    from time_series_lab.monthly_reselection import _information_sets

    dates = pd.date_range("2025-01-31", periods=5, freq="ME", tz="UTC")
    state = {"series": {"x": "id/x"}, "known": ("b",)}
    original = dict(input_name="b", target=dates[4], as_of=dates[0], value=2.)
    revised = original | {"as_of": dates[1], "value": 3.}
    batches = [
        dict(rows=[], hierarchy_id="tree", available_at=dates[0], initial_vintages=(original,)),
        dict(rows=[], hierarchy_id="tree", available_at=dates[3], new_vintages=(revised,)),
    ]
    before, after = _information_sets(state, batches, dates[2:4], "as_of")
    assert [(row.as_of, row.value) for row in before[2]] == [(dates[0], 2.)]
    assert [(row.as_of, row.value) for row in after[2]] == [(dates[0], 2.), (dates[3], 3.)]


def test_monthly_reselection_projects_2027_from_2025_and_reuses_saved_paths(tmp_path):
    database = tmp_path / "four_years.sqlite3"
    window = ("2027-01", "2027-12")
    with open_engine(database) as engine:
        app, _ = _initialize(engine)
        latest = app.get_latest_forecast("budget")
        report = app.run_monthly_reselection("budget", **(OPTIONS | {"calendar_window": window}))
        annual = report.cells.query("output == 'total' and kind == 'cumulative'")
        assert annual.horizon.tolist() == list(range(35, 23, -1))
        assert annual.first_horizon.tolist() == list(range(24, 12, -1))
        assert annual.actual.isna().all() and annual["mean"].notna().all()
        assert report.cells.query("kind == 'point'").horizon.max() == 48
        assert report.input_levels.horizon.max() == 48
        assert len(latest.targets) == 24 and app.get_latest_forecast("budget").forecast_id == latest.forecast_id
        for row in annual.itertuples():
            cut_id = report.events.loc[report.events.cutoff == row.cutoff, "analysis_cut_id"].item()
            stored = app.repository.get_monthly_analysis_cut(cut_id)["forecast"]
            sums = stored.paths["total"][:, row.first_horizon - 1:row.horizon].sum(axis=1)
            assert row.mean == pytest.approx(sums.mean())
            assert [row.lower, row.upper] == pytest.approx(np.quantile(sums, [.025, .975]))
        analysis_id = report.analysis_id
        short = app.run_monthly_reselection("budget", **(OPTIONS | {"end": "2025-01-31"}), horizon=24)
        assert short.computed_cuts == 1 and short.cells.horizon.max() == 24
        assert short.events.analysis_cut_id.iloc[0] != report.events.analysis_cut_id.iloc[0]
    with open_engine(database) as engine:
        reader = MonthlyWorkflow(engine, formulas={})
        reopened = reader.get_monthly_reselection("budget", analysis_id, calendar_window=("2027-01", "2028-12"))
        assert reopened.reused_cuts == 12
        assert reopened.cells.query("kind == 'cumulative'").horizon.max() == 47
        assert reopened.events.forecast_id.tolist() == report.events.forecast_id.tolist()
        with pytest.raises(ValidationError, match="horizon"):
            reader.run_monthly_reselection("budget", **OPTIONS, horizon=49)


def test_operational_horizon_persists_independently_of_candidate_scoring(tmp_path):
    db = tmp_path / "long.sqlite3"
    with open_engine(db) as engine:
        app, x = _initialize(engine, issue_horizon=48)
        assert len(app.get_latest_forecast("budget").targets) == 48
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        report = app.evaluate_selected_models("budget", historical="published")
        assert report.graphs[-1]["cutoff"] == x.index[-1]
        assert len(report.graphs[-1]["aggregate"]["windows"]) == 48
