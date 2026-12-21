from concurrent.futures import ThreadPoolExecutor
from datetime import timezone, timedelta
import sqlite3

import numpy as np
import pandas as pd
import pytest

from time_series_lab import (
    AR1Spec, ARIMASpec, BacktestConfig, CandidatePolicy, CompositionPolicy,
    EmpiricalDistribution, GARCH11Spec, GaussianDistribution, GaussianMixtureDistribution,
    HierarchyNode, HierarchyVersion, KnownVintage, LocalLevelSpec, MonthlyWorkflow,
    Observation, RepositoryConflictError, SQLiteRepository, TimeSeries, TwoRegimeGaussianSpec,
    ValidationError, open_engine,
)
from time_series_lab.contracts import Forecast, ModelRun
from time_series_lab._sqlite_codec import pack


def test_native_records_roundtrip_and_backup(tmp_path):
    path, backup = tmp_path / "engine.sqlite3", tmp_path / "backup.sqlite3"
    zone = "America/New_York"
    dates = pd.date_range("2024-01-31", periods=6, freq="ME", tz=zone)
    series = TimeSeries("x", dates, np.arange(6.0), "ME")
    specs = [
        AR1Spec(), ARIMASpec(order=(1, 1, 1)), LocalLevelSpec(),
        GARCH11Spec(), TwoRegimeGaussianSpec(),
    ]
    distributions = [
        GaussianDistribution(np.zeros(3), np.eye(3)),
        GaussianMixtureDistribution(np.full((3, 2), .5), np.array([0, 1]),
                                    np.array([.4, .9]), np.full((2, 2), .5)),
        EmpiricalDistribution(np.arange(12.0).reshape(4, 3)),
    ]
    targets = pd.date_range(dates[-1] + pd.offsets.MonthEnd(), periods=3, freq="ME")
    with SQLiteRepository(path) as repo:
        repo.add_series(series)
        for i, spec in enumerate(specs):
            run = ModelRun(str(i), "x", 0, series.cutoff, spec, "1",
                           {"vector": np.array([1.0]), "order": (1, 0, 1)}, {})
            repo.save_model_run(run)
        repo.set_alias("x", "champion", "0")
        for i, distribution in enumerate(distributions):
            repo.save_forecast(Forecast(f"f{i}", "x", "0", dates[-1], targets, distribution))
        assert repo.find_pending_forecast("x", "0", targets[0]).forecast_id == "f2"
        repo.mark_forecast_evaluated("f2", targets[0])
        repo.backup(backup)
    with SQLiteRepository(backup) as repo:
        assert repo.get_series("x").timestamps.equals(dates)
        assert repo.get_alias("x", "champion") == "0"
        for i, spec in enumerate(specs):
            assert repo.get_model_run(str(i)).spec == spec
        for i, distribution in enumerate(distributions):
            persisted = repo.get_forecast(f"f{i}").distribution
            assert type(persisted) is type(distribution)
            np.testing.assert_array_equal(persisted.sample(35, seed=7), distribution.sample(35, seed=7))
        assert repo.find_pending_forecast("x", "0", targets[0]).forecast_id == "f1"
        assert repo.get_forecast("f2").evaluated_targets == (targets[0].isoformat(),)


def test_univariate_replay_and_optimistic_revision(tmp_path):
    path = tmp_path / "engine.sqlite3"
    date = pd.date_range("2020-01-31", periods=27, freq="ME", tz=timezone(timedelta(hours=-3)))
    with open_engine(path) as engine:
        engine.variable("x", pd.Series(np.random.default_rng(8).normal(size=25), index=date[:25]))
        engine.promote("x", engine.fit("x", AR1Spec()).model_run_id)
        session = engine.start_monitoring("x")
        observation = Observation(date[25], 1.0, "obs")
        with engine.repository.transaction():
            cycle = engine.process_observation(session.session_id, observation)
    with open_engine(path) as engine:
        assert engine.process_observation(session.session_id, observation).idempotent_replay
        assert engine.get_forecast(cycle.next_forecast.forecast_id).targets[0] == date[26]
        assert engine.repository.get_monitoring_session(session.session_id).revision == 1
        assert engine.repository.get_series_revision("x", 0).cutoff == date[24]
        assert len(engine.list_events("x")) > 2
        old = engine.get_series("x")
        with SQLiteRepository(path) as writer:
            writer.update_series(old.append(Observation(date[26], 2.0, "second")),
                                 expected_revision=old.revision)
        with pytest.raises(RepositoryConflictError):
            engine.repository.update_series(old.append(Observation(date[26], 99.0, "other")),
                                            expected_revision=old.revision)


def test_future_database_version(tmp_path):
    path = tmp_path / "future.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version=999")
    with pytest.raises(ValidationError, match="incompatível"):
        SQLiteRepository(path)


FORMULAS = {
    ("main", "1"): lambda x: x["a"] * x["b"] * x["c"] + x["d"],
    ("main", "2"): lambda x: x["a"] * x["b"] * x["c"] + 2 * x["d"],
    ("other", "1"): lambda x: x["a"] + x["d"],
}


def tree(version="1"):
    return HierarchyVersion((
        HierarchyNode("total", None, "total", "total"),
        HierarchyNode("group", "total", "group", "group"),
        HierarchyNode("y", "group", "leaf", "y", "main", version),
        HierarchyNode("w", "group", "leaf", "w", "other", "1"),
    ))


def test_hierarchy_rejects_cycle_and_duplicate_outputs():
    n = HierarchyNode
    with pytest.raises(ValidationError, match="ciclo"):
        HierarchyVersion((n("root", None, "leaf", "r", "main", "1"),
                          n("x", "y", "group", "x"), n("y", "x", "group", "y")))
    with pytest.raises(ValidationError, match="únicos"):
        HierarchyVersion((n("r", None, "total", "y"),
                          n("y", "r", "leaf", "y", "main", "1")))


@pytest.fixture
def workflow_setup(tmp_path):
    dates = pd.date_range("2020-01-31", periods=83, freq="ME", tz="UTC")
    rng = np.random.default_rng(173)
    noise = rng.normal(size=(59, 3))
    for i in range(1, len(noise)):
        noise[i] += .55 * noise[i-1]
    histories = {name: pd.Series(10 + noise[:57, i], index=dates[:57])
                 for i, name in enumerate(("a", "c", "d"))}
    actuals = [{name: 10 + noise[j, i] for i, name in enumerate(histories)}
               for j in range(57, 59)]
    b = pd.Series(1 + np.arange(83) * .005, index=dates)
    vintages = tuple(KnownVintage("b", t, dates[0], b.loc[t]) for t in dates[:81])
    path = tmp_path / "monthly.sqlite3"
    backtest = BacktestConfig(30, horizon=24, seed=17)
    candidate_policy = CandidatePolicy(
        max_candidates=4, differencing="never", markov_switching="never",
        garch="never", simulation_paths=100,
    )
    policy = CompositionPolicy(preselect_top_k=2, max_combinations=2,
                               n_backtest_paths=100, coverage_range=None)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        initial = app.start_workflow(
            "budget", tree(), histories, known_actuals={"b": b.iloc[:57]}, vintages=vintages,
            backtest=backtest, candidate_policy=candidate_policy, composition_policy=policy,
            n_paths=120,
        )
    return path, dates, b, actuals, initial, backtest, candidate_policy, policy


def test_monthly_restart_rollback_and_tree_versions(workflow_setup, monkeypatch):
    path, dates, b, actuals, initial, *_ = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        np.testing.assert_array_equal(app.get_latest_forecast("budget").paths["y"], initial.paths["y"])
        old_attribution = app.explain_projection("budget", output="total", period=1)
        assert set(old_attribution.contributions) == {"a", "b", "c", "d"}
        assert old_attribution.baseline_values["b"] == b.iloc[56]
        assert old_attribution.contributions["b"] != 0
        assert old_attribution.forecast_mean == initial.distributions["total"].mean[0]
        assert old_attribution.reconciliation_error == pytest.approx(0)
        awaiting = app.analyze_month("budget", output="total", base_date=dates[56], period=dates[57])
        assert awaiting["projection"] == old_attribution
        assert awaiting["error"] is None and awaiting["error_status"] == "actual_unavailable"
        with pytest.raises(ValidationError, match="próximo mês"):
            app.close_month("budget", dates[58], actuals[1], {"b": b.iloc[58]})
        with pytest.raises(ValidationError, match="incompleto"):
            app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]})
        vintage = (KnownVintage("b", dates[81], dates[57], b.iloc[81]),)
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("falha simulada após ingestão")
            patch.setattr(app, "_emit", fail)
            with pytest.raises(RuntimeError, match="ingestão"):
                app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]}, vintages=vintage)
        assert app.get_closing("budget", dates[57]) is None
        assert app.get_latest_forecast("budget").forecast_id == initial.forecast_id
        assert engine.get_series("budget/a").revision == 0
        assert engine.repository._sql("SELECT count(*) FROM detector_checkpoints").fetchone()[0] == 0
        first = app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]}, vintages=vintage)
        score = next(s for s in first["scores"] if s["node_id"] == "y")
        value = actuals[0]["a"] * b.iloc[57] * actuals[0]["c"] + actuals[0]["d"]
        assert score["actual"] == value
        assert score["pit"] == np.mean(initial.paths["y"][:, 0] <= value)
        assert score["ewma"]["sequence"] == 1
        report = score["attribution"]
        assert report["status"] == "ok"
        assert report["error"]["actual"] == score["actual"]
        assert report["error"]["forecast_id"] == initial.forecast_id
        assert report["error"]["context_gap"] == pytest.approx(0)
        assert sum(report["error"]["contributions"].values()) == pytest.approx(report["error"]["error"])
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        repeat = app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]}, vintages=vintage)
        assert repeat == {**first, "idempotent_replay": True}
        with pytest.raises(RepositoryConflictError, match="diferentes"):
            app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57] + 1}, vintages=vintage)
        second = app.close_month(
            "budget", dates[58], actuals[1], {"b": b.iloc[58]},
            vintages=(KnownVintage("b", dates[82], dates[58], b.iloc[82]),),
        )
        next_forecast = app.get_latest_forecast("budget")
        assert next_forecast.targets.equals(dates[59:83])
        assert next_forecast.forecast_id == second["forecast_id"]
        assert all(s["ewma"]["sequence"] == 2 for s in second["scores"])
        np.testing.assert_array_equal(next_forecast.paths["total"],
                                      next_forecast.paths["y"] + next_forecast.paths["w"])
        assert engine.get_composition_run(next_forecast.composition_run_id).selected_specs == (
            engine.get_composition_run(initial.composition_run_id).selected_specs
        )
        old_version = next_forecast.metadata["hierarchy_id"]
        activated = app.activate_hierarchy("budget", tree("2"))
        assert activated.metadata["hierarchy_id"] != old_version
        assert app.get_hierarchy("budget", old_version) == tree()
        assert app.get_hierarchy("budget") == tree("2")
        assert app.get_closing("budget", dates[58])["hierarchy_id"] == old_version
        assert app.explain_projection("budget", output="total", period=dates[57],
                                      forecast_id=initial.forecast_id) == old_attribution
        replay_analysis = app.analyze_month("budget", output="total", base_date="2024-09-30", period=dates[58])
        error = replay_analysis["error"]
        assert replay_analysis["forecast_id"] == initial.forecast_id
        assert error.horizon == 2
        assert error.forecast_mean == initial.distributions["total"].mean[1]
        assert error.actual == next(s["actual"] for s in second["scores"] if s["output_name"] == "total")
        assert error.reconciliation_error == pytest.approx(0)
        most_recent_at_cutoff = app.analyze_month("budget", output="total", base_date=dates[58], period=1)
        assert most_recent_at_cutoff["forecast_id"] == activated.forecast_id
        unscored = app.get_backtest_metrics("budget", output="y")
        assert unscored["forecast_id"] == activated.forecast_id
        assert unscored["metrics"] is None and unscored["reason"] == "no_archived_scores"
        historical = app.get_backtest_metrics("budget", output="y", base_date=dates[56])
        assert historical["forecast_id"] == initial.forecast_id
        assert historical["metrics"]["by_horizon"][24]["n"] == 4


def test_model_review_scores_incumbent_and_horizons(workflow_setup):
    path, _, _, _, initial, backtest, candidates, policy = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        review = app.review_models("budget")
        assert review["champion_id"] == initial.composition_run_id
        assert len(review["scores"]) == 2
        assert review["backtest"]["seed"] == backtest.seed
        assert review["candidate_policy"]["max_candidates"] == candidates.max_candidates
        assert review["composition_policy"]["max_combinations"] == policy.max_combinations
        assert review["incumbent"]["by_output"]["y"]["by_horizon"][24]["n"] == 4
        assert app.get_latest_forecast("budget").forecast_id == initial.forecast_id
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        assert app.get_review("budget", review["review_id"]) == review
        with pytest.raises(ValidationError, match="critérios"):
            app.approve_selection("budget", review["review_id"], analyst="Ana", rationale="Teste",
                                  long_horizon_adequate=False)


def test_approved_selection_only_changes_the_next_issue(workflow_setup):
    path, dates, b, actuals, initial, *_ = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        review = app.review_models("budget")
        assert review["challenger"]["combination_id"] != review["incumbent"]["combination_id"]
        # Keep a real alternative and real horizon evidence. Control the gate metrics so the
        # approval test does not depend on stochastic model performance.
        candidate = review["challenger"]
        candidate["aggregate_normalized_crps"] = .90 * review["incumbent"]["aggregate_normalized_crps"]
        candidate["by_output"][review["root_output"]]["coverage"] = .90
        engine.repository._sql("UPDATE model_reviews SET payload=? WHERE id=?",
                               pack(review), review["review_id"])
        approval = app.approve_selection("budget", review["review_id"], analyst="Ana",
                                         rationale="Comparação validada", long_horizon_adequate=True)
        assert app.get_latest_forecast("budget").forecast_id == initial.forecast_id
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        assert app.approve_selection("budget", review["review_id"], analyst="Ana",
                                     rationale="Comparação validada", long_horizon_adequate=True) == approval
        result = app.close_month(
            "budget", dates[57], actuals[0], {"b": b.iloc[57]},
            vintages=(KnownVintage("b", dates[81], dates[57].tz_convert("America/Bahia"), b.iloc[81]),),
        )
        new = app.get_latest_forecast("budget")
        assert result["previous_forecast_id"] == initial.forecast_id
        assert new.metadata["selection_run_id"] == review["challenger_id"]
        assert engine.get_composition_run(new.composition_run_id).selected_specs == (
            engine.get_composition_run(review["challenger_id"]).selected_specs
        )
        metrics = app.get_backtest_metrics("budget", output="y", forecast_id=new.forecast_id)
        challenger = engine.get_composition_run(review["challenger_id"])
        expected = next(score for score in challenger.scores
                        if score["combination_id"] == review["challenger"]["combination_id"])
        assert metrics["selection_run_id"] == review["challenger_id"]
        assert metrics["composition_run_id"] == new.composition_run_id != metrics["selection_run_id"]
        assert metrics["metrics"] == expected["by_output"]["y"]


def test_simultaneous_duplicate_closings_commit_once(workflow_setup):
    path, dates, b, actuals, *_ = workflow_setup
    vintage = (KnownVintage("b", dates[81], dates[57], b.iloc[81]),)

    def close():
        with open_engine(path) as engine:
            app = MonthlyWorkflow(engine, formulas=FORMULAS)
            return app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]},
                                   vintages=vintage)

    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(lambda _: close(), range(2)))
    assert first["forecast_id"] == second["forecast_id"]
    assert first["idempotent_replay"] != second["idempotent_replay"]
    with open_engine(path) as engine:
        assert engine.get_series("budget/a").revision == 1


def reload_data(app, *, next_month=None, actuals=None, b=None):
    snapshot = app.get_actuals_as_of("budget")
    known = {"b": snapshot.pop("b")}
    if next_month is not None:
        for name, value in (actuals | {"b": b}).items():
            (known if name == "b" else snapshot)[name].loc[next_month] = value
    return {"histories": snapshot, "known_actuals": known}


def test_reload_with_new_month_and_later_revised_scores(workflow_setup):
    path, dates, b, actuals, initial, *_ = workflow_setup
    month = dates[57]
    release = month + pd.Timedelta(days=2)
    vintages = (KnownVintage("b", dates[81], month, b.iloc[81]),)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        payload = reload_data(app, next_month=month, actuals=actuals[0], b=b.iloc[57])
        payload["histories"]["d"].iloc[0] += 2
        batch = app.reload_history("budget", batch_id="first", available_at=release, vintages=vintages, **payload)
        assert batch["cutoff"] == batch["closed_month"] == month
        assert batch["retroactive"] and batch["republished"]
        assert not batch["calendar_changed"] and batch["vintages_added"] == 1
        assert batch["previous_forecast_id"] == initial.forecast_id
        assert len(batch["changes"]) == 5
        assert batch["series_revisions"]["d"]["new_revision"] == 1
        original = app.get_closing("budget", month)
        assert original["forecast_id"] == batch["forecast_id"]
        assert all(s["ewma"]["sequence"] == 1 for s in original["scores"])
        assert all(s["attribution"]["error"]["forecast_id"] == initial.forecast_id for s in original["scores"])
        assert app.close_month("budget", month, actuals[0], {"b": b.iloc[57]}, vintages=vintages)["idempotent_replay"]
        before = app.get_actuals_as_of("budget", release - pd.Timedelta(minutes=1))
        assert before["d"].iloc[0] == pytest.approx(payload["histories"]["d"].iloc[0] - 2)
        assert month not in before["d"]
        with pytest.raises(ValidationError, match="indisponível"):
            app.score_revised_month("budget", month, available_at=release - pd.Timedelta(minutes=1))

    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        prior = app.get_latest_forecast("budget")
        checkpoints = engine.repository._records("SELECT payload FROM detector_checkpoints ORDER BY node_id")
        revision = reload_data(app)
        revised_b = b.iloc[57] + .5
        revision["known_actuals"]["b"].loc[month] = revised_b
        result = app.reload_history("budget", batch_id="correct-b", available_at=release + pd.Timedelta(days=1),
                                    **revision)
        assert result["republished"] and result["closed_month"] is None and result["series_revisions"] == {}
        latest = app.get_latest_forecast("budget")
        assert latest.forecast_id != prior.forecast_id
        assert latest.targets.equals(prior.targets)
        assert latest.selected_model_runs == prior.selected_model_runs
        np.testing.assert_array_equal(latest.paths["total"], latest.paths["y"] + latest.paths["w"])
        assert app.get_closing("budget", month) == original
        operational = app.analyze_month("budget", output="y", forecast_id=initial.forecast_id, period=month)
        revised = app.analyze_month("budget", output="y", forecast_id=initial.forecast_id, period=month,
                                    actuals_version="revised")
        unavailable = app.analyze_month("budget", output="y", forecast_id=initial.forecast_id, period=month,
                                        actuals_version="revised", available_at=release - pd.Timedelta(minutes=1))
        assert unavailable["error"] is None
        assert operational["error"].actual_values["b"] == b.iloc[57]
        assert revised["error"].actual_values["b"] == revised_b
        assert operational["projection"] == revised["projection"]
        assert operational["error"].forecast_mean == revised["error"].forecast_mean
        assert revised["error"].reconciliation_error == pytest.approx(0)
        old_tree = latest.metadata["hierarchy_id"]
        score = next(s for s in app.score_revised_month("budget", month)["scores"] if s["node_id"] == "y")
        expected = actuals[0]["a"] * revised_b * actuals[0]["c"] + actuals[0]["d"]
        assert score["revised_actual"] == expected
        assert score["revised_pit"] == np.mean(initial.paths["y"][:, 0] <= expected)
        as_closed = app.score_revised_month("budget", month, available_at=release)
        assert all(s["revised_z"] == s["original_z"] for s in as_closed["scores"])
        assert engine.repository._records("SELECT payload FROM detector_checkpoints ORDER BY node_id") == checkpoints
        app.activate_hierarchy("budget", tree("2"))
        assert app.score_revised_month("budget", month)["hierarchy_id"] == old_tree
        assert app.get_reload("budget", "first") == batch
        assert app.reload_history("budget", batch_id="first", available_at=release, vintages=vintages,
                                  **payload) == {**batch, "idempotent_replay": True}
        payload["histories"]["d"].iloc[0] += 1
        with pytest.raises(RepositoryConflictError, match="outro conteúdo"):
            app.reload_history("budget", batch_id="first", available_at=release, vintages=vintages, **payload)


def test_reload_noop_validation_atomicity_and_calendar_editions(workflow_setup, monkeypatch):
    path, dates, b, actuals, initial, *_ = workflow_setup
    cutoff = dates[56]
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        same = reload_data(app)
        empty = app.reload_history("budget", batch_id="noop", available_at=cutoff, **same)
        assert empty["changes"] == ()
        assert not empty["republished"] and empty["forecast_id"] == initial.forecast_id
        payload = reload_data(app, next_month=dates[57], actuals=actuals[0], b=b.iloc[57])
        vintage = (KnownVintage("b", dates[81], dates[57], b.iloc[81]),)
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("falha antes da publicação")
            patch.setattr(app, "_emit", fail)
            with pytest.raises(RuntimeError, match="publicação"):
                app.reload_history("budget", batch_id="advance", available_at=dates[57],
                                   vintages=vintage, **payload)
        assert app.get_reload("budget", "advance") is None
        assert app.get_closing("budget", dates[57]) is None
        assert app.get_latest_forecast("budget").forecast_id == initial.forecast_id
        assert engine.get_series("budget/a").revision == 0
        assert engine.repository._sql("SELECT count(*) FROM detector_checkpoints").fetchone()[0] == 0

        for bad, error in [(same["histories"]["a"].iloc[1:], "remover"),
                           (same["histories"]["a"].drop(dates[1]), "lacunas"),
                           (same["histories"]["a"].sort_index(ascending=False), "crescentes"),
                           (same["histories"]["a"].tz_localize(None), "fuso"),
                           (same["histories"]["a"].where(lambda x: x < x.max()), "finitos")]:
            with pytest.raises(ValidationError, match=error):
                app.reload_history("budget", batch_id="invalid", available_at=cutoff,
                                   histories={**same["histories"], "a": bad}, known_actuals=same["known_actuals"])
        with pytest.raises(ValidationError, match="próximo mês"):
            for name, series in (payload["histories"] | payload["known_actuals"]).items():
                series.loc[dates[58]] = actuals[1].get(name, b.iloc[58])
            app.reload_history("budget", batch_id="skip", available_at=dates[58], **payload)

        release = cutoff + pd.Timedelta(days=1)
        planned = KnownVintage("b", dates[57], release, b.iloc[57] + .2)
        calendar = app.reload_history("budget", batch_id="calendar", available_at=release, vintages=(planned,), **same)
        assert calendar["changes"] == () and calendar["calendar_changed"] and calendar["republished"]
        assert app.get_latest_forecast("budget").selected_model_runs == initial.selected_model_runs
        with pytest.raises(ValidationError, match="última carga"):
            app.reload_history("budget", batch_id="earlier", available_at=cutoff, **same)
        with pytest.raises(ValidationError, match="após"):
            future = KnownVintage("b", dates[57], release + pd.Timedelta(minutes=1), 2.)
            app.reload_history("budget", batch_id="future", available_at=release, vintages=(future,), **same)

        same["histories"]["a"].iloc[-1] += 1
        changed = app.reload_history("budget", batch_id="correct-a", available_at=release, **same)
        assert set(changed["series_revisions"]) == {"a"}
        latest = app.get_latest_forecast("budget")
        assert latest.selected_model_runs["a"] != initial.selected_model_runs["a"]
        assert latest.selected_model_runs["d"] == initial.selected_model_runs["d"]
        assert app.get_actuals_as_of("budget", release)["a"].iloc[-1] == same["histories"]["a"].iloc[-1]


def test_reload_invalidates_pending_reviews_and_labels_corrected_backtest(workflow_setup):
    path, dates, _, _, initial, *_ = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        old = app.review_models("budget")
        assert not old["exploratory"]
        payload = reload_data(app)
        payload["known_actuals"]["b"].iloc[8] += .2
        app.reload_history("budget", batch_id="correct-for-review", available_at=dates[56], **payload)
        assert app.get_latest_forecast("budget").metadata["selection_run_id"] == initial.composition_run_id
        new = app.review_models("budget")
        assert new["review_id"] != old["review_id"] and new["exploratory"]
        assert new["evaluation_basis"] == "revised_snapshot"
        assert not engine.get_composition_run(new["challenger_id"]).causal
        with pytest.raises(RepositoryConflictError, match="obsoleta"):
            app.approve_selection("budget", old["review_id"], analyst="Ana", rationale="Teste",
                                  long_horizon_adequate=True)
        with pytest.raises(ValidationError, match="exploratória"):
            app.approve_selection("budget", new["review_id"], analyst="Ana", rationale="Teste",
                                  long_horizon_adequate=True)


def test_migration_seeds_only_current_snapshot_and_keeps_original_closing(workflow_setup):
    path, dates, b, actuals, *_ = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        closing = app.close_month("budget", dates[57], actuals[0], {"b": b.iloc[57]},
                                  vintages=(KnownVintage("b", dates[81], dates[57], b.iloc[81]),))
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            DROP TABLE workflow_publications;
            DROP TABLE batch_series_revisions;
            DROP TABLE actual_versions;
            DROP TABLE source_batches;
            DROP TABLE IF EXISTS model_config_versions;
            PRAGMA user_version=1;
        """)
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        assert engine.repository._sql("PRAGMA user_version").fetchone()[0] == 5
        assert engine.repository._sql("PRAGMA foreign_key_check").fetchall() == []
        baseline = app.get_reload("budget", "__migration__")
        assert app.analyze_month("budget", output="y", base_date=dates[56], period=dates[57])["error"] is not None
        assert baseline["cutoff"] == dates[57]
        with pytest.raises(ValidationError, match="indisponível"):
            app.get_actuals_as_of("budget", baseline["available_at"] - pd.Timedelta(seconds=1))
        assert app.get_actuals_as_of("budget", baseline["available_at"])["b"].iloc[-1] == b.iloc[57]
        assert app.get_closing("budget", dates[57]) == closing
        revised = app.score_revised_month("budget", dates[57])
        assert all(score["original_z"] == score["revised_z"] for score in revised["scores"])
        later = app.reload_history("budget", batch_id="post-migration", available_at=baseline["available_at"],
                                   **reload_data(app))
        assert not later["republished"]


def test_closing_preserves_monitoring_when_prior_forecast_has_no_input_paths(workflow_setup):
    path, dates, b, actuals, initial, *_ = workflow_setup
    month = dates[57]
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        header = engine.repository._record(
            "SELECT payload FROM composed_forecasts WHERE id=?", initial.forecast_id,
        )
        header.pop("input_paths")
        engine.repository._sql("UPDATE composed_forecasts SET payload=? WHERE id=?",
                               pack(header), initial.forecast_id)
        result = app.close_month("budget", month, actuals[0], {"b": b.iloc[57]},
                                 vintages=(KnownVintage("b", dates[81], month, b.iloc[81]),))
        assert all(score["attribution"] == {"status": "unavailable", "reason": "missing_input_paths"}
                   and score["ewma"]["sequence"] == 1 for score in result["scores"])
        assert app.analyze_month("budget", output="total", period=1)["projection"].forecast_id == result["forecast_id"]


def test_simultaneous_reloads_and_retry_after_next_closing(workflow_setup):
    path, dates, b, actuals, _, *_ = workflow_setup
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        data = reload_data(app, next_month=dates[57], actuals=actuals[0], b=b.iloc[57])

    def run_batch():
        with open_engine(path) as engine:
            app = MonthlyWorkflow(engine, formulas=FORMULAS)
            return app.reload_history("budget", batch_id="first", available_at=dates[57],
                                      vintages=(KnownVintage("b", dates[81], dates[57], b.iloc[81]),), **data)

    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(lambda _: run_batch(), range(2)))
    assert first["forecast_id"] == second["forecast_id"]
    assert first["idempotent_replay"] != second["idempotent_replay"]
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        closed = app.close_month("budget", dates[58], actuals[1], {"b": b.iloc[58]},
                                 vintages=(KnownVintage("b", dates[82], dates[58], b.iloc[82]),))
        assert all(score["ewma"]["sequence"] == 2 for score in closed["scores"])
        assert engine.get_series("budget/a").revision == 2
    replay = run_batch()
    assert replay["idempotent_replay"] and replay["forecast_id"] == first["forecast_id"]
