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
