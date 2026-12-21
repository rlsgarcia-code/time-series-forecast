from dataclasses import replace
import sqlite3

import numpy as np
import pandas as pd
import pytest

from examples.replay_monthly import initialize, synthetic
from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, ConstantSpec, EmpiricalLevelSpec, HierarchyNode,
    HierarchyVersion, InputCandidatePolicy, MedianSpec, MonthlyWorkflow, PublicationError,
    PublicationPolicy, ReplayPolicy, RepositoryConflictError, ValidationError, open_engine,
)
from time_series_lab.contracts import IneligibleModelError


TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("p", "root", "leaf", "product", "p", "1"),
    HierarchyNode("s", "root", "leaf", "shared", "s", "1"),
))
FORMULAS = {
    ("p", "1"): lambda x: x["a"] * x["b"],
    ("s", "1"): lambda x: x["a"] + 1,
    ("s", "2"): lambda x: x["a"] + 2,
}
APPROVAL = {"analyst": "Ana", "rationale": "Revisão de forecast"}


def start(engine, *, constant=False, policy=None):
    values = synthetic() + 4
    a = pd.Series(4., index=values.index) if constant else values
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    baseline = app.start_workflow(
        "w", TREE, {"a": a.iloc[:50], "b": (values + 1).iloc[:50]},
        input_policies={"b": InputCandidatePolicy((EmpiricalLevelSpec(),))},
        backtest=BacktestConfig(30, horizon=24, seed=7),
        composition_policy=CompositionPolicy(coverage_range=None, n_backtest_paths=100),
        publication_policy=policy, n_paths=100, seed=7,
    )
    return app, baseline, a, values + 1


def test_preview_and_versioned_selective_and_full_rollback(tmp_path):
    db = tmp_path / "forecast.sqlite"
    with open_engine(db) as engine:
        app, baseline, *_ = start(engine)
        original = app.get_model_config("w")
        v0 = original["version_id"]
        writes = engine.repository._connection.total_changes
        p = app.preview_model_override("w", "a", MedianSpec(5))
        assert not p["violations"] and p["comparison_forecast_id"] == baseline.forecast_id
        assert engine.repository._connection.total_changes == writes
        chart = p["comparison"]
        assert len(chart) == 24 * 5
        row = chart.query("scope == 'output' and name == 'total' and horizon == 1").iloc[0]
        total = p["forecast"].paths["product"] + p["forecast"].paths["shared"]
        np.testing.assert_array_equal(p["forecast"].paths["total"], total)
        lo, hi = np.quantile(total[:, 0], [.025, .975])
        assert row.width_95 == pytest.approx(hi - lo)
        assert row.published_mean == baseline.distributions["total"].mean[0]
        v1 = app.override_model("w", "a", MedianSpec(5), expected_version_id=v0,
                                preview_token=p["preview_token"], **APPROVAL)
        assert v1["forecast_id"] is None
        assert app.get_latest_forecast("w").forecast_id == baseline.forecast_id
        assert app.get_publication("w")["model_config_id"] == v0
        v2 = app.override_model("w", "b", MedianSpec(7), expected_version_id=v1["version_id"],
                                reissue=True, **APPROVAL)
        assert v2["parent_id"] == v1["version_id"]
        second_edition = app.get_latest_forecast("w")
        assert second_edition.metadata["model_config_id"] == v2["version_id"]
        with pytest.raises(RepositoryConflictError, match="versão ativa"):
            app.override_model("w", "a", MedianSpec(11), expected_version_id=v1["version_id"], **APPROVAL)
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        v3 = app.rollback_model_config("w", v0, input_name="a", expected_version_id=v2["version_id"], **APPROVAL)
        assert v3["restored_from"] == v0
        assert v3["specs"] == {"a": original["specs"]["a"], "b": v2["specs"]["b"]}
        assert app.get_latest_forecast("w").forecast_id == v2["forecast_id"]
        v4 = app.rollback_model_config("w", v0, expected_version_id=v3["version_id"], reissue=True, **APPROVAL)
        assert v4["specs"] == original["specs"]
        history = app.list_model_configs("w")
        assert [row["action"] for row in history] == ["initial", "override", "override", "rollback", "rollback"]
        assert app.get_model_config("w", v2["version_id"]) == v2
        assert len({row["hierarchy_id"] for row in history}) == 1
        assert len({baseline.forecast_id, v2["forecast_id"], v4["forecast_id"]}) == 3
        for fc in (baseline, second_edition):
            np.testing.assert_array_equal(engine.get_composed_forecast(fc.forecast_id).paths["total"], fc.paths["total"])
        assert app.get_backtest_metrics("w", output="total", forecast_id=v4["forecast_id"])["reason"] == "no_archived_scores"


def test_current_contract_rejects_activation_atomically_and_preview_has_no_side_effects():
    with open_engine(":memory:") as engine:
        app, baseline, *_ = start(engine)
        version = app.get_model_config("w")["version_id"]
        app.set_publication_policy("w", PublicationPolicy(outputs={"total": {"mean_min": 1000}}))
        p = app.preview_model_override("w", "a", MedianSpec(8))
        assert [v["horizon"] for v in p["violations"]] == list(range(1, 25))
        with pytest.raises(PublicationError) as exc:
            app.override_model("w", "a", MedianSpec(8), expected_version_id=version,
                               preview_token=p["preview_token"], reissue=True, **APPROVAL)
        assert exc.value.violations == p["violations"]
        assert len(app.list_model_configs("w")) == 1
        assert app.get_latest_forecast("w").forecast_id == baseline.forecast_id


def test_rollback_refits_at_new_cutoff_and_rejects_ineligible_restoration():
    with open_engine(":memory:") as engine:
        app, _, a, b = start(engine, constant=True)
        v0 = app.get_model_config("w")
        assert v0["specs"]["a"] == ConstantSpec()
        p = app.preview_model_override("w", "a", EmpiricalLevelSpec())
        v1 = app.override_model("w", "a", EmpiricalLevelSpec(), expected_version_id=v0["version_id"], **APPROVAL)
        app.close_month("w", a.index[50], {"a": 6., "b": b.iloc[50]}, {})
        after = app.get_latest_forecast("w")
        assert after.metadata["model_config_id"] == v1["version_id"]
        with pytest.raises(IneligibleModelError, match="a .*constant"):
            app.rollback_model_config("w", v0["version_id"], expected_version_id=v1["version_id"],
                                      reissue=True, **APPROVAL)
        assert app.get_latest_forecast("w").forecast_id == after.forecast_id
        assert app.get_model_config("w") == v1
        assert len(app.list_model_configs("w")) == 2
        with pytest.raises(RepositoryConflictError):
            app.override_model("w", "a", MedianSpec(5), expected_version_id=p["version_id"], **APPROVAL)


def test_preview_token_expires_on_new_data_and_rollback_uses_current_tree():
    with open_engine(":memory:") as engine:
        app, _, a, b = start(engine)
        v0 = app.get_model_config("w")["version_id"]
        p = app.preview_model_override("w", "a", MedianSpec(5))
        app.close_month("w", a.index[50], {"a": a.iloc[50], "b": b.iloc[50]}, {})
        with pytest.raises(RepositoryConflictError, match="prévia"):
            app.override_model("w", "a", MedianSpec(5), expected_version_id=v0,
                               preview_token=p["preview_token"], **APPROVAL)
        v1 = app.override_model("w", "a", MedianSpec(5), expected_version_id=v0, **APPROVAL)
        new_tree = HierarchyVersion((*TREE.nodes[:2], replace(TREE.nodes[2], formula_version="2")))
        edition = app.activate_hierarchy("w", new_tree)
        assert app.get_model_config("w")["version_id"] == v1["version_id"]
        assert edition.metadata["model_config_id"] == v1["version_id"]
        v2 = app.rollback_model_config("w", v0, expected_version_id=v1["version_id"], reissue=True, **APPROVAL)
        restored = engine.get_composed_forecast(v2["forecast_id"])
        assert restored.metadata["hierarchy_id"] == edition.metadata["hierarchy_id"]
        np.testing.assert_array_equal(restored.paths["shared"], restored.input_paths["a"] + 2)


def test_replay_can_apply_analyst_change_in_journal_or_evaluate_baseline():
    with open_engine(":memory:") as engine:
        app, _, a, b = start(engine)
        v0 = app.get_model_config("w")["version_id"]
        app.override_model("w", "a", MedianSpec(5), expected_version_id=v0, reissue=True, **APPROVAL)
        app.close_month("w", a.index[50], {"a": a.iloc[50], "b": b.iloc[50]}, {})
        report = app.replay("w", policies={
            "baseline": ReplayPolicy(), "with_override": ReplayPolicy(apply_model_config_changes=True),
        }, output="total")
        assert len(report.publications) == 4
        for _, group in report.events.groupby("policy"):
            assert list(group.kind) == ["initial", "model_config", "close_month"]
        assert report.events.query("kind == 'model_config'").model_config_id.nunique() == 2
        assert len(app.list_model_configs("w")) == 2


def test_schema_four_migrates_workflow_from_active_selection(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with open_engine(path) as engine:
        app, baseline, *_ = start(engine)
        state = app._state("w")
        original_specs = app.get_model_config("w")["specs"]
        state.pop("model_config_id")
        app._update(state)
    with sqlite3.connect(path) as db:
        db.executescript("DROP TABLE model_config_versions; PRAGMA user_version=4;")
    with open_engine(path) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        current, = app.list_model_configs("w")
        assert current["action"] == "migration" and current["parent_id"] is None
        assert app.get_model_config("w") == current
        assert current["specs"] == original_specs
        archive = app.get_latest_forecast("w")
        assert archive.forecast_id == baseline.forecast_id
        np.testing.assert_array_equal(archive.paths["total"], baseline.paths["total"])
        assert engine.repository._sql("PRAGMA foreign_key_check").fetchall() == []
