import json
import logging
from base64 import b64encode
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from examples.replay_monthly import ALTERNATIVE, FORMULAS, initialize, synthetic
from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec, ExecutionReport,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, JointSearchPolicy, KnownVintage, MedianSpec,
    MonthlySelectionObjective, MonthlyWorkflow, ValidationError, open_engine,
)


def demo(engine, detail="full", wid="demo"):
    dates = pd.date_range("2019-01-31", periods=74, freq="ME", tz="UTC")
    rng = np.random.default_rng(42)
    signal = rng.normal(0, .02, 50)
    raw = {n: pd.Series(100 * np.exp(np.cumsum(signal + rng.normal(0, .007, 50))), index=dates[:50])
           for n in "abc"}
    raw["d"] = pd.Series(2., index=dates[10:50])
    names = ("a", "b", "c")
    factor = CommonFactorPolicy(names, log_inputs=names, factor_forecast="engine",
                                factor_candidates=("empirical_level", "seasonal_ar1"))
    cfg = CompositionPolicy(common_factor=factor, store_backtest_rows=True, coverage_range=None, n_backtest_paths=100,
                            joint_search=JointSearchPolicy(MonthlySelectionObjective("total", (1, 3)),
                                                           max_evaluations=6, local_combinations=2))
    app = MonthlyWorkflow(engine, trace_level=detail,
                          formulas={("p", "1"): lambda v: v["a"] * v["b"] * v["k"],
                                    ("s", "1"): lambda v: v["c"] + v["d"]})
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("l", "root", "leaf", "left", "p", "1"),
        HierarchyNode("r", "root", "leaf", "right", "s", "1"),
    ))
    fc = app.start_workflow(
        wid, tree, raw, known_actuals={"k": pd.Series(1., index=dates[:50])},
        vintages=tuple(KnownVintage("k", t, dates[0], 1.) for t in dates),
        composition_policy=cfg, backtest=BacktestConfig(38, horizon=24), n_paths=150,
        input_policies={n: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8))) for n in names},
    )
    return app, fc


def test_full_inspection_pinned_and_export(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="time_series_lab.execution")
    with open_engine(tmp_path / "lab.db") as engine:
        app, fc = demo(engine, wid="<script>alert(1)</script>")
        wid = fc.metadata["workflow_id"]
        formulas = app.formulas
        execution = app.get_publication(wid)["execution_id"]
        logs = [record.lab for record in caplog.records if hasattr(record, "lab")]
        assert {row["execution_id"] for row in logs} == {execution}
        assert logs[-1]["event"] == "execution.completed"
        assert any(row["event"] == "optimization.evaluated" for row in logs)
        assert not any("paths" in row or "values" in row for row in logs)
        snapshot = app.get_actuals_as_of(wid)
        snapshot["a"].iloc[1] += 1
        known = snapshot.pop("k")
        known.iloc[2] += 1
        app.reload_history(wid, batch_id="revision", available_at=known.index[-1],
                           histories=snapshot, known_actuals={"k": known})
    with open_engine(tmp_path / "lab.db") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        writes = engine.repository._connection.total_changes
        report = app.inspect_execution(wid, execution_id=execution)
        assert isinstance(report, ExecutionReport)
        assert report.forecast_id == fc.forecast_id
        assert report.summary()["inputs"] == 5
        assert "publication.completed" in report.timeline().event.tolist()
        assert (report.timeline().duration_ms.dropna() >= 0).all()
        assert report.variable("a").history().iloc[1] == snapshot["a"].iloc[1] - 1
        assert report.variable("k").history().iloc[2] == 1
        latest = app.inspect_execution(wid, base_date=known.index[-1].date())
        assert latest.batch_id == "revision"
        assert latest.variable("k").history().iloc[2] == 2
        assert latest.variable("k").selection()["mode"] == "known"
        with pytest.raises(ValidationError):
            report.variable("k").residuals()
        assert report.variable("d").decisions().shape[0] > 0
        var, factor = report.variable("a"), report.factor()
        assert len(var.candidates()) == 2 and var.candidates().crps.is_monotonic_increasing
        assert var.selection()["component"] == "own"
        assert var.characterization().nobs == 50
        assert len(var.residuals().observed) == 49
        assert 0 < factor.explained_variance() <= 1
        assert factor.residual_correlations().shape == (3, 3)
        assert len(factor.forecast()) == 24
        loading = factor.loadings().set_index("input").loc["a", "loading"]
        np.testing.assert_allclose(factor.history() * loading + factor.own_history().a,
                                   np.log(var.history()).diff().iloc[1:])
        parts = var.decomposition()
        np.testing.assert_allclose(parts["last"] + parts.factor + parts.own, var.forecast()["mean"])
        opt = report.optimization()
        assert opt.iterations().selected.sum() == 1
        assert opt.iterations().loc[lambda f: f.selected, "joint_id"].item() == opt.winner()["selected_id"]
        assert opt.objective_history().best_eligible.dropna().is_monotonic_decreasing
        assert not report.backtest("total").empty
        sim = report.simulation()
        assert sim.coherence_checks().exact.all()
        assert len(sim.distributions()) == 72
        total = sim.distributions().query("name == 'total'")
        np.testing.assert_allclose(total[["q25", "q75"]].to_numpy().T,
                                   np.quantile(fc.paths["total"], [.25, .75], axis=0))
        assert sim.quantiles("total").shape == (24, 3)
        pairs = sim.compare_correlations(horizon=2)
        assert pairs.query("right == 'd'").historical.isna().all()
        assert pairs.query("right == 'd'").n_historical.max() == 39
        np.testing.assert_allclose(sim.changes(horizon=2).a, np.diff(np.log(fc.input_paths["a"]), axis=1)[:, 0])
        assert sim.correlation_matrix("historical").loc["a", "b"] > .5
        for h in (0, 25):
            with pytest.raises(ValidationError):
                sim.compare_correlations(horizon=h)
        payload = json.loads(report.to_json(tmp_path/"report.json", detail="full"))
        assert payload["summary"][0]["execution_id"] == execution and "history" in payload
        assert "history" not in json.loads(report.to_json())
        html = report.to_html(tmp_path/"report.html")
        assert "<script>" not in html and "&lt;script&gt;" in html
        assert 'href="#timeline"' in html and "Ver detalhes" in html
        assert "input_paths" not in html and "lambda" not in html
        full = report.to_html(detail="full")
        assert full.count("<script") == 1 and "&lt;script&gt;" in full
        script = full.split('<script type="text/javascript">')[1].split("</script>")[0]
        digest = b64encode(sha256(script.encode()).digest()).decode()
        assert f"script-src 'sha256-{digest}'" in full and "default-src 'none'" in full
        assert 'id="series"' in full and 'id="period"' in full and '<svg class="fan"' in full
        assert "Faixa de 50%" in full and "Faixa de 95%" in full and "Parte própria" in full
        assert 'id="qualidade"' in full and "H13 a H24" in full and "H1 a H3" in full
        assert "A previsão é determinística" in full
        assert engine.repository._connection.total_changes == writes


def test_gap_and_realized_are_different_decisions(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="time_series_lab.execution")
    with open_engine(tmp_path / "lab.db") as engine:
        app = initialize(engine)
        original = app.inspect_execution("demo")
        series = synthetic()
        t = series.index[50]
        args = ("demo", t, {"x": series.loc[t]}, {})
        close = app.close_month(*args)
        assert app.close_month(*args)["publication"]["execution_id"] == close["publication"]["execution_id"]
        gap = app.inspect_execution("demo", base_date=t)
        assert gap.forecast is None and gap.receipt["last_valid_forecast_id"] == original.forecast_id
        assert gap.attempts().status.iloc[0] == "contract_violation"
        assert "violation" in gap.warnings().kind.values
        assert "constraint.violated" in gap.timeline().event.values
        assert "outputs" not in json.loads(gap.to_json(detail="full"))
        blocked = gap.to_html()
        assert "Sem publicação" in blocked and "Emissão bloqueada" in blocked
        assert 'id="projecao"' not in blocked and '<svg class="fan"' not in blocked
        with pytest.raises(ValidationError, match="sem emissão"):
            gap.simulation()
        with pytest.raises(ValidationError):
            app.inspect_execution("demo", forecast_id=original.forecast_id, base_date=t)
        with pytest.raises(ValidationError):
            app.inspect_execution("demo", execution_id="x")
        with pytest.raises(ValidationError):
            app.inspect_execution("demo", base_date="2025-01-13")
        previous = app.inspect_execution("demo", forecast_id=original.forecast_id)
        outcome = previous.realized().query("output == 'total'").iloc[0]
        assert outcome.error == pytest.approx(previous.analyze("total", 1)["error"].error)
        assert outcome.crps >= 0 and np.isfinite(outcome.z)
        assert "realized" not in previous.to_frames()
        assert previous.to_frames()["inputs"]["name"].unique().tolist() == ["x"]
        assert "input_realized" not in previous.to_frames()
        frames = previous.to_frames(include_realized=True)
        assert len(frames["realized"]) == 3
        observed_input = previous.variable("x").realized().iloc[0]
        bounds = previous.variable("x").forecast().iloc[0]
        assert observed_input.actual == series.loc[t]
        assert observed_input.lower == bounds.lower and observed_input.upper == bounds.upper
        assert observed_input.covered == (bounds.lower <= observed_input.actual <= bounds.upper)
        assert "O único realizado" not in previous.to_html()
        observed = previous.to_html(include_realized=True)
        assert "O único realizado" in observed and "Surpresa z" in observed
        assert '<circle class="observed"' in observed or '<circle class="outside"' in observed
        assert "Entrada · x" in observed and "Cobertura deste corte" in observed
        assert previous.factor().history().empty and previous.optimization().iterations().empty
        assert previous.simulation().compare_correlations().empty
        with pytest.raises(ValidationError):
            app.close_month("demo", series.index[51], {}, {})
        assert caplog.records[-1].lab["event"] == "execution.failed"
        assert app.inspect_execution("demo").execution_id == gap.execution_id


def test_alternative_and_disabled_trace():
    ids = []
    for level in ("off", "summary"):
        with open_engine(":memory:") as engine:
            initialize(engine, ALTERNATIVE)
            app = MonthlyWorkflow(engine, formulas=FORMULAS, trace_level=level)
            series = synthetic()
            app.close_month("demo", series.index[50], {"x": series.iloc[50]}, {})
            report = app.inspect_execution("demo")
            ids.append(report.forecast_id)
            assert report.timeline().empty == (level == "off")
            assert report.summary()["status"] == "published_with_alternative"
            assert "substitution" in report.warnings().kind.values
            assert "Substituição temporária" in report.to_html(detail="full")
            selection = report.variable("x").selection()
            assert selection["approved"] != selection["effective"]
            assert report.metrics("total")["combination_id"] != report.metrics("total")["approved_combination_id"]
            assert report.simulation().coherence_checks().exact.all()
    assert ids[0] == ids[1]


def test_manual_reissue_is_separate_from_approval():
    with open_engine(":memory:") as engine:
        app = initialize(engine)
        original = app.inspect_execution("demo")
        for period, reissue in [(6, False), (8, True)]:
            current = app.get_model_config("demo")
            app.override_model("demo", "x", MedianSpec(period), analyst="QA", rationale="teste",
                               expected_version_id=current["version_id"], reissue=reissue)
            latest = app.inspect_execution("demo")
            if not reissue:
                assert latest.execution_id == original.execution_id
        assert latest.execution_id != original.execution_id
        assert latest.summary()["operation"] == "override_model"
        assert latest.attempts().source.item() == "override"
        assert latest.metrics("total")["reason"] == "no_archived_scores"
        assert app.inspect_execution("demo", execution_id=original.execution_id).forecast_id == original.forecast_id
