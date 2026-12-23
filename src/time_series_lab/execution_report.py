"""Read-only inspection of one decision, pinned to its archived data and models."""
from functools import cached_property

import numpy as np
import pandas as pd

from ._sqlite_codec import unpack
from .contracts import TimeSeries, ValidationError
from .diagnostics import characterize_series
from .sqlite_repository import _timestamp_key
from .simulation_report import SimulationReport, distribution_frame


def _decision(app, state, base_date, forecast_id, execution_id):
    if sum(v is not None for v in (base_date, forecast_id, execution_id)) > 1:
        raise ValidationError("escolha apenas base_date, forecast_id ou execution_id")
    wid = state["workflow_id"]
    sql = "SELECT sequence, payload FROM source_batches WHERE workflow_id=?"
    args = [wid]
    if base_date is not None:
        try:
            date = pd.Timestamp(base_date)
            zone = state["cutoff"].tz
            date = date.tz_localize(zone) if date.tz is None else date.tz_convert(zone)
            if not date.is_month_end or date != date.normalize():
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValidationError("base_date deve ser fim de mês no fuso do workflow") from exc
        sql += " AND cutoff=?"
        args.append(_timestamp_key(date))
    if forecast_id is not None:
        sql += " AND forecast_id=?"
        args.append(forecast_id)
    for seq, blob in app.repository._sql(sql + " ORDER BY sequence DESC", *args):
        batch = unpack(blob)
        decision = batch.get("publication")
        if batch["kind"] == "reload" and not (batch["changes"] or batch["calendar_changed"]):
            continue
        if not decision and batch["kind"] in ("migration", "model_config") and batch["forecast_id"]:
            fc = app.engine.get_composed_forecast(batch["forecast_id"])
            decision = dict(status="published", forecast_id=fc.forecast_id, cutoff=batch["cutoff"],
                            hierarchy_id=fc.metadata["hierarchy_id"], input_revisions=fc.input_revisions,
                            selection_run_id=fc.metadata.get("selection_run_id", fc.composition_run_id),
                            model_config_id=fc.metadata.get("model_config_id"))
        if decision and (execution_id is None or decision.get("execution_id") == execution_id):
            return seq, batch, decision
    raise ValidationError("execução não encontrada para o workflow e seletor informados")


class ExecutionReport:
    """Views are lazy. Keep the engine open while querying or exporting them."""

    def __init__(self, workflow, workflow_id, base_date=None, forecast_id=None, execution_id=None):
        self.workflow = workflow
        self.workflow_id = workflow_id
        self._state = workflow._state(workflow_id)
        self.sequence, batch, self.receipt = _decision(workflow, self._state, base_date, forecast_id, execution_id)
        self.batch_id = batch["batch_id"]
        self.available_at = batch["available_at"]
        self.execution_id = self.receipt.get("execution_id")
        self.cutoff = self.receipt["cutoff"]
        self.forecast_id = self.receipt["forecast_id"]
        self.tree = workflow.get_hierarchy(workflow_id, self.receipt["hierarchy_id"])
        self.inputs = (*self._state["series"], *self._state["known"])
        self._variables = {name: VariableReport(self, name) for name in self.inputs}

    @cached_property
    def forecast(self):
        if self.forecast_id is None:
            return None
        return self.workflow._published_forecast(self._state, None, self.forecast_id)

    @cached_property
    def selection(self):
        return self.workflow.engine.get_composition_run(self.receipt["selection_run_id"])

    @cached_property
    def factor_state(self):
        state = self.receipt.get("common_factor")
        if state is None and self.forecast is not None:
            state = self.forecast.metadata.get("common_factor")
        return state if state and state["cutoff"] == self.cutoff else {}

    def summary(self):
        keys = ("status", "failure", "forecast_id", "last_valid_forecast_id", "selection_run_id",
                "hierarchy_id", "model_config_id", "n_paths", "seed", "horizon", "review_recommended")
        return dict(workflow_id=self.workflow_id, execution_id=self.execution_id, batch_id=self.batch_id,
                    operation=self.receipt.get("operation"), causal=self.selection.causal,
                    composition_run_id=self.forecast.composition_run_id if self.forecast else None,
                    cutoff=self.cutoff, available_at=self.available_at, inputs=len(self.inputs),
                    outputs=len(self.tree.nodes), attempts=len(self.receipt.get("attempts", ())),
                    substitutions=len(self.receipt.get("substitutions", ())),
                    **{key: self.receipt.get(key) for key in keys})

    def timeline(self):
        rows = self.receipt.get("timeline", ())
        return pd.DataFrame(rows).assign(execution_id=self.execution_id, cutoff=self.cutoff,
                                         workflow_id=self.workflow_id, operation=self.receipt.get("operation"))

    def attempts(self):
        return pd.DataFrame([dict(attempt=i, **row) for i, row in enumerate(self.receipt.get("attempts", ()), 1)])

    def warnings(self):
        rows = []
        for key in ("failure", "review_recommended"):
            if self.receipt.get(key):
                rows.append(dict(kind=key, reason=self.receipt[key]))
        for i, attempt in enumerate(self.receipt.get("attempts", ()), 1):
            rows.extend(dict(kind="violation", attempt=i, **v) for v in attempt.get("violations", ()))
            if attempt.get("status") != "published":
                rows.append(dict(kind="attempt", attempt=i, reason=attempt.get("reason") or attempt.get("status")))
        for item in self.receipt.get("substitutions", ()):
            rows.append(dict(kind="substitution", **item))
        for name, reason in self.factor_state.get("fallback", {}).items():
            rows.append(dict(kind="factor_fallback", input=name, reason=reason))
        if self.forecast is not None and self.forecast.dependency.fallback:
            rows.append(dict(kind="dependency_fallback", reason=self.forecast.dependency.reason))
        if self.factor_state.get("temporal_fallback"):
            rows.append(dict(kind="temporal_fallback", reason=self.factor_state["temporal_fallback"]))
        if self.factor_state.get("search", {}).get("fallback"):
            rows.append(dict(kind="search_fallback", reason=self.factor_state["search"]["fallback"]))
        if not self.execution_id:
            rows.append(dict(kind="trace_unavailable", reason="sem telemetria gravada"))
        if not self.selection.search_diagnostics.get("marginal_candidates"):
            rows.append(dict(kind="ranking_unavailable", reason="sem ranking marginal arquivado"))
        return pd.DataFrame(rows)

    def variable(self, name):
        if name not in self.inputs:
            raise ValidationError(f"entrada desconhecida: {name}")
        return self._variables[name]

    def factor(self):
        return FactorReport(self)

    def optimization(self):
        return OptimizationReport(self)

    def hierarchy(self):
        return pd.DataFrame([dict(node_id=n.node_id, parent_id=n.parent_id, kind=n.kind, output=n.output_name,
                                  expression_id=self.selection.expression_ids.get(n.output_name))
                             for n in self.tree.nodes])

    def combinations(self):
        """Combinations evaluated for the approved selection, including their output scores."""
        return pd.DataFrame(self.selection.scores)

    def simulation(self):
        self._require_forecast()
        return SimulationReport(self)

    def _require_forecast(self):
        if self.forecast is None:
            raise ValidationError("corte sem emissão válida. Consulte attempts() e warnings()")

    def backtest(self, output, *, cumulative=False):
        self._require_forecast()
        return self.workflow.get_backtest_rows(self.workflow_id, output=output, forecast_id=self.forecast_id,
                                               cumulative=cumulative)

    def metrics(self, output):
        self._require_forecast()
        return self.workflow.get_backtest_metrics(self.workflow_id, output=output, forecast_id=self.forecast_id)

    def analyze(self, output, period, **options):
        self._require_forecast()
        return self.workflow.analyze_month(self.workflow_id, output=output, period=period,
                                           forecast_id=self.forecast_id, **options)

    @cached_property
    def _subsequent_closings(self):
        self._require_forecast()
        return tuple(self.workflow.get_closing(self.workflow_id, target) for target in self.forecast.targets)

    def _realized(self, *, inputs):
        self._require_forecast()
        fc = self.forecast
        outputs = None if inputs else self.workflow._archived_outputs(self._state, fc)
        rows = []
        paths = fc.input_paths if inputs else fc.paths
        for h, (target, closing) in enumerate(zip(fc.targets, self._subsequent_closings, strict=True)):
            if closing is None:
                continue
            actual = closing["actuals"] | closing["known_actuals"]
            if not inputs:
                actual = self.workflow._realized_outputs(outputs, fc, actual)
            signals = {}
            if not inputs and closing.get("previous_forecast_id") == self.forecast_id:
                signals = {r["output_name"]: r for r in closing["scores"]}
            for name in paths:
                if name not in actual:
                    continue
                value = actual[name]
                draws = paths[name][:, h]
                lo, hi = np.quantile(draws, [.025, .975])
                mean = float(draws[0] if draws.min() == draws.max() else draws.mean())
                # Exact empirical CRPS, using order statistics instead of all pairs.
                n = len(draws)
                spread = np.dot(2 * np.arange(n) - n + 1, np.sort(draws)) / n**2
                score = signals.get(name, {})
                key = {"input" if inputs else "output": name}
                rows.append(dict(**key, target=target, horizon=h+1, actual=value, mean=mean,
                                 lower=lo, upper=hi, covered=lo <= value <= hi, error=value-mean,
                                 crps=np.abs(draws - value).mean() - spread,
                                 **{k: score.get(k) for k in ("z", "signals", "cusum", "ewma")}))
        return pd.DataFrame(rows)

    def realized(self):
        """First reported outcomes available now, evaluated with the original tree."""
        return self._realized(inputs=False)

    def input_realized(self):
        """First reported input outcomes against the archived forecast paths."""
        return self._realized(inputs=True)

    def to_frames(self, *, detail="summary", horizon=1, include_realized=False):
        from .execution_export import frames
        tables = frames(self, detail, horizon)
        if include_realized and self.forecast:
            tables["realized"] = self.realized()
            tables["input_realized"] = self.input_realized()
        return tables

    def to_json(self, path=None, **options):
        from .execution_export import export
        return export(self, "json", path, options)

    def to_html(self, path=None, **options):
        from .execution_export import export
        return export(self, "html", path, options)


class VariableReport:
    def __init__(self, report, name):
        self.report, self.name = report, name

    @cached_property
    def _series(self):
        r = self.report
        repo = r.workflow.repository
        if self.name in r._state["series"]:
            revision = r.receipt["input_revisions"][self.name]
            return repo.get_series_revision(r._state["series"][self.name], revision)
        # Sequence also disambiguates two retroactive updates with identical available_at.
        rows = repo._sql(
            """SELECT target, value FROM actual_versions JOIN source_batches USING(workflow_id,batch_id)
               WHERE workflow_id=? AND input_name=? AND sequence<=? ORDER BY target, sequence""",
            r.workflow_id, self.name, r.sequence)
        values = {pd.Timestamp(t).tz_convert(r.cutoff.tz): value for t, value in rows}
        return TimeSeries.from_pandas(self.name, pd.Series(values), frequency="ME")

    def history(self):
        return pd.Series(self._series.values.copy(), index=self._series.timestamps, name=self.name)

    def characterization(self, max_lag=20):
        return characterize_series(self._series, max_lag=max_lag)

    def candidates(self):
        rows = self.report.selection.search_diagnostics.get("marginal_candidates", {}).get(self.name, ())
        return pd.DataFrame(rows)

    def decisions(self):
        return pd.DataFrame(self.report.selection.search_diagnostics.get("candidate_decisions", {}).get(self.name, ()))

    def rejections(self):
        return pd.DataFrame([row for row in self.report.selection.rejections if row.get("input") == self.name])

    @cached_property
    def _model(self):
        fc = self.report.forecast
        if fc is not None and self.name in fc.selected_model_runs:
            return self.report.workflow.engine.get_model_run(fc.selected_model_runs[self.name])

    def selection(self):
        approved = self.report.selection.selected_specs.get(self.name)
        fit = self._model
        return dict(input=self.name, mode="forecast" if approved else "known",
                    revision=self.report.receipt["input_revisions"].get(self.name),
                    approved=repr(approved) if approved else None, effective=repr(fit.spec) if fit else None,
                    model_run_id=fit.model_run_id if fit else None,
                    component=("own" if fit.diagnostics.get("common_factor_residual") else "level") if fit else None)

    def residuals(self, max_lag=20):
        if self._model is None:
            raise ValidationError("entrada sem ajuste publicado neste corte")
        return self.report.workflow.engine.diagnose(self._model.series_id, model_ref=self._model.model_run_id,
                                                    max_lag=max_lag)

    def forecast(self):
        self.report._require_forecast()
        fc = self.report.forecast
        return distribution_frame(fc.targets, fc.input_paths[self.name])

    def realized(self):
        rows = self.report.input_realized()
        return rows.loc[rows["input"] == self.name].reset_index(drop=True) if not rows.empty else rows

    def decomposition(self):
        self.report._require_forecast()
        fc = self.report.forecast
        parts = fc.metadata.get("factor_contributions", {}).get(self.name)
        if not parts:
            return pd.DataFrame()
        return pd.DataFrame(dict(target=fc.targets, **parts, mean=fc.input_paths[self.name].mean(axis=0)))


class FactorReport:
    def __init__(self, report):
        self.report, self.state = report, report.factor_state

    def history(self):
        if "factor_index" not in self.state:
            return pd.Series(dtype=float, name="factor")
        return pd.Series(self.state["factor_values"], index=self.state["factor_index"], name="factor")

    def temporal(self):
        """Distinguish the seasonal reference from the temporal family actually selected."""
        f = self.state
        if not f:
            return {}
        return dict(extractor=f["policy"]["extractor"], shared=f["policy"]["shared"],
                    model=f.get("temporal_model", "seasonal_ar1") if f["loadings"] else None,
                    rho=f.get("rho"), seasonal=f.get("seasonal"), counts=f.get("seasonal_counts"),
                    scores=f.get("temporal_scores"), origins=f.get("temporal_origins"),
                    rejections=f.get("temporal_rejections"), fallback=f.get("temporal_fallback"))

    def explained_variance(self):
        return self.state.get("explained_variance")

    def loadings(self):
        f = self.state
        weights = f.get("projection", {}).get("weights") or {}
        multipliers = (f.get("variant") or f.get("search") or {}).get("multipliers", {})
        return pd.DataFrame([dict(input=n, loading=f["loadings"].get(n), weight=weights.get(n),
                                  ols=f.get("ols_loadings", {}).get(n), multiplier=multipliers.get(n, 1.),
                                  overlap=f.get("overlap", {}).get(n), fallback=f["fallback"].get(n),
                                  scale="log" if n in f["policy"].get("log_inputs", ()) else "identity")
                             for n in f.get("policy", {}).get("inputs", ())])

    def own_history(self):
        data = {}
        for n, loading in self.state.get("loadings", {}).items():
            x = self.report.variable(n).history()
            if n in self.state["policy"].get("log_inputs", ()):
                x = np.log(x)
            data[n] = (x.diff() - loading * self.history()).dropna().tail(self.state["overlap"][n])
        return pd.DataFrame(data)

    def residual_correlations(self, *, include_factor=False):
        frame = self.own_history()
        if include_factor:
            label = "factor"
            while label in frame:
                label = "_" + label
            frame[label] = self.history()
        return frame.corr(min_periods=3)

    def forecast(self):
        self.report._require_forecast()
        fc = self.report.forecast
        paths = fc.metadata.get("factor_paths")
        return distribution_frame(fc.targets, paths) if paths is not None else pd.DataFrame()


class OptimizationReport:
    def __init__(self, report):
        self.run = report.selection
        self.joint = self.run.search_diagnostics.get("joint_search", {})
        self.pilot = report.factor_state.get("search", {})

    def iterations(self):
        rows = []
        for row in self.joint.get("candidates", ()):
            rows.append(dict(row, selected=row["joint_id"] == self.joint["selected_id"],
                             reference=row["joint_id"] == self.joint["reference_id"],
                             eligible=not row["rejections"], model=row["variant"]["model"],
                             mae_h1=row["central"]["h1"]["mae"], mae_cumulative=row["central"]["cumulative"]["mae"]))
        if not self.joint:
            for row in self.pilot.get("scores", ()):
                rows.append(dict(row, loss=row["objective"], selected=row["rotation"] == self.pilot["rotation"],
                                 eligible=True))
        return pd.DataFrame([dict(iteration=i, **r) for i, r in enumerate(rows, 1)])

    def objective_history(self):
        frame = self.iterations()
        if frame.empty:
            return frame
        frame["best_eligible"] = frame.loss.where(frame.eligible).astype(float).cummin().ffill()
        return frame[["iteration", "loss", "eligible", "best_eligible", "selected"]]

    def winner(self):
        if self.joint:
            return {k: self.joint[k] for k in ("decision", "selected_id", "selected", "selected_loss",
                                               "reference_id", "evaluations", "stop")}
        if self.pilot:
            return {k: v for k, v in self.pilot.items() if k not in ("scores", "rejections")}
        return {"mode": "marginal", "specs": self.run.selected_specs, "metrics": self.run.metrics}

    def rejections(self):
        rows = list(self.joint.get("rejections", self.pilot.get("rejections", ())))
        rows.extend(row for row in self.joint.get("candidates", ()) if row["rejections"])
        return pd.DataFrame(rows)
