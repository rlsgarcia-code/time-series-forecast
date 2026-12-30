"""Isolated, journal-driven monthly policy evaluation."""

from dataclasses import asdict, dataclass, replace
from itertools import takewhile
from typing import Mapping

import numpy as np
import pandas as pd

from .calibration import calibrate_intervals
from .calendar_metrics import calendar_slice, cumulative_errors, normalize_calendar_window
from .candidate_policy import CandidatePolicy
from .composition import CompositionPolicy
from .common_factor import CommonFactorPolicy, observed_factor
from .factor_reports import contribution_rows, economic_comparison, input_comparison
from .contracts import BacktestConfig, IneligibleModelError, TimeSeries, ValidationError, content_id
from .engine import ForecastEngine
from .execution_trace import event as trace_event, execution_fields
from .monthly_data import MonthlyData
from .monthly_workflow import HierarchyVersion, KnownVintage, MonthlyWorkflow, _is_month_end
from .publication import PublicationPolicy
from .refit import RefitPolicy
from .replay_graph import missing_calendar
from .selection_config import InputCandidatePolicy, MonthlySelectionObjective
from .sqlite_repository import SQLiteRepository, _timestamp_key


@dataclass(frozen=True)
class ReplayPolicy:
    """An explicit counterfactual. No publication guard or review unless requested."""

    publication_policy: PublicationPolicy | None = None
    backtest: BacktestConfig | None = None
    composition_policy: CompositionPolicy | None = None
    candidate_policy: CandidatePolicy | None = None
    input_policies: Mapping[str, InputCandidatePolicy] | None = None
    objective: MonthlySelectionObjective | None = None
    review_every: int = 0
    review_on_signal: bool = False
    approve_if_qualified: bool = False
    apply_model_config_changes: bool = False
    common_factor: CommonFactorPolicy | None = None
    disable_common_factor: bool = False
    refit_policy: RefitPolicy | None = None

    def __post_init__(self):
        if (type(self.review_every) is not int or self.review_every < 0
                or type(self.approve_if_qualified) is not bool or type(self.review_on_signal) is not bool
                or type(self.apply_model_config_changes) is not bool
                or type(self.disable_common_factor) is not bool
                or (self.refit_policy is not None and not isinstance(self.refit_policy, RefitPolicy))
                or (self.common_factor is not None and (
                    self.disable_common_factor or not isinstance(self.common_factor, CommonFactorPolicy)
                ))):
            raise ValidationError("frequência e regras de revisão inválidas")


@dataclass(frozen=True)
class ReplayReport:
    publications: pd.DataFrame
    events: pd.DataFrame
    reviews: pd.DataFrame
    cells: pd.DataFrame
    summary: pd.DataFrame
    by_horizon: pd.DataFrame
    factor_diagnostics: pd.DataFrame | None = None
    input_levels: pd.DataFrame | None = None
    input_comparison: pd.DataFrame | None = None
    factor_performance: pd.DataFrame | None = None
    factor_contributions: pd.DataFrame | None = None
    economic_comparison: pd.DataFrame | None = None
    graphs: tuple[dict, ...] = ()
    graph_selections: Mapping[str, dict] | None = None
    graph_points: pd.DataFrame | None = None
    reference_cutoff: pd.Timestamp | None = None
    calendar_window: tuple[str, str] | None = None
    analysis_id: str | None = None
    parent_analysis_id: str | None = None
    reused_cuts: int = 0
    computed_cuts: int = 0
    history_mode: str | None = None
    historical_source: str | None = None
    monthly_view: "ReplayReport | None" = None
    policy_updates: Mapping[str, dict] | None = None
    closing_cutoff: pd.Timestamp | None = None
    closing_failure: str | None = None

    def to_html(self, path=None):
        """Export the offline explorer of forecast origins for inputs and outputs."""
        from .replay_html import export_replay_html
        return export_replay_html(self, path)


    @property
    def by_publication_status(self):
        """Summarize routine and recovered forecasts on their own realized outcomes."""
        groups = ["policy", "output", "publication_status", "kind", "horizon"]
        rows = [dict(zip(groups, key), **_metrics(group)) for key, group in self.cells.groupby(groups)]
        return pd.DataFrame(rows)

    def compare_reference(self, reference):
        """Pair external point and cumulative forecasts to the same first reported outcomes."""
        keys = ["cutoff", "target", "output", "kind", "first_horizon", "horizon"]
        if not set(keys + ["mean"]).issubset(reference) or reference.duplicated(keys).any():
            raise ValidationError("referência exige média e chave única por origem, alvo, saída e janela")
        ref = reference[keys + ["mean"]].rename(columns={"mean": "reference_mean"}).copy()
        ref["reference_mean"] = pd.to_numeric(ref.reference_mean, errors="coerce")
        if not np.isfinite(ref.reference_mean.to_numpy(dtype=float)).all():
            raise ValidationError("médias de referência devem ser finitas")
        rows = self.cells.merge(ref, on=keys, how="left", validate="many_to_one")
        rows["reference_error"] = rows.actual - rows.reference_mean
        rows["paired"] = rows.error.notna() & rows.reference_error.notna()
        return rows

    def select_policy(self, *, output, min_publication_rate, min_h1, min_cumulative,
                      max_mae_h1=None, max_mae_cumulative=None):
        """Rank replayed policies by continuity with explicit paired quality requirements."""
        if (not 0 <= min_publication_rate <= 1 or type(min_h1) is not int or min_h1 < 1
                or type(min_cumulative) is not int or min_cumulative < 1
                or any(limit is not None and (not np.isfinite(limit) or limit < 0)
                       for limit in (max_mae_h1, max_mae_cumulative))):
            raise ValidationError("critérios inválidos para selecionar uma política")
        rows = self.summary[self.summary.output == output].copy()
        if rows.empty:
            raise ValidationError("saída ausente no replay")
        rows["eligible"] = ((rows.publication_rate >= min_publication_rate)
                            & (rows.n_h1 >= min_h1) & (rows.n_cumulative >= min_cumulative))
        for key, limit in (("mae_h1", max_mae_h1), ("mae_cumulative", max_mae_cumulative)):
            if limit is not None:
                rows["eligible"] &= rows[key].le(limit)
        return rows.sort_values(["eligible", "publication_rate", "mae_h1", "mae_cumulative", "policy"],
                                ascending=[False, False, True, True, True]).reset_index(drop=True)



def run_monthly_backtest(
    data: MonthlyData,
    hierarchy: HierarchyVersion,
    *,
    formulas,
    policies: Mapping[str, ReplayPolicy] | None = None,
    n_cpus: int = 1,
    trace_level: str = "summary",
    **backtest_options,
) -> ReplayReport:
    """Run a snapshot in memory with one marginal winner per input by default.

    Options such as start, end, output and n_paths are forwarded to
    `MonthlyWorkflow.run_monthly_backtest`. Provide a workflow for custom engine
    settings or for replaying a persisted journal.
    """
    if policies is None:
        policies = {"top1": ReplayPolicy(composition_policy=CompositionPolicy(
            preselect_top_k=1, max_combinations=1, coverage_range=None,
        ))}
    with SQLiteRepository(":memory:") as repository:
        app = MonthlyWorkflow(ForecastEngine(repository=repository, n_cpus=n_cpus),
                              formulas=formulas, trace_level=trace_level)
        return app.run_monthly_backtest(
            "monthly", data=data, hierarchy=hierarchy, policies=policies, **backtest_options,
        )


def _date(value, default):
    date = pd.Timestamp(value) if value is not None else default
    date = date.tz_localize(default.tz) if date.tz is None else date.tz_convert(default.tz)
    if not _is_month_end(date):
        raise ValidationError("replay exige datas de fim de mês")
    return date


def _journal(source, wid):
    repo = source.repository
    with repo.transaction():
        state = source._state(wid)
        batches = list(repo._records(
            "SELECT payload FROM source_batches WHERE workflow_id=? ORDER BY sequence", wid,
        ))
        if not batches or batches[0]["kind"] != "initial":
            raise ValidationError("não há histórico inicial de disponibilidade para replay causal")
        initial = batches[0]
        zone = initial["cutoff"].tz
        trees = {}
        for batch in batches:
            if not batch.get("hierarchy_id"):
                batch["hierarchy_id"] = repo.get_composed_forecast(batch["forecast_id"]).metadata["hierarchy_id"]
            version = batch["hierarchy_id"]
            if version not in trees:
                trees[version] = source.get_hierarchy(wid, version)
            if batch["kind"] == "close_month":
                batch["new_vintages"] = source.get_closing(wid, batch["cutoff"])["vintages"]
            batch["rows"] = []
        if "initial_vintages" not in initial:
            additions = {(v["input_name"], v["target"], v["as_of"])
                         for b in batches[1:] for v in b.get("new_vintages", ())}
            initial["initial_vintages"] = [
                dict(input_name=name, target=t, as_of=a, value=v)
                for name, rows in source._known_rows(state)[1].items() for (t, a), v in rows.items()
                if (name, t, a) not in additions and a <= initial["cutoff"]
            ]
        lookup = {b["batch_id"]: b for b in batches}
        for batch, name, target, value in repo._sql(
            "SELECT batch_id,input_name,target,value FROM actual_versions WHERE workflow_id=? ORDER BY target", wid,
        ):
            lookup[batch]["rows"].append((name, pd.Timestamp(target).tz_convert(zone), value))
        # ID and immutable metadata of the original series, never the latest revised observations.
        metadata = {}
        for sid, rev in repo._sql(
            "SELECT series_id,new_revision FROM batch_series_revisions WHERE workflow_id=? AND batch_id=?",
            wid, initial["batch_id"],
        ):
            metadata[sid] = repo.get_series_revision(sid, rev).metadata
    return state, batches, trees, metadata


def _snapshot_journal(source, wid, data, hierarchy, seed, n_paths):
    """Build the same ingestion sequence directly from the snapshot."""
    if (not isinstance(data, MonthlyData) or not isinstance(hierarchy, HierarchyVersion)
            or not isinstance(wid, str) or not wid.strip()):
        raise ValidationError("informe workflow_id, MonthlyData e HierarchyVersion para simular a partir dos dados")
    seed = 42 if seed is None else seed
    n_paths = 5_000 if n_paths is None else n_paths
    initial = data.initial_inputs()
    hierarchy_id = content_id("hierarchy", (wid, tuple(asdict(node) for node in hierarchy.nodes)))
    series_ids = {name: f"{wid}/{name}" for name in initial["histories"]}
    state = {
        "series": series_ids,
        "known": tuple(initial["known_actuals"]),
        "pit_clip": source.engine.config.pit_clip,
        "backtest": asdict(BacktestConfig(30, horizon=24, seed=seed)),
        "candidate_policy": asdict(CandidatePolicy.full_catalog()),
        "composition_policy": asdict(CompositionPolicy(
            preselect_top_k=1, max_combinations=1, coverage_range=None,
        )),
        "seed": seed,
        "n_paths": n_paths,
    }
    cutoff = data.initial_cutoff
    batches = [{
        "kind": "initial", "cutoff": cutoff, "available_at": cutoff.tz_convert("UTC"),
        "batch_id": "__initial__", "hierarchy_id": hierarchy_id,
        "initial_vintages": tuple(asdict(v) for v in initial["vintages"]),
        "rows": [(name, month, value) for name, series in
                 (initial["histories"] | initial["known_actuals"]).items() for month, value in series.items()],
    }]
    for closing in data.iter_closings():
        month = closing["month"]
        values = closing["actuals"] | closing["known_actuals"]
        batches.append({
            "kind": "close_month", "cutoff": month, "available_at": month.tz_convert("UTC"),
            "batch_id": f"__close__:{_timestamp_key(month)}", "hierarchy_id": hierarchy_id,
            "new_vintages": tuple(asdict(v) for v in closing["vintages"]),
            "rows": [(name, month, value) for name, value in values.items()],
        })
    return state, batches, {hierarchy_id: hierarchy}, {sid: {} for sid in series_ids.values()}


def _review(app, wid, policy):
    try:
        result = app.review_models(wid, objective=policy.objective)
    except IneligibleModelError as exc:
        return {"decision": "ineligible", "reason": str(exc)}
    record = {"review_id": result["review_id"], "incumbent": result["incumbent"],
              "challenger": result["challenger"], "decision": "review_only"}
    if "joint_search" in result["search_diagnostics"]:
        record["joint_search"] = result["search_diagnostics"]["joint_search"]
    if result["exploratory"]:
        record["decision"] = "exploratory"
    elif result.get("decision") == "no_qualified_challenger":
        record["decision"] = "no_qualified_challenger"
    elif policy.approve_if_qualified:
        if app._qualified_for_promotion(result):
            app.approve_selection(wid, result["review_id"], analyst="replay",
                                  rationale="regra simulada no repositório isolado", long_horizon_adequate=True)
            record["decision"] = "approved"
        else:
            record["decision"] = "not_qualified"
    return record


def _start(app, wid, tree, snapshot, state, initial, metadata, policy):
    config = initial.get("initial_config", state)
    histories = {}
    for name, sid in state["series"].items():
        series = pd.Series(snapshot[name]).sort_index()
        histories[name] = TimeSeries(sid, series.index, series.to_numpy(), "ME", metadata[sid])
    composition = policy.composition_policy or CompositionPolicy(**config["composition_policy"])
    if policy.disable_common_factor or policy.common_factor is not None:
        if policy.common_factor is not None and policy.composition_policy and composition.joint_search:
            raise ValidationError("declare o fator da busca conjunta somente em composition_policy")
        composition = replace(composition, common_factor=policy.common_factor, joint_search=None)
    app.start_workflow(
        wid, tree, histories, known_actuals={n: pd.Series(snapshot[n]) for n in state["known"]},
        vintages=tuple(KnownVintage(**v) for v in initial["initial_vintages"]),
        seed=config["seed"], n_paths=config["n_paths"], issue_horizon=state.get("issue_horizon", 24),
        backtest=policy.backtest or BacktestConfig(**config["backtest"]),
        candidate_policy=policy.candidate_policy or CandidatePolicy(**config["candidate_policy"]),
        composition_policy=composition,
        input_policies=(config.get("input_policies") if policy.input_policies is None else policy.input_policies),
        publication_policy=policy.publication_policy,
        refit_policy=policy.refit_policy or RefitPolicy(**(config.get("refit_policy") or {})),
    )


def _simulate(app, wid, name, policy, journal, batches):
    state, _, trees, metadata = journal
    snapshot = {n: {} for n in (*state["series"], *state["known"])}
    events, reviews, observations = [], [], {}
    advances = 0
    for sequence, batch in enumerate(batches):
        cutoff, kind = batch["cutoff"], batch["kind"]
        trace_event("replay.batch.started", index=sequence + 1, total=len(batches),
                    month=cutoff, kind=kind, hierarchy_id=batch["hierarchy_id"])
        tree = trees[batch["hierarchy_id"]]
        for key, target, value in batch["rows"]:
            snapshot[key][target] = value
        vintages = tuple(KnownVintage(**v) for v in batch.get("new_vintages", ()))
        if kind == "initial":
            _start(app, wid, tree, snapshot, state, batch, metadata, policy)
        else:
            if app.get_hierarchy(wid) != tree:
                app.activate_hierarchy(wid, tree)
            if kind == "reload":
                app.reload_history(
                    wid, batch_id=batch["batch_id"], available_at=batch["available_at"], vintages=vintages,
                    histories={k: pd.Series(snapshot[k]).sort_index() for k in state["series"]},
                    known_actuals={k: pd.Series(snapshot[k]).sort_index() for k in state["known"]},
                )
            elif kind == "close_month":
                app.close_month(wid, cutoff, actuals={k: snapshot[k][cutoff] for k in state["series"]},
                                known_actuals={k: snapshot[k][cutoff] for k in state["known"]}, vintages=vintages)
            elif kind == "model_config":
                if policy.apply_model_config_changes:
                    change = batch["model_config"]
                    replay_state = app._state(wid)
                    current = app.get_model_config(wid)
                    name_changed = change["input_name"]
                    specs = (current["specs"] | {name_changed: change["specs"][name_changed]}
                             if name_changed is not None else change["specs"])
                    if specs != current["specs"] or change["reissue"]:
                        with app.repository.transaction():
                            app._activate_model_config(
                                replay_state, specs, action=change["action"], analyst=change["analyst"],
                                rationale=change["rationale"], expected_version_id=current["version_id"],
                                input_name=name_changed, reissue=change["reissue"],
                            )
            elif kind != "hierarchy":
                raise ValidationError(f"evento de replay desconhecido: {kind}")
        publication = app.get_publication(wid)
        event = {**publication, "publication_policy": publication["policy"],
                 "policy": name, "sequence": sequence, "kind": kind, "batch_id": batch["batch_id"],
                 "available_at": batch["available_at"], "hierarchy_id": batch["hierarchy_id"],
                 "retroactive": batch.get("retroactive", False)}
        if "factor_variant" in event:
            selection = app.engine.get_composition_run(event["selection_run_id"])
            event["joint_search"] = selection.search_diagnostics.get("joint_search")
        events.append(event)
        if sequence and cutoff > batches[sequence - 1]["cutoff"]:
            advances += 1
            observations[cutoff] = (sequence, {n: values[cutoff] for n, values in snapshot.items()})
            closing = app.get_closing(wid, cutoff)
            event["monitoring"] = tuple({k: row[k] for k in ("output_name", "pit", "z", "signals", "persistent")}
                                        for row in closing["scores"])
            alert = any(row["persistent"] for row in closing["scores"]) or event["review_recommended"]
            if ((policy.review_every and advances % policy.review_every == 0)
                    or (policy.review_on_signal and alert)):
                reviews.append({"policy": name, "cutoff": cutoff, **_review(app, wid, policy)})
        trace_event("replay.batch.completed", completed=sequence + 1, total=len(batches),
                    month=cutoff, kind=kind, status=publication["status"])
    return events, reviews, observations


def _evaluate(draws, actual):
    metrics = dict(mean=np.nan, lower=np.nan, upper=np.nan, pit=np.nan, crps=np.nan, error=np.nan)
    if draws is None:
        return metrics
    ordered = np.sort(draws)
    lo, hi = np.quantile(ordered, [.025, .975])
    mean = draws[0] if draws.min() == draws.max() else draws.mean()
    metrics.update(mean=mean, lower=lo, upper=hi)
    if np.isfinite(actual):
        n = len(draws)
        correction = ordered @ (2 * np.arange(n) + 1 - n) / n**2
        metrics.update(crps=np.abs(draws - actual).mean() - correction, error=actual - mean,
                       pit=((draws < actual).mean() + (draws <= actual).mean()) / 2)
    return metrics


def _cells(app, wid, events, observations, trees, output, window, fiscal_end, factor_inputs, factor_rows,
           levels, performance, batches, graphs, graph_selections, start, calendar_window, root_errors):
    state = app._state(wid)
    history = {name: {} for name in (*state["series"], *state["known"])}
    next_batch = 0
    known_dates = {name: {} for name in state["known"]}
    for index, event in enumerate(events, 1):
        cutoff = event["cutoff"]
        trace_event("replay.scoring.cut.started", index=index, total=len(events), month=cutoff)
        tree = trees[event["hierarchy_id"]]
        names = [node.output_name for node in tree.nodes
                 if output is None or node.output_name == output or node.kind == "leaf"]
        if output is not None and output not in names:
            raise ValidationError("saída de replay ausente na hierarquia")
        if graphs is not None:
            names = [node.output_name for node in tree.nodes]
        forecast = None
        targets = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=state.get("issue_horizon", 24), freq="ME")
        if event["forecast_id"]:
            forecast = app.repository.get_composed_forecast(event["forecast_id"])
            graph = app._archived_outputs(state, forecast)
            if factor_inputs:
                _factor_diagnostics(forecast, event, observations, factor_inputs, factor_rows)
        else:
            variables = {n: app.engine.variable(n, sid) for n, sid in state["series"].items()}
            variables.update({n: app.engine.variable(n, 0., mode="known") for n in state["known"]})
            graph = app._build_graph(tree, variables)
        actuals = {t: app._realized_outputs(graph, forecast, observations[t][1])
                   for t in targets if t in observations}
        if calendar_window is not None and cutoff >= start:
            root = tree.root.output_name
            pairs = root_errors.setdefault(root, [])
            span = calendar_slice(targets, calendar_window)
            if forecast is not None and span is not None and all(target in actuals for target in targets[span]):
                actual = sum(actuals[target][root] for target in targets[span])
                mean = forecast.distributions[root].paths[:, span].sum(axis=1).mean()
                pairs.append((actual, mean))
        if graphs is not None and cutoff >= start:
            while next_batch <= event["sequence"]:
                for name, month, value in batches[next_batch]["rows"]:
                    history[name][month] = value
                key = "initial_vintages" if next_batch == 0 else "new_vintages"
                for row in batches[next_batch].get(key, ()):
                    dates = known_dates[row["input_name"]]
                    target = row["target"]
                    dates[target] = min(row["as_of"], dates.get(target, row["as_of"]))
                next_batch += 1
            graphs.append(_graph_cut(app.engine, tree, graph, history, forecast, event, observations,
                                     actuals, graph_selections, state["candidate_policy"]["significance_level"]))
            if forecast is None and known_dates:
                available = {name: {month for month, release in rows.items() if release <= event["available_at"]}
                             for name, rows in known_dates.items()}
                graphs[-1]["calendar_gaps"] = missing_calendar(available, cutoff, len(targets))
        modes = dict.fromkeys(state["series"], "forecast") | dict.fromkeys(state["known"], "known")
        _level_rows(forecast, event, observations, targets, modes, levels, performance)
        spans = [("point", h, h) for h in range(1, len(targets) + 1)]
        if fiscal_end is None:
            spans.append(("cumulative", *window))
        else:
            remaining = (fiscal_end - cutoff.month) % 12
            if remaining:
                spans.append(("cumulative", 1, remaining))
        depth_by_output = {node["series"]: node["depth"] for node in graphs[-1]["nodes"]
                           if "depth" in node} if graphs is not None and cutoff >= start else {}
        for name in names:
            for kind, first, last in spans:
                if output is not None and name != output and kind != "point":
                    continue
                span = targets[first - 1:last]
                complete = all(t in actuals for t in span)
                actual = sum(actuals[t][name] for t in span) if complete else np.nan
                draws = None if forecast is None else forecast.distributions[name].paths[:, first - 1:last].sum(axis=1)
                yield {"policy": event["policy"], "sequence": event["sequence"], "cutoff": cutoff,
                       "observed_sequence": observations[span[-1]][0] if complete else np.nan,
                       "hierarchy_id": event["hierarchy_id"], "available_at": event["available_at"],
                       "output": name, "kind": kind, "first_horizon": first, "horizon": last,
                       **({"depth": depth_by_output[name]} if name in depth_by_output else {}),
                       "target": span[-1], "actual": actual, "publication_status": event["status"],
                       "forecast_id": event["forecast_id"], **_evaluate(draws, actual)}


def _graph_cut(engine, tree, graph, history, forecast, event, observations, actuals, selections,
               significance_level, *, model_previews=True, screening=True, selection=None, inspection=True):
    from .replay_graph import (
        graph_snapshot, history_and_windows, screening_snapshot, selection_metrics, series_accumulations,
    )
    from .replay_inspection import inspect_models

    cutoff, selection_id = event["cutoff"], event["selection_run_id"]
    if selection is None and selection_id is not None:
        selection = engine.get_composition_run(selection_id)
    if selection is not None and selection_id not in selections:
        selections[selection_id] = selection_metrics(selection)
    root = tree.root.output_name
    observed = {name: values[cutoff] for name, values in history.items() if cutoff in values}
    return {"policy": event["policy"], "cutoff": cutoff, "selection_id": selection_id,
            "screening": screening_snapshot(graph, history, cutoff, significance_level) if screening else {},
            "aggregate": history_and_windows(graph[root], history, forecast, root),
            "accumulations": series_accumulations(graph, history, forecast, root),
            "inspection": inspect_models(engine, tree, graph, history, forecast, selection, event, observations,
                                         actuals, model_previews=model_previews) if inspection else {},
            "failure": event.get("failure"), "violations": event.get("violations", ()),
            "update": {"kind": event.get("kind"), "refit": event.get("refit", {}),
                       "signals": [row for row in event.get("monitoring", ()) if row["signals"]]},
            **graph_snapshot(tree, graph, observed)}


def _level_rows(forecast, event, observations, targets, inputs, levels, performance=None):
    metadata = forecast.metadata if forecast else {}
    factor = metadata.get("common_factor") or {}
    parts = metadata.get("factor_contributions", {})
    paths = metadata.get("factor_paths") if performance is not None else None
    baseline = metadata.get("attribution_baseline", {})
    previous = baseline
    for h, target in enumerate(targets):
        current = observations.get(target, (None, {}))[1]
        key = dict(policy=event["policy"], cutoff=event["cutoff"], target=target, horizon=h + 1)
        for name, mode in inputs.items():
            actual = current.get(name, np.nan)
            draws = (forecast.input_paths[name][:, h]
                     if forecast and h < len(forecast.targets) and name in forecast.input_paths else None)
            contribution = parts.get(name)
            levels.append({
                **key, "input": name, "mode": mode, "actual": actual, "publication_status": event["status"],
                "factor_active": contribution is not None, "loading": factor.get("loadings", {}).get(name),
                "ols_loading": factor.get("ols_loadings", {}).get(name),
                "sensitivity_multiplier": (
                    factor["variant"]["multipliers"].get(name, 1.) if factor.get("variant")
                    else factor.get("search", {}).get("multipliers", {}).get(name)
                ) if contribution else None,
                "factor_scale": ("log" if name in factor.get("policy", {}).get("log_inputs", ()) else "identity")
                if contribution else None,
                "factor_level_fallback": any(change["input"] == name and change.get("cause") == "factor_level_fallback"
                                             for change in event.get("substitutions", ())),
                "last": baseline.get(name, np.nan),
                "factor": contribution["factor"][h] if contribution else np.nan,
                "own": contribution["own"][h] if contribution else np.nan,
                **_evaluate(draws, actual),
            })
        if paths is not None and h < paths.shape[1]:
            actual = observed_factor(factor, current, previous)
            metrics = _evaluate(paths[:, h], actual)
            zero_error = abs(actual)  # Point forecast zero in frozen standardized units.
            persistence_error = abs(actual - factor["factor_values"][-1])
            performance.append({
                **key, "actual": actual, "model": factor.get("temporal_model", factor["policy"]["factor_forecast"]),
                "fallback": factor.get("temporal_fallback"), "zero_error": zero_error,
                "mae_gain_vs_zero": zero_error - abs(metrics["error"]),
                "persistence_error": persistence_error,
                "mae_gain_vs_persistence": persistence_error - abs(metrics["error"]), **metrics,
            })
        previous = current


def _factor_diagnostics(forecast, event, observations, factor_inputs, rows):
    from scipy.stats import rankdata

    factor = forecast.metadata.get("common_factor") or {}
    names = sorted(factor_inputs.intersection(forecast.selected_model_runs, forecast.input_paths))
    if len(names) < 2:
        return
    last = forecast.metadata["attribution_baseline"]
    correlation_pairs = np.triu_indices(len(names), k=1)
    for h, target in enumerate(forecast.targets):
        previous = event["cutoff"] if h == 0 else forecast.targets[h - 1]
        levels = observations.get(target, (None, {}))[1]
        prior = last if h == 0 else observations.get(previous, (None, {}))[1]
        actual = np.array([levels.get(n, np.nan) - prior.get(n, np.nan) for n in names])
        draws = np.column_stack([forecast.input_paths[n][:, h] - (
            last[n] if h == 0 else forecast.input_paths[n][:, h - 1]
        ) for n in names])
        ranked = rankdata(draws, axis=0)
        ranked -= ranked.mean(axis=0)
        norm = np.linalg.norm(ranked, axis=0)
        valid = norm > 0
        unit = np.divide(ranked, norm, out=np.zeros_like(ranked), where=valid)
        pair_valid = (valid[:, None] & valid[None, :])[correlation_pairs]
        correlations = (unit.T @ unit)[correlation_pairs][pair_valid]
        for i, name in enumerate(names):
            rows.append({
                "policy": event["policy"], "cutoff": event["cutoff"], "target": target,
                "horizon": h + 1, "input": name, "factor_active": name in factor.get("loadings", {}),
                "loading": factor.get("loadings", {}).get(name), "fallback": factor.get("fallback", {}).get(name),
                "explained_variance": factor.get("explained_variance"),
                "rho": None if "temporal_fit" in factor else factor.get("rho"),
                "actual_delta": actual[i],
                "simulated_rank_median": float(np.median(correlations)) if len(correlations) else np.nan,
                "simulated_pairs": len(correlations), **_evaluate(draws[:, i], actual[i]),
            })


def _metrics(group):
    paired = group[group.common]
    scored = group[group.error.notna()]
    covered = paired.actual.between(paired.lower, paired.upper)
    return {
        "n": len(paired), "available": int(group.actual.notna().sum()),
        "issued": int(group.forecast_id.notna().sum()), "scored": len(scored),
        "covered": int(covered.sum()), "mae": paired.error.abs().mean(),
        "covered_all": int(scored.actual.between(scored.lower, scored.upper).sum()),
        "mae_all": scored.error.abs().mean(),
        "coverage_all": scored.actual.between(scored.lower, scored.upper).mean(),
        "bias": paired.error.mean(), "crps": paired.crps.mean(), "pit_mean": paired.pit.mean(),
        "pit_lower_tail": (paired.pit < .025).mean(), "pit_upper_tail": (paired.pit > .975).mean(),
        "coverage": covered.mean(),
        "width": (paired.upper - paired.lower).mean(),
        "calibrated_coverage": paired.actual.between(paired.calibrated_lower, paired.calibrated_upper).mean(),
        "calibrated_width": (paired.calibrated_upper - paired.calibrated_lower).mean(),
        "n_calibrated": int((paired.calibration_status == "calibrated").sum()),
    }


def _summaries(publications, cells):
    dimensions = ["policy", "output", "kind", "horizon"]
    rows = [dict(zip(dimensions, key), **_metrics(group))
            for key, group in cells.groupby(dimensions)]
    summaries = []
    for (policy, output), group in cells.groupby(["policy", "output"]):
        issued = publications[publications.policy == policy]
        gaps = issued.forecast_id.isna()
        longest = int(gaps.groupby((~gaps).cumsum()).sum().max())
        point = group[group.kind == "point"]
        h1 = _metrics(point[point.horizon == 1])
        total = _metrics(group[group.kind == "cumulative"])
        long = _metrics(point[point.horizon.between(13, 24)])
        summaries.append({
            "policy": policy, "output": output, "months": len(issued), "publication_rate": 1 - gaps.mean(),
            "gaps": int(gaps.sum()), "longest_gap": longest,
            "planned_point_cells": len(point), "issued_point_cells": int(point.forecast_id.notna().sum()),
            "substitutions": int((issued.status == "published_with_alternative").sum()),
            "n_h1": h1["n"], "mae_h1": h1["mae"], "bias_h1": h1["bias"],
            "n_cumulative": total["n"], "mae_cumulative": total["mae"], "bias_cumulative": total["bias"],
            "n_long": long["n"], "coverage_13_24": long["coverage"],
            "calibrated_coverage_13_24": long["calibrated_coverage"],
        })
    return pd.DataFrame(summaries), pd.DataFrame(rows)


def replay(source, wid, *, policies, start, end, output, cumulative_window, min_calibration,
           fiscal_year_end_month=None, evaluation_end=None, calibration_lookback=None,
           calibration_allow_shrink=False, reference=None, budgets=None,
           data=None, hierarchy=None, seed=None, n_paths=None, include_graph=False, calendar_window=None):
    calendar_window = normalize_calendar_window(calendar_window)
    if (len(cumulative_window) != 2 or not all(type(h) is int for h in cumulative_window)
            or not 1 <= cumulative_window[0] <= cumulative_window[1] <= 48):
        raise ValidationError("informe uma janela inclusiva entre H1 e H48")
    if fiscal_year_end_month is not None and (type(fiscal_year_end_month) is not int
                                              or not 1 <= fiscal_year_end_month <= 12):
        raise ValidationError("fim do exercício deve ser um mês entre 1 e 12")
    if data is None and any(value is not None for value in (hierarchy, seed, n_paths)):
        raise ValidationError("hierarchy, seed e n_paths exigem data no backtest a partir de dados")
    journal = (_journal(source, wid) if data is None
               else _snapshot_journal(source, wid, data, hierarchy, seed, n_paths))
    state, batches, trees, _ = journal
    horizon = state.get("issue_horizon", 24)
    if cumulative_window[1] > horizon:
        raise ValidationError(f"a janela acumulada excede o horizonte H{horizon} do workflow")
    if policies is None:
        contract = batches[0].get("initial_config", state).get("publication_policy")
        policies = {"baseline": ReplayPolicy(
            publication_policy=PublicationPolicy(**contract) if contract is not None else None,
        )}
    if not policies or any(not isinstance(name, str) or not name.strip() or not isinstance(p, ReplayPolicy)
                           for name, p in policies.items()):
        raise ValidationError("informe políticas nomeadas")
    if reference is None:
        reference = next((name for name, policy in policies.items() if policy.disable_common_factor),
                         next(iter(policies)))
    if reference not in policies:
        raise ValidationError("referência de replay desconhecida")
    first, last = batches[0]["cutoff"], batches[-1]["cutoff"]
    start, end = _date(start, first), _date(end, last)
    if not first <= start <= end <= last:
        raise ValidationError("intervalo fora do histórico de competências do workflow")
    evaluation_end = _date(evaluation_end, end)
    if not end <= evaluation_end <= last:
        raise ValidationError("fim da avaliação fora do diário ou anterior à última emissão solicitada")
    simulated_batches = tuple(takewhile(lambda batch: batch["cutoff"] <= end, batches))
    trace_event("replay.setup", source="snapshot" if data is not None else "journal",
                initial_cutoff=first, start=start, end=end, evaluation_end=evaluation_end,
                policies=list(policies), batches_per_policy=len(simulated_batches), n_cpus=source.engine.n_cpus,
                inputs=len(state["series"]), known=len(state["known"]), horizon=horizon,
                cumulative_window=cumulative_window, calendar_window=calendar_window, include_graph=include_graph)
    if data is not None:
        trace_event("replay.input", **data.manifest())
    # Read later first realizations for scoring only. None of them reaches the simulated engine.
    future_actuals = {}
    for sequence, batch in enumerate(batches):
        target = batch["cutoff"]
        if end < target <= evaluation_end and target not in future_actuals:
            values = {name: value for name, month, value in batch["rows"] if month == target}
            if set(values) != set(state["series"]) | set(state["known"]):
                raise ValidationError("realizados incompletos no primeiro lote do mês de avaliação")
            future_actuals[target] = (sequence, values)
    events, reviews, cells, factor_rows = [], [], [], []
    levels, performance = [], []
    graphs, graph_selections = ([], {}) if include_graph else (None, None)
    initial_composition = CompositionPolicy(**batches[0].get("initial_config", state)["composition_policy"])
    factor_policies = [initial_composition.common_factor] + [
        p.common_factor or (p.composition_policy.common_factor if p.composition_policy else None)
        for p in policies.values()
    ]
    factor_inputs = {name for p in factor_policies if p for name in p.inputs}
    calendar_scores = {}
    for index, (name, policy) in enumerate(policies.items(), 1):
        with execution_fields(replay_policy=name, calendar_window=calendar_window), SQLiteRepository(":memory:") as scratch:
            trace_event("replay.policy.started", index=index, total=len(policies))
            config = replace(source.engine.config, pit_clip=journal[0]["pit_clip"])
            engine = ForecastEngine(repository=scratch, config=config, models=source.engine.models,
                                    detectors=source.engine.detectors, n_cpus=source.engine.n_cpus)
            app = MonthlyWorkflow(engine, formulas=source.formulas, trace_level=source.trace_level)
            log, decisions, observations = _simulate(app, wid, name, policy, journal, simulated_batches)
            events.extend(log)
            reviews.extend(decisions)
            editions = {event["cutoff"]: event for event in log}
            trace_event("replay.scoring.started", cuts=len(editions), include_graph=include_graph)
            before = len(cells)
            root_errors = {}
            cells.extend(_cells(app, wid, tuple(editions.values()), observations | future_actuals, trees, output,
                                cumulative_window, fiscal_year_end_month, factor_inputs, factor_rows,
                                levels, performance, batches, graphs, graph_selections, start,
                                calendar_window, root_errors))
            if calendar_window is not None:
                calendar_scores[name] = {root: cumulative_errors(pairs) for root, pairs in root_errors.items()}
            trace_event("replay.scoring.completed", cuts=len(editions), cells=len(cells) - before)
            trace_event("replay.policy.completed", completed=index, total=len(policies), reviews=len(decisions))
    events = pd.DataFrame([event for event in events if event["cutoff"] >= start])
    publications = events.drop_duplicates(["policy", "cutoff"], keep="last").reset_index(drop=True)
    columns = ["policy", "cutoff", "review_id", "incumbent", "challenger", "decision", "reason"]
    if any("joint_search" in review for review in reviews):
        columns.append("joint_search")
    reviews = pd.DataFrame([review for review in reviews if review["cutoff"] >= start], columns=columns)
    cells = pd.DataFrame(cells)
    economics = economic_comparison(cells[cells.cutoff >= start], trees, reference, budgets)
    graph_points = (cells.loc[(cells.cutoff >= start) & (cells.kind == "point")].copy()
                    if include_graph and output is not None else None)
    if output is not None:
        cells = cells[cells.output == output].reset_index(drop=True)
    cells = calibrate_intervals(cells, min_samples=min_calibration,
                                lookback=calibration_lookback, allow_shrink=calibration_allow_shrink)
    cells = cells[cells.cutoff >= start].reset_index(drop=True)
    pair = ["cutoff", "target", "kind", "output", "first_horizon", "horizon"]
    cells["common"] = cells.groupby(pair)["error"].transform("count") == len(policies)
    summary, horizons = _summaries(publications, cells)
    diagnostics = pd.DataFrame([row for row in factor_rows if row["cutoff"] >= start])
    levels = pd.DataFrame([row for row in levels if row["cutoff"] >= start])
    performance = pd.DataFrame([row for row in performance if row["cutoff"] >= start], columns=[
        "policy", "cutoff", "target", "horizon", "actual", "model", "fallback", "zero_error",
        "mae_gain_vs_zero", "persistence_error", "mae_gain_vs_persistence",
        "mean", "lower", "upper", "pit", "crps", "error",
    ])
    trace_event("replay.completed", issues=int(publications.forecast_id.notna().sum()),
                gaps=int(publications.forecast_id.isna().sum()), cells=len(cells),
                **({"calendar_window": calendar_window, "calendar_scores": calendar_scores}
                   if calendar_window is not None else {}))
    return ReplayReport(
        publications, events, reviews, cells, summary, horizons, diagnostics,
        input_levels=levels, input_comparison=input_comparison(levels, reference),
        factor_performance=performance, factor_contributions=contribution_rows(publications, levels),
        economic_comparison=economics, graphs=tuple(graphs or ()), graph_selections=graph_selections,
        graph_points=graph_points,
        policy_updates={name: {
            "refit_policy": asdict(policy.refit_policy or RefitPolicy(**(
                batches[0].get("initial_config", state).get("refit_policy") or {}
            ))),
            "review_every": policy.review_every, "review_on_signal": policy.review_on_signal,
            "approve_if_qualified": policy.approve_if_qualified,
        } for name, policy in policies.items()},
    )
