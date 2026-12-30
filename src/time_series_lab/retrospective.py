"""Read an archived edition and evaluate its specifications on older prefixes."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from .calendar_metrics import calendar_slice, cumulative_errors, normalize_calendar_window
from .calibration import calibrate_intervals
from .common_factor import mark_factor_fit, refit_selected_factor
from .composition import CompositionPolicy, CompositionRun, _spec_id, collect_leaves, compose_outputs, estimate_dependency
from .contracts import IneligibleModelError, TimeSeries, ValidationError, content_id
from .engine import ForecastEngine
from .execution_trace import event as trace_event
from .monthly_workflow import MonthlyWorkflow
from .publication import PublicationPolicy
from .replay import ReplayReport, _date, _evaluate, _graph_cut, _journal, _level_rows, _summaries
from .replay_graph import missing_calendar
from .sqlite_repository import SQLiteRepository


_LABEL = "Modelos fixos · retrospectiva"


@dataclass(frozen=True)
class _StoredOrigin:
    targets: pd.DatetimeIndex
    input_paths: dict
    paths: dict
    metadata: dict = field(default_factory=dict)


def _project(app, state, tree, histories, known, vintages, cutoff, specs, anchor, selection,
             errors, policy, n_paths, publication, factor_reference):
    repo = app.repository
    for series in histories.values():
        try:
            previous = repo.get_series(series.series_id)
        except KeyError:
            repo.add_series(series)
        else:
            repo.update_series(series, expected_revision=previous.revision)

    targets = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=state.get("issue_horizon", 24), freq="ME")
    horizon = len(targets)
    variables = {name: app.engine.variable(name, series.series_id) for name, series in histories.items()}
    for name, available in vintages.items():
        horizon = min(horizon, next((i for i, target in enumerate(targets) if target not in available), len(targets)))
        values = known[name] | {target: available[target] for target in targets if target in available}
        variables[name] = app.engine.variable(name, pd.Series(values, dtype=float).sort_index(), mode="known")
    if not horizon:
        raise IneligibleModelError("calendário conhecido indisponível em H1 neste corte")
    outputs = app._build_graph(tree, variables)
    ids = {name: node.expression_id for name, node in outputs.items()}
    if ids != dict(anchor.expression_ids):
        raise ValidationError("as fórmulas carregadas diferem da emissão de referência")
    training, factor = (refit_selected_factor(app.engine, histories, cutoff, factor_reference)
                        if factor_reference else (histories, None))
    fits = {}
    for name, spec in specs.items():
        try:
            fit = app.engine._make_run(training[name], spec)
        except IneligibleModelError as exc:
            raise IneligibleModelError(f"{name} ({spec.family}): {exc}") from exc
        fits[name] = mark_factor_fit(fit, training[name], factor or {}, name)
    window = policy.max_dependency_errors
    dependency = estimate_dependency(
        errors.tail(window) if window is not None else errors, tuple(sorted(fits)),
        mode=policy.dependency, min_paired_errors=policy.min_paired_errors, shrinkage=policy.shrinkage,
    )
    models = {name: fit.model_run_id for name, fit in fits.items()}
    run = CompositionRun(
        content_id("retrospective", (selection.composition_run_id, models, cutoff)),
        ids, models, specs, {name: fit.series_revision for name, fit in fits.items()}, {}, (),
        dependency, False, common_factor=factor,
    )
    means = {} if publication else None
    metadata = {"cutoff": cutoff.isoformat(), "hierarchy_id": anchor.metadata["hierarchy_id"],
                "attribution_baseline": {name: float(series.values[-1]) for name, series in histories.items()}}
    if publication:
        metadata["publication_policy"] = anchor.metadata["publication_policy"]
    forecast = compose_outputs(
        app.engine, outputs, model_ref=run, horizon=horizon, n_paths=n_paths, seed=state["seed"],
        scenario=None, metadata=metadata,
        persist=False, fitted_runs=fits, balanced=bool(publication and publication.balanced),
        marginal_means=means,
    )
    for fit in fits.values():
        repo.save_model_run(fit)
    # Keep the simulated paths for evaluation even if the reference publication contract flags them.
    violations = publication.check(forecast, means) if publication else ()
    return forecast, outputs, tuple(violations)


def _remember_pits(errors, previous, history, cutoff, specs, clip):
    if previous is None or previous.targets[0] != cutoff:
        return
    for name in specs:
        if cutoff not in history[name]:
            continue
        draws = previous.input_paths[name][:, 0]
        if np.ptp(draws) > 0:
            actual = history[name][cutoff]
            pit = ((draws < actual).mean() + (draws <= actual).mean()) / 2
            errors.loc[cutoff, name] = norm.ppf(np.clip(pit, clip, 1 - clip))


def _point_rows(graph, targets, forecast, observations, event, cells, realized=None):
    leaves = {name: collect_leaves({name: expr}) for name, expr in graph.items()}
    if realized is None:
        realized = {target: _partial_actuals(graph, leaves, observations[target][1])
                    for target in targets if target in observations}
    for name in graph:
        paths = forecast.paths.get(name) if forecast else None
        for h, target in enumerate(targets, 1):
            draws = paths[:, h - 1] if paths is not None and h <= paths.shape[1] else None
            actual = realized.get(target, {}).get(name, np.nan)
            cells.append(dict(policy=event["policy"], output=name, kind="point", cutoff=event["cutoff"],
                              sequence=event["sequence"],
                              actual=actual,
                              target=target, horizon=h, first_horizon=h, forecast_id=event["forecast_id"],
                              publication_status=event["status"], observed_sequence=observations.get(
                                  target, (np.nan, None),
                              )[0], **_evaluate(draws, actual)))
    return realized


def _partial_actuals(graph, leaves, row):
    eligible = {name: graph[name] for name, deps in leaves.items()
                if all(leaf.mode == "constant" or leaf.name in row for leaf in deps.values())}
    if not eligible:
        return {}
    try:
        return MonthlyWorkflow._realized_outputs(eligible, None, row)
    except ValidationError:
        # Preserve other realized outputs when a historical formula is undefined.
        result = {}
        for name, node in eligible.items():
            try:
                result.update(MonthlyWorkflow._realized_outputs({name: node}, None, row))
            except ValidationError:
                continue
        return result


def _month_number(date):
    return date.year * 12 + date.month


def evaluate_selected_models(source, wid, *, base_date, forecast_id, start, end, evaluation_end,
                             calendar_window, n_paths, historical):
    if historical not in ("auto", "archived", "refit", "published"):
        raise ValidationError("historical deve ser auto, archived, refit ou published")
    published = historical == "published"
    with source.repository.transaction():
        state, batches, _, _ = _journal(source, wid)
        anchor = source._published_forecast(state, base_date, forecast_id)
        reference = pd.Timestamp(anchor.metadata["cutoff"])
        tree = source.get_hierarchy(wid, anchor.metadata["hierarchy_id"])
        archive_graph = source._archived_outputs(state, anchor)
        if {name: node.expression_id for name, node in archive_graph.items()} != dict(anchor.expression_ids):
            raise ValidationError("as fórmulas carregadas diferem da emissão de referência")
        models = {name: source.engine.get_model_run(ref) for name, ref in anchor.selected_model_runs.items()}
        originals = {name: source.repository.get_series_revision(
            model.series_id, anchor.input_revisions[name] if published else model.series_revision,
        ) for name, model in models.items()}
        selection = source.engine.get_composition_run(anchor.metadata["selection_run_id"])
        cached = (source.repository.get_selection_backtest_paths(selection.composition_run_id)
                  if historical in ("archived", "published") or (historical == "auto" and start is not None) else None)
        editions = {pd.Timestamp(date).tz_convert(reference.tz): ref for date, ref in source.repository._sql(
            "SELECT cutoff, forecast_id FROM workflow_publications WHERE workflow_id=? ORDER BY sequence", wid,
        )} if published else {}
        batches_by_forecast = {batch["forecast_id"]: batch for batch in batches if batch["forecast_id"]}
        factor_reference = anchor.metadata.get("common_factor")
        source_batch = batches_by_forecast.get(anchor.forecast_id)
        availability = source_batch["available_at"] if source_batch else reference
        reference_history = source.get_actuals_as_of(wid, availability)

    last = _date(evaluation_end, state["cutoff"])
    start_requested = start is not None
    start, end = _date(start, reference), _date(end, reference)
    if not start <= end <= reference <= state["cutoff"] or not end <= last <= state["cutoff"]:
        raise ValidationError("exige start <= end <= corte de referência e end <= evaluation_end <= corte do workflow")
    count = n_paths if n_paths is not None else state["n_paths"]
    if type(count) is not int or count < 2:
        raise ValidationError("n_paths deve ser um inteiro >= 2")
    window = normalize_calendar_window(calendar_window)
    publication = anchor.metadata.get("publication_policy")
    contract = PublicationPolicy(**publication) if publication else None
    policy = CompositionPolicy(**state["composition_policy"])
    alpha = state["candidate_policy"]["significance_level"]
    specs = {name: model.spec for name, model in models.items()}
    archive_compatible = (cached is not None and anchor.expression_ids == selection.expression_ids
                          and (published or anchor.input_revisions == selection.input_revisions)
                          and (factor_reference or {}).get("policy") == (selection.common_factor or {}).get("policy")
                          and cached["specifications"] == {name: _spec_id(spec) for name, spec in specs.items()})
    archived = bool(archive_compatible)
    if historical == "archived" and not archive_compatible:
        raise ValidationError("trajetórias do backtest indisponíveis para esta emissão; use historical='refit'")
    if not start_requested and (archived or published):
        sources = set(cached["origins"]) if archived else set()
        start = min(sources.union(editions, (reference,)))
        if start > end:
            raise ValidationError("não há cortes arquivados até o fim solicitado")
    if archived and n_paths is not None:
        trace_event("retrospective.archived_sample", message="retrospective.archived_sample uses saved path count",
                    requested_n_paths=n_paths)
    known = state["known"]
    trace_event("retrospective.setup", reference=reference, forecast_id=anchor.forecast_id, start=start, end=end,
                evaluation_end=last, calendar_window=window, inputs=len(specs), n_paths=count)
    observations = {}
    for index, batch in enumerate(batches):
        for name, target, value in batch["rows"]:
            if target <= last and batch["cutoff"] <= last:
                available = batch["available_at"].tz_convert(reference.tz) if index else target
                observations.setdefault(target, (_month_number(available), {}))[1].setdefault(name, value)
    history = {name: {} for name in (*state["series"], *state["known"])}
    vintage_events = []
    for index, batch in enumerate(batches):
        for row in batch.get("initial_vintages" if index == 0 else "new_vintages", ()):
            available_at = row["as_of"] if index == 0 else max(row["as_of"], batch["available_at"])
            vintage_events.append((available_at, row))
    vintage_events.sort(key=lambda entry: (entry[0], entry[1]["as_of"]))
    vintage_positions = iter(vintage_events)
    next_vintage = next(vintage_positions, None)
    vintages = {name: {} for name in known}
    # Anchor-only export uses the fitted states and paths that were already persisted.
    first_common = max(series.timestamps[0] for series in originals.values())
    first = (min(start, first_common)
             if not archived and start < reference and policy.dependency == "residual_copula" else start)
    historical_end = min(end, reference - pd.offsets.MonthEnd())
    if published or archived:
        stored_cuts = set(cached["origins"]) if archived else set()
        cuts = sorted(cutoff for cutoff in stored_cuts.union(editions) if start <= cutoff <= historical_end)
    else:
        cuts = list(pd.date_range(first, historical_end, freq="ME"))
    if end == reference:
        cuts.append(reference)
    if not cuts:
        raise ValidationError("não há cortes arquivados no intervalo solicitado")
    graphs, selections, cells, levels, events = [], {}, [], [], []
    if archived:
        selection_history = reference_history | {
            name: pd.Series(series.values, index=series.timestamps) for name, series in originals.items()
        }
        if published:
            for name, revision in selection.input_revisions.items():
                series = source.repository.get_series_revision(originals[name].series_id, revision)
                selection_history[name] = pd.Series(series.values, index=series.timestamps)
    errors = pd.DataFrame(columns=sorted(specs), dtype=float)
    previous = None
    reference_run = selection.composition_run_id
    next_batch = 1
    for name, target, value in batches[0]["rows"]:
        history[name][target] = value
    with SQLiteRepository(":memory:") as repo:
        engine = ForecastEngine(repository=repo, config=replace(source.engine.config, pit_clip=state["pit_clip"]),
                                models=source.engine.models, detectors=source.engine.detectors)
        app = MonthlyWorkflow(engine, formulas=source.formulas, trace_level=source.trace_level)
        revision_base = max(item.revision for item in originals.values())
        for seq, cutoff in enumerate(cuts, 1):
            trace_event("retrospective.cut.started", month=cutoff, index=seq, total=len(cuts))
            while next_batch < len(batches) and batches[next_batch]["available_at"] <= cutoff:
                for name, target, value in batches[next_batch]["rows"]:
                    history[name][target] = value
                next_batch += 1
            while next_vintage is not None and next_vintage[0] <= cutoff:
                _, row = next_vintage
                entries = vintages[row["input_name"]]
                target, as_of = row["target"], row["as_of"]
                if target not in entries or entries[target][0] <= as_of:
                    entries[target] = as_of, row["value"]
                next_vintage = next(vintage_positions, None)
            prefix = {name: {target: value for target, value in values.items() if target <= cutoff}
                      for name, values in history.items()}
            if not archived and not published:
                _remember_pits(errors, previous, prefix, cutoff, specs, engine.config.pit_clip)
            failure, violations = None, ()
            graph, cut_tree, cut_selection, forecast = archive_graph, tree, selection, None
            score_observations, archived_actuals = observations, None
            is_edition = cutoff == reference or cutoff in editions
            if is_edition:
                forecast = anchor if cutoff == reference else source.engine.get_composed_forecast(editions[cutoff])
                if cutoff != reference:
                    graph = source._archived_outputs(state, forecast)
                    cut_tree = source.get_hierarchy(wid, forecast.metadata["hierarchy_id"])
                    cut_selection = source.engine.get_composition_run(forecast.metadata["selection_run_id"])
                cut_batch = batches_by_forecast.get(forecast.forecast_id)
                cut_history = (reference_history if cutoff == reference else
                               source.get_actuals_as_of(wid, cut_batch["available_at"] if cut_batch else cutoff))
                prefix = {name: cut_history[name].loc[:cutoff].to_dict() for name in history}
                for name, series in (originals.items() if cutoff == reference else (
                    (name, source.repository.get_series_revision(state["series"][name], revision))
                    for name, revision in forecast.input_revisions.items() if name in state["series"]
                )):
                    prefix[name] = dict(zip(series.timestamps, series.values, strict=True))
            elif archived:
                prefix = {name: series.loc[:cutoff].to_dict() for name, series in selection_history.items()}
                item = cached["origins"][cutoff]
                forecast = _StoredOrigin(item["targets"], item["input_paths"], item["output_paths"])
                score_observations = {
                    target: (_month_number(target), {name: values[i] for name, values in item["actual_inputs"].items()})
                    for i, target in enumerate(item["targets"]) if target <= last
                }
                archived_actuals = {target: {name: values[i] for name, values in item["actual_outputs"].items()}
                                    for i, target in enumerate(item["targets"]) if target <= last}
                fallbacks = {name: family for name, family in item["fallback_inputs"].items() if family}
                if fallbacks:
                    failure = "Alternativas usadas nesta origem: " + ", ".join(
                        f"{name} ({family})" for name, family in fallbacks.items()
                    )
            else:
                try:
                    histories = {}
                    for name, original in originals.items():
                        if cutoff not in prefix[name]:
                            raise IneligibleModelError(f"{name}: sem realizado no corte")
                        series = pd.Series(prefix[name], dtype=float).sort_index()
                        histories[name] = TimeSeries(
                            original.series_id, series.index, series.to_numpy(), "ME", original.metadata,
                            revision=revision_base + seq,
                        )
                    forecast, graph, violations = _project(
                        app, state, tree, histories, {name: prefix[name] for name in known},
                        {name: {target: value for target, (_, value) in entries.items()}
                         for name, entries in vintages.items()},
                        cutoff, specs, anchor, selection, errors, policy, count, contract, factor_reference,
                    )
                except IneligibleModelError as exc:
                    failure = str(exc)
            previous = forecast
            trace_event("retrospective.cut.completed", month=cutoff, completed=seq, total=len(cuts),
                        available=forecast is not None, failure=failure)
            if cutoff < start:
                continue
            kind = ("reference" if cutoff == reference else "publication" if is_edition else
                    "archived_backtest" if archived else "refit")
            event = dict(policy=_LABEL, cutoff=cutoff, sequence=_month_number(cutoff), kind=kind,
                         seed=state["seed"], selection_run_id=cut_selection.composition_run_id,
                         forecast_id=(forecast.forecast_id if is_edition else
                                      content_id("selection_origin", (reference_run, cutoff))
                                      if archived else forecast.forecast_id if forecast else None),
                         status="published" if is_edition else "evaluated" if forecast else "unavailable",
                         failure=failure, violations=violations)
            if published and is_edition:
                closing = source.get_closing(wid, cutoff)
                publication_receipt = cut_batch.get("publication", {}) if cut_batch else {}
                event.update(refit=publication_receipt.get("refit", {}), monitoring=closing["scores"] if closing else (),
                             review_recommended=closing["review_recommended"] if closing else False)
            events.append(event)
            targets = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=state.get("issue_horizon", 24), freq="ME")
            if published and archived_actuals is not None:
                # Keep the original selection pairs. New closes supply actuals only,
                # never additional trajectories beyond the archived horizon.
                leaves = {name: collect_leaves({name: expr}) for name, expr in graph.items()}
                for target in targets[len(forecast.targets):]:
                    if target in observations:
                        score_observations[target] = observations[target]
                        archived_actuals[target] = _partial_actuals(graph, leaves, observations[target][1])
            actuals = _point_rows(graph, targets, forecast, score_observations, event, cells, archived_actuals)
            _level_rows(forecast, event, score_observations, targets,
                        dict.fromkeys(specs, "forecast") | dict.fromkeys(known, "known"), levels)
            graphs.append(_graph_cut(
                source.engine if is_edition else engine,
                cut_tree, graph, prefix, forecast, event, observations, actuals, selections, alpha,
                model_previews=False, screening=cutoff == reference, selection=cut_selection,
                inspection=is_edition or not archived,
            ))
            if not is_edition and not archived and (forecast is None or len(forecast.targets) < len(targets)):
                graphs[-1]["calendar_gaps"] = missing_calendar(vintages, cutoff, len(targets))
            if published and is_edition:
                graphs[-1]["update"]["review_recommended"] = event["review_recommended"]
                graphs[-1]["update"]["monitoring"] = [
                    {key: score.get(key) for key in ("output_name", "innovation", "z", "signals", "persistent")}
                    for score in event["monitoring"]
                ]
                graphs[-1]["selection_cutoff"] = max(
                    source.engine.get_model_run(ref).cutoff for ref in cut_selection.selected_model_runs.values()
                )
            if window is not None:
                span = calendar_slice(targets, window)
                if span is not None:
                    for name in graph:
                        actual = [actuals.get(target, {}).get(name, np.nan) for target in targets[span]]
                        paths = forecast.paths.get(name) if forecast else None
                        draws = paths[:, span].sum(axis=1) if paths is not None and span.stop <= paths.shape[1] else None
                        cells.append(dict(
                            policy=_LABEL, output=name, kind="cumulative", cutoff=cutoff,
                            target=targets[span.stop - 1], horizon=span.stop, first_horizon=span.start + 1,
                            sequence=event["sequence"],
                            observed_sequence=(max(score_observations[target][0] for target in targets[span])
                                               if np.isfinite(actual).all() else np.nan),
                            publication_status=event["status"], forecast_id=event["forecast_id"],
                            actual=sum(actual),
                            **_evaluate(draws, sum(actual)),
                        ))
    events = pd.DataFrame(events)
    cells = calibrate_intervals(pd.DataFrame(cells), min_samples=20)
    cells["common"] = cells.error.notna()
    for graph in graphs:
        graph["reference"] = graph["cutoff"] == reference
    depths = {node["series"]: node["depth"] for node in graphs[-1]["nodes"] if "depth" in node}
    cells["depth"] = cells.output.map(depths)
    summary, horizons = _summaries(events, cells)
    if window is not None:
        for index, row in summary.iterrows():
            scored = cells[(cells.output == row.output) & (cells.kind == "cumulative") & cells.common]
            for key, value in cumulative_errors(zip(scored.actual, scored["mean"], strict=True)).items():
                summary.loc[index, key] = value
    return ReplayReport(events, events, pd.DataFrame(), cells, summary, horizons,
                        input_levels=pd.DataFrame(levels), graphs=tuple(graphs), graph_selections=selections,
                        reference_cutoff=reference, calendar_window=window,
                        closing_cutoff=state["cutoff"] if published else None,
                        closing_failure=(state.get("publication", {}).get("failure")
                                         if published and state["cutoff"] != reference else None),
                        historical_source="published" if published else
                        "archived" if archived else "refit" if start < reference else None)
