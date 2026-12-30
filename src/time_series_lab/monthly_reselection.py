"""Independent monthly selections with content-addressed, durable cut results."""

from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from .calendar_metrics import calendar_slice, cumulative_errors, normalize_calendar_window
from .calibration import calibrate_intervals
from .candidate_policy import CandidatePolicy
from .composition import CompositionPolicy, ForecastVariable, _UnavailableVintage, collect_leaves
from .contracts import BacktestConfig, IneligibleModelError, TimeSeries, ValidationError, content_id
from .engine import ForecastEngine
from .execution_trace import event
from .monthly_workflow import KnownVintage, MonthlyWorkflow, _validate_issue_horizon
from .publication import PublicationPolicy
from .replay import ReplayReport, _date, _evaluate, _graph_cut, _journal, _level_rows, _summaries
from .replay_graph import missing_calendar
from .retrospective import _month_number, _partial_actuals
from .sqlite_repository import SQLiteRepository


_LABEL = "Seleção antes de cada emissão"
# Increment when changing the information set, cut computation or cut artifact.
_CUT_VERSION = 2


def _vintage_key(vintage):
    return vintage.input_name, vintage.target, vintage.as_of


def _versions(models):
    versions = {}
    for package in ("time-series-lab", "numpy", "pandas", "scipy", "statsmodels"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "checkout"
    return versions | {"adapters": {
        family: (type(models.get(family)).__module__, type(models.get(family)).__qualname__, models.get(family).version)
        for family in models.families
    }, "analysis": _CUT_VERSION}


def _apply_rows(snapshot, batch):
    for name, target, value in batch["rows"]:
        snapshot[name][target] = value


def _information_sets(state, batches, cuts, history_mode, horizon=24):
    names = (*state["series"], *state["known"])
    observed, current = ({name: {} for name in names} for _ in range(2))
    for batch in batches:
        _apply_rows(current, batch)
    _apply_rows(observed, batches[0])
    hierarchy = batches[0]["hierarchy_id"]
    pending = iter(batches[1:])
    batch = next(pending, None)
    vintages = []
    for index, item in enumerate(batches):
        key = "initial_vintages" if index == 0 else "new_vintages"
        for row in item.get(key, ()):
            release = row["as_of"] if index == 0 else max(row["as_of"], item["available_at"])
            vintage = KnownVintage(**(row | {"as_of": release}))
            vintages.append((release, vintage))
    vintages.sort(key=lambda item: item[0])
    next_vintage = 0
    training = observed if history_mode == "as_of" else current
    for cutoff in cuts:
        while batch is not None and batch["available_at"] <= cutoff:
            _apply_rows(observed, batch)
            hierarchy = batch["hierarchy_id"]
            batch = next(pending, None)
        while next_vintage < len(vintages) and vintages[next_vintage][0] <= cutoff:
            next_vintage += 1
        limit = cutoff + pd.offsets.MonthEnd(horizon)
        available = {_vintage_key(row): row for _, row in vintages[:next_vintage] if row.target <= limit}
        prefix = {name: {target: value for target, value in values.items() if target <= cutoff}
                  for name, values in training.items()}
        yield hierarchy, prefix, tuple(available[key] for key in sorted(available))


def _inputs_graph(app, state, tree):
    variables = {name: ForecastVariable.leaf(name, mode="forecast", source=sid)
                 for name, sid in state["series"].items()}
    variables.update({name: app.engine.variable(name, 0., mode="known") for name in state["known"]})
    return app._build_graph(tree, variables)


def _compute_cut(source, wid, state, tree, hierarchy_id, prefix, known_vintages, graph, options, cutoff):
    histories = {}
    missing = [name for name, values in prefix.items() if cutoff not in values]
    selection = forecast = receipt = None
    failure = None
    with SQLiteRepository(":memory:") as scratch:
        engine = ForecastEngine(repository=scratch, config=options["engine_config"],
                                models=source.engine.models, detectors=source.engine.detectors,
                                n_cpus=source.engine.n_cpus)
        app = MonthlyWorkflow(engine, formulas=source.formulas, trace_level=source.trace_level)
        try:
            if missing:
                raise IneligibleModelError("sem realizado no corte para " + ", ".join(sorted(missing)))
            try:
                app._calendar(app._merge_vintages({name: {} for name in state["known"]}, known_vintages),
                              cutoff, cutoff, options["start"]["issue_horizon"])
            except ValidationError as exc:
                raise IneligibleModelError(str(exc)) from exc
            for name, sid in state["series"].items():
                series = pd.Series(prefix[name], dtype=float).sort_index()
                histories[name] = TimeSeries.from_pandas(sid, series, frequency="ME", metadata=options["metadata"][sid])
            past = {name: pd.Series(prefix[name], dtype=float).sort_index() for name in state["known"]}
            forecast = app.start_workflow(
                wid, tree, histories, known_actuals=past, vintages=known_vintages, **options["start"],
            )
            receipt = app.get_publication(wid)
            selection = engine.get_composition_run(receipt["selection_run_id"])
            if forecast is not None:
                graph = app._archived_outputs(app._state(wid), forecast)
            else:
                failure = receipt["failure"]
        except (IneligibleModelError, _UnavailableVintage) as exc:
            failure = str(exc)
        status = receipt["status"] if receipt is not None else "not_published"
        edition = dict(policy=_LABEL, cutoff=cutoff, sequence=_month_number(cutoff), kind="reselection",
                       hierarchy_id=hierarchy_id, seed=options["start"]["seed"],
                       forecast_id=forecast.forecast_id if forecast is not None else None,
                       selection_run_id=selection.composition_run_id if selection is not None else None,
                       status=status, failure=failure, violations=receipt["violations"] if receipt else ())
        selections = {}
        snapshot = _graph_cut(
            engine, tree, graph, prefix, forecast, edition, {}, {}, selections,
            options["start"]["candidate_policy"].significance_level,
            model_previews=False, screening=not missing, selection=selection,
        )
        if forecast is None:
            available = {name: set() for name in state["known"]}
            for row in known_vintages:
                if row.as_of <= cutoff:
                    available[row.input_name].add(row.target)
            snapshot["calendar_gaps"] = missing_calendar(available, cutoff, options["start"]["issue_horizon"])
        selected_specs = {name: repr(spec) for name, spec in selection.selected_specs.items()} if selection else {}
        effective_specs = ({name: engine.get_model_run(ref).spec for name, ref in forecast.selected_model_runs.items()}
                           if forecast else {})
        edition.update(selected_models=selected_specs,
                       emitted_models={name: repr(spec) for name, spec in effective_specs.items()},
                       attempts=receipt["attempts"] if receipt else ())
        return dict(event=edition, forecast=forecast, graph=snapshot, selections=selections,
                    selection=selection, emitted_specs=effective_specs)


def _realizations(batches, last, start):
    values = {}
    disclosed = {}
    for index, batch in enumerate(batches):
        for name, target, value in batch["rows"]:
            if start < target <= last:
                values.setdefault(target, {})[name] = value
                available = batch["available_at"].tz_convert(target.tz) if index else target
                disclosed[target, name] = _month_number(max(target, available))
    return {target: (max(disclosed[target, name] for name in row), row) for target, row in values.items()}


def _score_cut(artifact, score_data, window, cells, levels):
    cut = artifact["event"]
    forecast = artifact["forecast"]
    snapshot = artifact["graph"]
    outputs = score_data["outputs"][cut["hierarchy_id"]]
    observations = score_data["inputs"]
    horizon = score_data.get("horizon", 24)  # Older analyses contain 24 targets.
    targets = pd.date_range(cut["cutoff"] + pd.offsets.MonthEnd(), periods=horizon, freq="ME")
    _level_rows(forecast, cut, observations, targets, score_data["modes"], levels)
    span = calendar_slice(targets, window) if window is not None else None
    cumulative = [("cumulative", span.start, span.stop)] if span is not None else []
    spans = [("point", h, h + 1) for h in range(horizon)] + cumulative
    for node in snapshot["nodes"]:
        if "depth" not in node:
            continue
        name = node["name"]
        for kind, first, last in spans:
            dates = targets[first:last]
            values = [outputs.get(target, {}).get(name, np.nan) for target in dates]
            observed = bool(np.isfinite(values).all())
            actual = sum(values) if observed else np.nan
            draws = (forecast.distributions[name].paths[:, first:last].sum(axis=1)
                     if forecast is not None else None)
            cells.append({
                **{field: cut[field] for field in ("policy", "cutoff", "sequence", "hierarchy_id", "forecast_id")},
                "output": name, "depth": node["depth"], "kind": kind, "target": dates[-1],
                "horizon": last, "first_horizon": first + 1, "publication_status": cut["status"],
                "observed_sequence": max(observations[date][0] for date in dates) if observed else np.nan,
                "actual": actual, **_evaluate(draws, actual),
            })


def load_monthly_reselection(repository, wid, analysis_id, calendar_window=None, *, computed_cuts=0):
    parent, score_data, ids = repository.get_monthly_analysis(wid, analysis_id)
    window = normalize_calendar_window(calendar_window) or score_data["calendar_window"]
    cells, levels, events, graphs, selections = [], [], [], [], {}
    for cut_id in ids:
        artifact = repository.get_monthly_analysis_cut(cut_id)
        _score_cut(artifact, score_data, window, cells, levels)
        events.append(artifact["event"] | {"analysis_cut_id": cut_id})
        graphs.append(artifact["graph"])
        selections.update(artifact["selections"])
    events = pd.DataFrame(events)
    cells = calibrate_intervals(pd.DataFrame(cells))
    cells["common"] = cells.error.notna()
    summary, horizons = _summaries(events, cells)
    accumulated = cells[(cells.kind == "cumulative") & cells.common]
    metrics = {name: cumulative_errors(zip(group.actual, group["mean"], strict=True))
               for name, group in accumulated.groupby("output")}
    for index, name in summary.output.items():
        for key, value in metrics.get(name, cumulative_errors(())).items():
            summary.loc[index, key] = value
    return ReplayReport(
        events, events, pd.DataFrame(), cells, summary, horizons, input_levels=pd.DataFrame(levels),
        graphs=tuple(graphs), graph_selections=selections, calendar_window=window,
        analysis_id=analysis_id, parent_analysis_id=parent, computed_cuts=computed_cuts,
        reused_cuts=len(ids) - computed_cuts, history_mode=score_data["history_mode"],
    )


def run_monthly_reselection(source, wid, *, start, end, evaluation_end, calendar_window, history_mode, n_paths,
                            backtest, candidate_policy, composition_policy, input_policies, horizon=48):
    _validate_issue_horizon(horizon)
    if history_mode not in ("as_of", "revised"):
        raise ValidationError("history_mode deve ser as_of ou revised")
    state, batches, trees, metadata = _journal(source, wid)
    start, end = _date(start, state["cutoff"]), _date(end, state["cutoff"])
    last = _date(evaluation_end, state["cutoff"])
    if not start <= end <= last <= state["cutoff"]:
        raise ValidationError("exige start <= end <= evaluation_end <= corte do workflow")
    window = normalize_calendar_window(calendar_window)
    count = state["n_paths"] if n_paths is None else n_paths
    if type(count) is not int or count < 2:
        raise ValidationError("n_paths deve ser um inteiro >= 2")
    config = batches[0].get("initial_config", state)
    contract = config.get("publication_policy")
    start_options = dict(
        backtest=backtest or BacktestConfig(**config["backtest"]),
        candidate_policy=candidate_policy or CandidatePolicy(**config["candidate_policy"]),
        composition_policy=replace(composition_policy or CompositionPolicy(**config["composition_policy"]),
                                   store_backtest_paths=False),
        input_policies=config.get("input_policies") if input_policies is None else dict(input_policies),
        publication_policy=PublicationPolicy(**contract) if contract is not None else None,
        seed=config["seed"], n_paths=count, issue_horizon=horizon,
    )
    engine_config = replace(source.engine.config, pit_clip=state["pit_clip"])
    launch = {"start": start_options, "engine_config": engine_config, "metadata": metadata}
    repo = source.repository
    token = content_id("monthly_options", (launch, _versions(source.engine.models)))
    cuts = pd.date_range(start, end, freq="ME")
    event("monthly_reselection.setup", start=start, end=end, evaluation_end=last, calendar_window=window,
          history_mode=history_mode, horizon=horizon, cuts=len(cuts), n_paths=count, n_cpus=source.engine.n_cpus)
    inputs = _realizations(batches, min(last, end + pd.offsets.MonthEnd(horizon)), start)
    outputs, cut_ids = {}, []
    computed = 0
    graph_cache = {}
    for index, (cutoff, (hierarchy_id, prefix, vintages)) in enumerate(
        zip(cuts, _information_sets(state, batches, cuts, history_mode, horizon), strict=True), 1,
    ):
        tree = trees[hierarchy_id]
        if hierarchy_id not in graph_cache:
            graph = _inputs_graph(source, state, tree)
            graph_cache[hierarchy_id] = graph
            leaves = {name: collect_leaves({name: expr}) for name, expr in graph.items()}
            outputs[hierarchy_id] = {target: _partial_actuals(graph, leaves, row)
                                     for target, (_, row) in inputs.items()}
        graph = graph_cache[hierarchy_id]
        expression_ids = {name: node.expression_id for name, node in graph.items()}
        cut_id = content_id("monthly_cut", (
            wid, cutoff, token, hierarchy_id, expression_ids, prefix,
            [asdict(row) for row in vintages],
        ))
        event("monthly_reselection.cut.started", month=cutoff, index=index, total=len(cuts), cut_id=cut_id)
        reused = repo.has_monthly_analysis_cut(cut_id)
        if not reused:
            artifact = _compute_cut(source, wid, state, tree, hierarchy_id, prefix, vintages, graph,
                                    launch, cutoff)
            repo.save_monthly_analysis_cut(wid, cut_id, cutoff, artifact)
            computed += 1
        event("monthly_reselection.cut.completed", month=cutoff, completed=index, total=len(cuts), cut_id=cut_id,
              reused=reused, **({} if reused else {"status": artifact["event"]["status"]}))
        cut_ids.append(cut_id)

    scope = content_id("monthly_scope", (start, end, history_mode, token))
    modes = dict.fromkeys(state["series"], "forecast") | dict.fromkeys(state["known"], "known")
    # User-facing actuals can be revised without changing any model or forecast.
    score_data = dict(inputs=inputs, outputs=outputs, modes=modes, history_mode=history_mode, evaluation_end=last,
                      calendar_window=window, horizon=horizon)
    analysis_id = content_id("monthly_analysis", (wid, scope, cut_ids, score_data))
    repo.save_monthly_analysis(wid, analysis_id, scope, cut_ids, score_data)
    event("monthly_reselection.completed", analysis_id=analysis_id, computed_cuts=computed,
          reused_cuts=len(cuts) - computed)
    return load_monthly_reselection(repo, wid, analysis_id, computed_cuts=computed)
