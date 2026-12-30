"""Cut-specific eligibility and PIT evidence for the monthly workflow."""

from dataclasses import replace

from .adapters import adapter_for
from .composition import (
    operational_policy, _aggregate_univariate, _forecast_histories, _origin_seed, _pit_frame, _spec_id,
    _univariate_records, collect_leaves, estimate_dependency, train_expression,
)
from .common_factor import mark_factor_fit
from .configured_models import effective_fallback
from .contracts import BacktestConfig, EmpiricalLevelSpec, IneligibleModelError, LocalLevelSpec, content_id
from .selection_config import ConfiguredSpec


class OperationalFitError(IneligibleModelError):
    def __init__(self, rejections):
        self.rejections = tuple(rejections)
        super().__init__(" | ".join(f"{r['input']} ({r['family']}): {r['reason']}" for r in rejections))


def fit_for_issue(engine, series, name, spec, seed, fits, factor=None, fit_builder=None, horizon=24):
    key = (name, _spec_id(spec))
    if key not in fits:
        try:
            fit = (fit_builder(name, series, spec) if fit_builder is not None
                   else engine._make_run(series, spec))
            # Match composition's seed and horizon for eligibility checks on stochastic adapters.
            stream = _origin_seed(seed, series.cutoff, "publication", name)
            adapter_for(engine.models, spec).forecast(fit, horizon, seed=stream)
        except IneligibleModelError as error:
            fits[key] = str(error)
        else:
            fits[key] = engine._save_fit(mark_factor_fit(fit, series, factor or {}, name))
    result = fits[key]
    if isinstance(result, str):
        raise IneligibleModelError(result)
    return result


def resolve_fit(engine, series, name, preferred, seed, fits, rejections, declaration=None, factor=None,
                fit_builder=None, horizon=24):
    try:
        return fit_for_issue(engine, series, name, preferred, seed, fits, factor, fit_builder, horizon)
    except IneligibleModelError as error:
        fallback = effective_fallback(engine, series, preferred)
        entry = {"input": name, "series_id": series.series_id, "cutoff": series.cutoff,
                 "origin": len(series.values), "family": preferred.family, "reason": str(error), "fallback": None}
        rejections.append(entry)
        candidates = declaration.specifications() if declaration else ()
        if declaration and declaration.support != "real":
            # A selection-time replacement may already have a simpler fitted spec.
            # Keep the declared predictive support for any emergency baseline.
            fallback = ConfiguredSpec(getattr(fallback, "model", fallback), support=declaration.support)
        for spec in dict.fromkeys((*candidates, fallback)):
            if spec == preferred or spec.family not in engine.models.families:
                continue
            try:
                replacement = fit_for_issue(engine, series, name, spec, seed, fits, factor, fit_builder, horizon)
            except IneligibleModelError as failure:
                entry.setdefault("fallback_rejections", []).append({"family": spec.family, "reason": str(failure)})
            else:
                entry["fallback"] = spec.family
                return replacement
        return None


def refit_dependency(engine, leaves, specs, config, policy, cache):
    """Re-estimate dependence on observed H1 PITs of the effective specification."""
    names = tuple(sorted(specs))
    calendar, histories = _forecast_histories(engine, [leaves[name] for name in names])
    origins = range(config.initial_train_size, len(calendar), config.step)
    records = {}
    for name in names:
        spec = specs[name]
        key = (name, _spec_id(spec))
        if key not in cache:
            rows, _ = _univariate_records(
                engine, histories[name], (spec,), config, calendar=calendar, origins=origins,
                n_paths=2, rejections=[], name=name, validate_full_horizon=True, pit_only=True,
            )
            cache[key] = rows
        records[name] = cache[key]
    errors = _pit_frame(names, specs, records)
    if policy.max_dependency_errors is not None:
        errors = errors.tail(policy.max_dependency_errors)
    return estimate_dependency(errors, names, mode=policy.dependency,
                               min_paired_errors=policy.min_paired_errors, shrinkage=policy.shrinkage)


def next_substitute(alternatives, base, tried, failures, dependencies, resolved, *, failed_outputs):
    """Keep unaffected inputs and exclude combinations repeating a failed marginal."""
    viable = []
    affected = set(failures).union(*dependencies)
    if any(not group for group, _ in failed_outputs):
        return None
    for row in alternatives:
        specs = {name: resolved.get((name, spec), spec) for name, spec in row["specs"].items()}
        if content_id("combination", specs) in tried:
            continue
        if any(specs[name] in seen for name, seen in failures.items()):
            continue
        changes = {name for name in base if specs[name] != base[name]}
        if not changes or row["combination_id"] in tried or (affected and not changes.intersection(affected)):
            continue
        repeats = sum(all(specs[name] == rejected[name] for name in group)
                      for group, rejected in failed_outputs)
        viable.append((repeats, len(changes - affected) if affected else 0, len(changes),
                       row["crps"], row["combination_id"], row))
    return min(viable)[-1] if viable else None


def local_substitutes(engine, history, base, declarations, candidate_policy, alternatives, failures, dependencies, limit):
    """Propose a bounded set of cut-specific combinations before paired validation."""
    from .diagnostics import characterize_series

    affected = set(failures).union(*dependencies)
    options = {}
    for name in sorted(affected):
        series = history[name]
        if name in declarations:
            proposals = declarations[name].specifications()
        elif candidate_policy.exhaustive:
            proposals = candidate_policy.catalog_plan(
                series.series_id, engine.models.families, series_kind=str(series.metadata.get("series_kind", "level")),
            ).candidates
        else:
            proposals = candidate_policy.propose(
                characterize_series(series), series_kind=str(series.metadata.get("series_kind", "level")),
                available_families=engine.models.families,
            ).candidates
        archived = (row["specs"][name] for row in alternatives)
        options[name] = list(dict.fromkeys(
            spec for spec in (*archived, *proposals)
            if spec != base[name] and spec not in failures.get(name, ()) and spec.family in engine.models.families
        ))[:limit]
    # Change all failing marginals together when necessary. For output-only violations
    # also try individual changes among the forecast inputs used by the affected nodes.
    required = {name for name in failures if base[name] in failures[name]}
    if any(not options[name] for name in required):
        return ()
    preferred = {name: options[name][0] for name in sorted(required)}
    proposals = [preferred]
    for name, choices in options.items():
        proposals.extend({**preferred, name: spec} for spec in choices)
    result = {}
    for changes in proposals:
        if changes:
            specs = base | changes
            key = content_id("combination", specs)
            result[key] = {"specs": specs, "combination_id": key, "crps": float("inf"), "local": True}
    return tuple(result.values())


def qualify_local(engine, outputs, state, effective, reference, root, publication):
    config = BacktestConfig(**state["backtest"])
    policy = replace(operational_policy(state), coverage_range=None)
    # This run provides validation evidence. The operational refit supplies current models and PITs.
    scored = train_expression(engine, outputs, backtest=config, fixed_specs=effective,
                              compare_specs=reference, policy=policy, candidate_policy=None, promote_as=None)
    scores = {row["combination_id"]: row for row in scored.scores}
    selected = scores.get(content_id("combination", effective))
    baseline = scores.get(content_id("combination", reference))
    metrics = selected["by_output"].get(root) if selected else None
    n = metrics["by_horizon"][1]["n"] if metrics else 0
    result = {"comparison_run_id": scored.composition_run_id, "origins_h1": n,
              "coverage": metrics["coverage"] if metrics else None,
              "crps": selected["aggregate_normalized_crps"] if selected else None,
              "reference_crps": baseline["aggregate_normalized_crps"] if baseline else None}
    result["qualified"] = bool(metrics and baseline and n >= publication.min_origins
                               and metrics["coverage"] >= publication.min_coverage
                               and result["crps"] <= publication.max_relative_crps * result["reference_crps"])
    return result


def qualify_factor_levels(engine, outputs, state, reference, names, root, publication):
    """Refit just the offending inputs on levels. Keep their observations in the PCA panel."""
    config = BacktestConfig(**state["backtest"])
    policy = replace(operational_policy(state), coverage_range=None,
                     store_backtest_rows=True)
    factor = policy.common_factor
    direct = replace(factor, level_inputs=tuple(set(factor.level_inputs).union(names)))
    calendar, histories = _forecast_histories(
        engine, [leaf for leaf in collect_leaves(outputs).values() if leaf.mode == "forecast"],
    )
    origins = range(config.initial_train_size, len(calendar), config.step)
    effective = dict(reference)
    for name in names:
        declaration = state.get("input_policies", {}).get(name)
        candidates = declaration.specifications() if declaration else (
            reference[name], LocalLevelSpec(), EmpiricalLevelSpec(),
        )
        candidates = tuple(dict.fromkeys(s for s in candidates if s.family in engine.models.families))
        records, _ = _univariate_records(
            engine, histories[name], candidates, config, calendar=calendar, origins=origins,
            n_paths=policy.n_backtest_paths, rejections=[], name=name,
            validate_full_horizon=True, allow_fallback=False,
        )
        ranked = []
        for spec in candidates:
            rows = records.get(_spec_id(spec), ())
            if len(rows) < publication.min_origins:
                continue
            try:
                fit = engine._make_run(histories[name], spec)
                dist = adapter_for(engine.models, spec).forecast(fit, state.get("issue_horizon", 24), seed=state["seed"])
            except IneligibleModelError:
                continue
            rule = publication.inputs[name]
            if ((dist.mean < rule.get("mean_min", -float("inf"))).any()
                    or (dist.mean > rule.get("mean_max", float("inf"))).any()):
                continue
            ranked.append((_aggregate_univariate(rows)["crps"], _spec_id(spec), spec))
        if not ranked:
            raise IneligibleModelError(f"{name}: sem modelo em nível com evidência e média admissível")
        effective[name] = min(ranked)[2]

    def score(specs, decomposition):
        run = train_expression(engine, outputs, backtest=config, fixed_specs=specs, compare_specs=specs,
                               policy=replace(policy, common_factor=decomposition),
                               candidate_policy=None, promote_as=None)
        if not run.causal or run.rejections or not run.metrics or len(run.scores) != 1:
            raise IneligibleModelError("comparação em nível exige ajustes causais sem substituições")
        cells = {(r["output"], r["origin"], r["target"]) for r in run.backtest_rows if r["kind"] == "point"}
        return run, cells

    baseline, control_cells = score(reference, factor)
    run, cells = score(effective, direct)
    if cells != control_cells:
        raise IneligibleModelError("pares de origem e alvo diferentes na comparação em nível")
    metrics = run.scores[0]["by_output"].get(root)
    n = metrics["by_horizon"][1]["n"] if metrics else 0
    crps, control = run.metrics["normalized_crps"], baseline.metrics["normalized_crps"]
    return run, {
        "comparison_run_id": run.composition_run_id, "reference_run_id": baseline.composition_run_id,
        "origins_h1": n, "paired_cells": len(cells), "coverage": metrics["coverage"] if metrics else None,
        "crps": crps, "reference_crps": control,
        "qualified": bool(metrics and n >= publication.min_origins and metrics["coverage"] >= publication.min_coverage
                          and crps <= publication.max_relative_crps * control),
    }
