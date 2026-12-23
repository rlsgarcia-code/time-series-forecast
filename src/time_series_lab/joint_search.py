"""Bounded selection of complete forecasts, using the same folds as composition."""

from dataclasses import asdict, replace
from itertools import product
import logging

from .common_factor import mark_factor_fit
from .composition import (
    CompositionRun, _pit_frame, collect_leaves, compose_outputs, estimate_dependency, train_expression,
)
from .contracts import IneligibleModelError, ValidationError, content_id
from .factor_search import FactorSearchPolicy
from .execution_trace import event, timed


def _variant(model, rotation=(0., 0.), multipliers=None):
    return {"model": model, "rotation": rotation, "multipliers": multipliers or {}}


def _proposals(factor, grid, incumbent):
    """Visit the reference, the incumbent, then PC1 families before rotated axes."""
    reference = _variant("seasonal_ar1")
    yield reference
    if incumbent and incumbent != reference:
        yield incumbent
    models = ("seasonal_ar1", *(m for m in factor.factor_candidates if m != "seasonal_ar1"))
    directions = sorted(product(grid.coordinates, repeat=2), key=lambda r: (sum(x*x for x in r), r))
    for direction in directions:
        for model in models:
            proposal = _variant(model, direction)
            if proposal != reference and proposal != incumbent:
                yield proposal


def _penalty(variant, grid, inputs):
    weights = [grid.input_weights.get(name, 1.) for name in inputs]
    shrinkage = sum(w * (variant["multipliers"].get(n, 1.) - 1.)**2
                    for w, n in zip(weights, inputs, strict=True))
    return (grid.rotation_penalty * sum(x*x for x in variant["rotation"])
            + grid.sensitivity_penalty * shrinkage / sum(weights))


class _Trial:
    """Discard the large path caches after each direction. Persist only the winner."""

    def __init__(self, engine, outputs, policy, backtest, publication, sample):
        self.engine, self.outputs, self.policy = engine, outputs, policy
        self.backtest, self.publication, self.sample = backtest, publication, sample
        self.results = []
        self.rejected = []
        self.evaluations = 0
        self.seen = set()
        self.prefix_cache = {}

    def evaluate(self, *, scores, specs, rows, reference, factor, records, training, fits,
                 rejections, details, combinations, saved_paths):
        variant = factor["variant"]
        self.evaluations += combinations
        self.seen.add(content_id("variant", variant))
        if not scores:
            self.rejected.append({"variant": variant, "reason": "sem origens observáveis"})
            if variant != _variant("seasonal_ar1"):
                return
            scores = [{"combination_id": content_id("combination", reference),
                       "aggregate_normalized_crps": None, "aggregate_coverage": None, "by_output": {},
                       "central_objective": {k: {"n": 0, "mae": None, "bias": None}
                                             for k in ("h1", "cumulative")}}]
        reference_id = content_id("combination", reference)
        ids = {name: output.expression_id for name, output in self.outputs.items()}
        revisions = {name: series.revision for name, series in training.items()}
        for score in scores:
            key = score["combination_id"]
            selected = specs[key]
            joint_id = content_id("joint", (factor["policy"], selected))
            cells = tuple(r for r in rows if r["combination_id"] == key)
            pairs = tuple((r["output"], r["cutoff"], r["target"]) for r in cells if r["kind"] == "point")
            pit = _pit_frame(tuple(sorted(selected)), selected, records)
            if self.policy.max_dependency_errors is not None:
                pit = pit.tail(self.policy.max_dependency_errors)
            dependency = estimate_dependency(
                pit, tuple(sorted(selected)), mode=self.policy.dependency,
                min_paired_errors=self.policy.min_paired_errors, shrinkage=self.policy.shrinkage,
            )
            models = {n: mark_factor_fit(fits[n, spec], training[n], factor, n) for n, spec in selected.items()}
            run = CompositionRun(
                joint_id, ids, {n: model.model_run_id for n, model in models.items()}, selected, revisions,
                ({"normalized_crps": score["aggregate_normalized_crps"], "coverage": score["aggregate_coverage"]}
                 if cells else {}),
                (), dependency, True, common_factor=factor, rejections=tuple(rejections), search_diagnostics=details,
                backtest_rows=cells if self.policy.store_backtest_rows else (),
            )
            violations = ()
            try:
                if self.publication:
                    forecast = compose_outputs(
                        self.engine, self.outputs, model_ref=run, horizon=self.backtest.horizon,
                        n_paths=self.sample[0], seed=self.sample[1], scenario=None, metadata=None,
                        persist=False, balanced=self.publication.balanced, fitted_runs=models,
                    )
                    violations = self.publication.check(forecast)
            except IneligibleModelError as exc:
                violations = ({"reason": str(exc)},)
            self.results.append({
                "run": run, "fits": models, "score": score, "reference": key == reference_id,
                "backtest_paths": saved_paths.get(key, {}),
                "audit": {"joint_id": joint_id, "combination_id": key, "variant": variant,
                          "pairs_id": content_id("pairs", pairs), "n_pairs": len(pairs),
                          "central": score["central_objective"], "crps": score["aggregate_normalized_crps"],
                          "coverage": score["aggregate_coverage"], "violations": violations,
                          "specs": selected},
            })


def _rank(item, baseline, deployed, policy, grid):
    audit = item["audit"]
    joint = policy.joint_search
    objective = joint.objective
    reasons = []
    if audit["violations"]:
        reasons.append("contrato de publicação")
    if not audit["n_pairs"]:
        reasons.append("sem evidência observada")
    elif policy.coverage_range is not None:
        low, high = policy.coverage_range
        if not low <= audit["coverage"] <= high:
            reasons.append("cobertura fora do guardrail")
    comparisons = [baseline] + ([deployed] if deployed else [])
    if any(audit["pairs_id"] != other["audit"]["pairs_id"] for other in comparisons):
        reasons.append("pares de origem e alvo diferentes")
    first, last = objective.cumulative_window
    scale = baseline["score"]["by_output"].get(objective.output, {}).get("scale", 1.)
    loss = joint.crps_weight * (audit["crps"] or 0.)
    for kind, weight, span in (("h1", joint.h1_weight, 1),
                               ("cumulative", joint.cumulative_weight, last - first + 1)):
        central = audit["central"][kind]
        controls = [row["audit"]["central"][kind] for row in comparisons]
        if min(central["n"], *(m["n"] for m in controls)) < objective.min_origins:
            reasons.append(f"{kind}: evidência insuficiente")
            continue
        if any(central["mae"] > m["mae"] for m in controls):
            reasons.append(f"{kind}: erro acima da referência")
        loss += weight * central["mae"] / (scale * span)
    penalty = _penalty(audit["variant"], grid, policy.common_factor.inputs)
    audit.update(rejections=tuple(reasons), penalty=penalty,
                 loss=loss / (joint.h1_weight + joint.cumulative_weight + joint.crps_weight) + penalty
                 if not any("insuficiente" in r for r in reasons) else None)


def _best(results, baseline, deployed, policy, grid):
    for item in results:
        _rank(item, baseline, deployed, policy, grid)
    return min((r for r in results if not r["audit"]["rejections"]),
               key=lambda r: (r["audit"]["loss"], r["audit"]["penalty"],
                              r is not (deployed or baseline), r["audit"]["joint_id"]),
               default=deployed or baseline)


@timed("optimization")
def train_joint(engine, outputs, backtest, policy, candidates, declarations, incumbent,
                incumbent_variant, publication, sample, promote_as):
    joint, factor = policy.joint_search, policy.common_factor
    grid = factor.search or FactorSearchPolicy()
    if promote_as:
        raise ValidationError("busca conjunta exige backtest causal sem promoção direta")
    if sample is None:
        sample = (policy.n_backtest_paths, backtest.seed)
    if (not isinstance(sample, tuple) or len(sample) != 2 or type(sample[0]) is not int or sample[0] < 2
            or type(sample[1]) is not int or sample[1] < 0):
        raise ValidationError("amostra de publicação exige (n_paths, seed)")
    if publication:
        publication.validate_names(set(collect_leaves(outputs)), outputs)
    if incumbent is not None and incumbent_variant is None:
        raise ValidationError("informe a configuração vigente do fator na revisão conjunta")
    if incumbent is None and incumbent_variant is not None:
        raise ValidationError("configuração vigente exige modelos vigentes")
    trial = _Trial(engine, outputs, policy, backtest, publication, sample)
    total = joint.max_evaluations
    local = min(policy.max_combinations, joint.local_combinations)
    if incumbent is not None and policy.max_combinations < 2:
        raise ValidationError("a revisão conjunta exige espaço para a referência e o modelo vigente")

    def test(variant, limit):
        if content_id("variant", variant) in trial.seen:
            return
        fixed = replace(factor, search=None, variant=variant)
        # Keep just one basis in memory. A different temporal family uses the
        # same historical factor and the same own histories for that basis.
        basis = content_id("basis", (variant["rotation"], variant["multipliers"]))
        if trial.prefix_cache.get("basis") != basis:
            trial.prefix_cache = {"basis": basis}
        active = incumbent if variant == incumbent_variant else None
        branch = replace(policy, common_factor=fixed, joint_search=None, max_combinations=limit,
                         store_backtest_rows=True)
        try:
            train_expression(engine, outputs, backtest=backtest, candidate_policy=candidates,
                             input_policies=declarations, policy=branch, incumbent=active,
                             objective=joint.objective, promote_as=None, _trial=trial)
        except IneligibleModelError as exc:
            if active is not None:
                raise
            trial.rejected.append({"variant": variant, "reason": str(exc)})
            trial.seen.add(content_id("variant", variant))

    # Reserve a fraction for exposure changes around the best global configuration.
    changes = [m for m in grid.sensitivity_grid if m != 1]
    reserve = min(total // 3, local * len(changes)) if changes else 0
    for index, variant in enumerate(_proposals(factor, grid, incumbent_variant)):
        remaining = total - trial.evaluations
        if not remaining or (index >= 2 and remaining <= reserve):
            break
        if index >= 2:
            remaining -= reserve
        if index == 0 and not incumbent_variant:
            remaining = max(1, remaining - 1)
        if index == 0 and incumbent_variant and incumbent_variant != variant:
            if total < 3:
                raise ValidationError("orçamento insuficiente para a referência e a configuração vigente")
            remaining -= 2
        limit = min(max(2, local) if variant == incumbent_variant else local, remaining)
        test(variant, limit)
    reference = _variant("seasonal_ar1")
    baseline = next((r for r in trial.results if r["reference"] and r["audit"]["variant"] == reference), None)
    if baseline is None:
        raise IneligibleModelError("busca conjunta sem referência PC1 elegível")
    deployed = next((r for r in trial.results if r["audit"]["variant"] == incumbent_variant
                     and r["run"].selected_specs == incumbent), None)
    if incumbent is not None and (deployed is None or not deployed["audit"]["n_pairs"]):
        raise IneligibleModelError("configuração vigente sem evidência comparável")
    winner = _best(trial.results, baseline, deployed, policy, grid)
    # Coordinate descent in order of impact on the requested output. Re-open all
    # local families for each change, including variables outside the factor.
    impact = {}
    for row in winner["run"].search_diagnostics.get("impact_probes", ()):
        name = row["input"]
        impact[name] = max(impact.get(name, 0.), row["h1"], row["cumulative"])
    violations = {v.get("input") for v in winner["audit"]["violations"]}
    order = sorted(winner["run"].common_factor["loadings"],
                   key=lambda n: (n not in violations, -grid.input_weights.get(n, 1.) * impact.get(n, 0.),
                                  -grid.input_weights.get(n, 1.), n))
    for multiplier in sorted(grid.sensitivity_grid, key=lambda m: (m > 1, abs(m - 1))):
        for name in order:
            if trial.evaluations >= total:
                break
            current = winner["audit"]["variant"]
            if current["multipliers"].get(name, 1.) == multiplier:
                continue
            updated = {**current["multipliers"], name: multiplier}
            variant = _variant(current["model"], current["rotation"],
                               {n: m for n, m in updated.items() if m != 1.})
            test(variant, min(local, total - trial.evaluations))
            winner = _best(trial.results, baseline, deployed, policy, grid)

    for i, result in enumerate(trial.results, 1):
        row = result["audit"]
        event("optimization.evaluated", level=logging.DEBUG, iteration=i, joint_id=row["joint_id"],
              loss=row["loss"], eligible=not row["rejections"])
    selected = winner["audit"]
    event("optimization.selected", joint_id=selected["joint_id"], loss=selected["loss"],
          evaluations=trial.evaluations)
    active_rows = [r for r in trial.results if r["audit"]["variant"] == selected["variant"]]
    diagnostics = dict(winner["run"].search_diagnostics)
    decision = "challenger" if deployed else "selected"
    if winner is deployed or selected["rejections"]:
        decision = "no_qualified_challenger" if deployed else "reference_fallback"
    diagnostics.update(
        decision=decision,
        selected_combination_id=selected["combination_id"],
        joint_search={"policy": asdict(joint), "factor_policy": asdict(factor), "evaluations": trial.evaluations,
                      "reference_id": baseline["audit"]["joint_id"],
                      "incumbent_id": deployed["audit"]["joint_id"] if deployed else None,
                      "selected_id": selected["joint_id"], "selected": selected["variant"],
                      "decision": decision, "selected_loss": selected["loss"],
                      "stop": "budget" if trial.evaluations >= total else "proposals_exhausted",
                      "candidates": tuple(r["audit"] for r in trial.results),
                      "rejections": tuple(trial.rejected), "sensitivity_order": tuple(order),
                      "reference_score": baseline["score"], "incumbent_score": deployed["score"] if deployed else None,
                      "publication_policy": asdict(publication) if publication else None, "sample": sample},
        alternatives=tuple({
            "combination_id": r["audit"]["combination_id"], "specs": r["run"].selected_specs,
            "crps": r["audit"]["crps"],
            "coverage_by_output": {n: m["coverage"] for n, m in r["score"]["by_output"].items()},
            "origins": {n: m["by_horizon"][1]["n"] for n, m in r["score"]["by_output"].items()},
        } for r in active_rows if not r["audit"]["rejections"]),
    )
    run = winner["run"]
    scores = tuple(r["score"] for r in active_rows if r["audit"]["n_pairs"])
    rows = tuple(row for r in active_rows for row in r["run"].backtest_rows)
    if selected["joint_id"] != baseline["audit"]["joint_id"]:
        rows += tuple(dict(row, combination_id=baseline["audit"]["joint_id"])
                      for row in baseline["run"].backtest_rows)
    run = replace(run, composition_run_id=content_id("joint_run", (
        run.composition_run_id, run.selected_model_runs, run.common_factor, run.dependency, diagnostics,
        scores, run.rejections, run.expression_ids, run.input_revisions, content_id("cells", rows),
    )), scores=scores, search_diagnostics=diagnostics, backtest_rows=rows)
    for model in winner["fits"].values():
        engine._save_fit(model)
    if policy.store_backtest_paths and hasattr(engine.repository, "save_selection_backtest_paths"):
        from ._sqlite_codec import unpack
        from .composition import _spec_id

        paths_archive = {
            "specifications": {name: _spec_id(spec) for name, spec in run.selected_specs.items()},
            "origins": unpack(winner["backtest_paths"]) if winner["backtest_paths"] else {},
        }
        with engine.repository.transaction():
            engine.repository.save_composition_run(run)
            engine.repository.save_selection_backtest_paths(run.composition_run_id, paths_archive)
    elif hasattr(engine.repository, "save_composition_run"):
        engine.repository.save_composition_run(run)
    return run


def qualified_reference(champion, root, publication):
    """Return the archived control only when it meets operational quality limits."""
    joint = champion.search_diagnostics.get("joint_search")
    if not joint or joint["selected_id"] == joint["reference_id"]:
        return None
    rows = {row["joint_id"]: row for row in joint["candidates"]}
    baseline, selected = rows[joint["reference_id"]], rows[joint["selected_id"]]
    metrics = joint["reference_score"]["by_output"].get(root)
    if (not metrics or baseline["pairs_id"] != selected["pairs_id"] or baseline["violations"]
            or metrics["by_horizon"][1]["n"] < publication.min_origins
            or metrics["coverage"] < publication.min_coverage
            or baseline["crps"] > selected["crps"] * publication.max_relative_crps):
        return None
    return baseline
