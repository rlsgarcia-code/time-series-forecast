"""Budgeted substitution search and central-forecast criteria for a composition."""

import numpy as np

from .contracts import content_id


def forecast_impact(reference, trial, first, last):
    """Prioritize changes to the H1 point forecast and to the complete accumulation."""
    difference = trial.mean(axis=0) - reference.mean(axis=0)
    cumulative = float(abs(difference[first - 1:last].sum())) if len(difference) >= last else 0.0
    return float(abs(difference[0])), cumulative


def central_metrics(rows, objective):
    """Use separately comparable H1 origins and complete accumulated windows."""
    first, last = objective.cumulative_window
    by_cutoff = {}
    for row in rows:
        by_cutoff.setdefault(row["cutoff"], {})[row["horizon"]] = row["error"]
    one_step = {cutoff: errors[1] for cutoff, errors in by_cutoff.items() if 1 in errors}
    accumulated = {
        cutoff: sum(errors[h] for h in range(first, last + 1))
        for cutoff, errors in by_cutoff.items() if all(h in errors for h in range(first, last + 1))
    }

    def summarize(errors):
        if not errors:
            return {"n": 0, "mae": None, "bias": None}
        cutoffs = list(errors)
        newest = max(cutoffs)
        ages = np.array([
            (newest.year - cutoff.year) * 12 + newest.month - cutoff.month for cutoff in cutoffs
        ], dtype=float)
        weights = (np.ones(len(errors)) if objective.half_life_months is None
                   else np.exp2(-ages / objective.half_life_months))
        values = np.array(list(errors.values()), dtype=float)
        return {"n": len(errors), "mae": float(np.average(abs(values), weights=weights)),
                "bias": float(np.average(values, weights=weights))}

    return {"h1": summarize(one_step), "cumulative": summarize(accumulated)}


def central_challengers(scores, *, objective, names, reference, incumbent):
    def combination_id(combo):
        return content_id("combination", dict(zip(names, combo, strict=True)))

    indexed = {row["combination_id"]: row for row in scores}
    reference_id = combination_id(reference)
    incumbent_id = combination_id(tuple(incumbent[name] for name in names)) if incumbent is not None else None
    baselines = tuple(dict.fromkeys(key for key in (reference_id, incumbent_id) if key is not None))
    valid = []
    kinds = ("h1", "cumulative")
    for row in scores:
        key = row["combination_id"]
        central = row["central_objective"]
        reasons = []
        for kind in kinds:
            if central[kind]["n"] < objective.min_origins:
                reasons.append(f"{kind}: evidência insuficiente")
                continue
            for baseline in baselines:
                comparison = indexed.get(baseline, {}).get("central_objective", {}).get(kind)
                if comparison is None or comparison["n"] < objective.min_origins:
                    reasons.append(f"{kind}: referência sem evidência suficiente ({baseline})")
                elif central[kind]["mae"] > comparison["mae"]:
                    reasons.append(f"{kind}: erro acima da referência ({baseline})")
        row["central_rejections"] = tuple(reasons)
        if not reasons and key != incumbent_id:
            valid.append(row)
    return valid, reference_id, incumbent_id
