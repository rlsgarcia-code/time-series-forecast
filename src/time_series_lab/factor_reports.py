"""Paired replay diagnostics. All calculations run after the simulated decisions."""

import numpy as np
import pandas as pd

from .contracts import ValidationError


def input_comparison(levels, reference):
    if levels.empty:
        return pd.DataFrame()
    keys = ["cutoff", "target", "input", "horizon"]
    baseline = levels.loc[levels.policy == reference, keys + ["error", "crps"]]
    paired = levels.merge(baseline, on=keys, how="left", suffixes=("", "_ref"), validate="many_to_one")
    paired["paired"] = paired.error.notna() & paired.error_ref.notna()
    paired["covered"] = paired.actual.between(paired.lower, paired.upper)
    paired["width"] = paired.upper - paired.lower
    paired["abs_error"] = paired.error.abs()
    paired["abs_ref"] = paired.error_ref.abs()
    groups = ["policy", "input", "horizon"]
    counts = paired.groupby(groups).agg(
        planned=("cutoff", "size"), issued=("mean", "count"), observed=("actual", "count"),
        active=("factor_active", "sum"),
    )
    scored = paired[paired.paired].groupby(groups).agg(
        n=("error", "size"), mae=("abs_error", "mean"), reference_mae=("abs_ref", "mean"),
        bias=("error", "mean"), crps=("crps", "mean"), reference_crps=("crps_ref", "mean"),
        coverage=("covered", "mean"), width=("width", "mean"), loading=("loading", "mean"),
    )
    result = counts.join(scored).reset_index()
    result["n"] = result.n.fillna(0).astype(int)
    result["reference"] = reference
    result["gain"] = 1 - result.mae / result.reference_mae.where(result.reference_mae > 0)
    return result


def contribution_rows(publications, levels):
    rows = []
    for event in publications.itertuples():
        for index, attempt in enumerate(event.attempts, 1):
            for violation in attempt.get("violations", ()):
                if "input" in violation:
                    rows.append(dict(policy=event.policy, cutoff=event.cutoff, attempt=index,
                                     status="rejected", **violation))
    columns = ["policy", "cutoff", "target", "input", "horizon", "last", "factor", "own", "mean"]
    if not levels.empty:
        accepted = levels.loc[levels.factor_active, columns].assign(status="published")
        rows.extend(accepted.to_dict("records"))
    extra = ["status", "attempt", "rule", "limit", "marginal_mean", "sampling_discrepancy"]
    return pd.DataFrame(rows, columns=columns + extra)


def _budgets(budgets):
    if budgets is None:
        return None
    if not isinstance(budgets, pd.DataFrame):
        raise ValidationError("budgets exige DataFrame com output, target, as_of e value")
    keys = ["output", "target", "as_of"]
    if not set(keys + ["value"]).issubset(budgets):
        raise ValidationError("orçamento exige output, target, as_of e value")
    for key in ("target", "as_of"):
        if not isinstance(budgets[key].dtype, pd.DatetimeTZDtype) or budgets[key].isna().any():
            raise ValidationError("datas de orçamento exigem timezone")
    values = pd.to_numeric(budgets.value, errors="coerce")
    if (budgets.duplicated(keys).any() or values.isna().any()
            or any(not isinstance(name, str) or not name.strip() for name in budgets.output)
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValidationError("orçamento duplicado ou inválido")
    return budgets.assign(value=values).sort_values("as_of")


def economic_comparison(cells, trees, reference, budgets):
    """One observation per complete leaf basket. Weight each leaf once."""
    budgets = _budgets(budgets)
    leaves = {key: {n.output_name for n in tree.nodes if n.kind == "leaf"} for key, tree in trees.items()}
    if budgets is not None and set(budgets.output) - set.union(*leaves.values()):
        raise ValidationError("orçamentos devem identificar saídas de folhas")
    point = cells[cells.kind == "point"]
    is_leaf = [name in leaves[key] for key, name in zip(point.hierarchy_id, point.output, strict=True)]
    point = point.loc[is_leaf].copy()
    keys = ["cutoff", "target", "output"]
    base = point.loc[point.policy == reference, keys + ["error"]]
    point = point.merge(base, on=keys, how="left", suffixes=("", "_ref"), validate="many_to_one")
    if budgets is None or budgets.empty:
        point["budget"] = np.nan
    else:
        # Use the last release available at the actual simulated decision time.
        zone = point.target.dt.tz
        point["decision"] = pd.to_datetime(point.available_at, utc=True).astype("datetime64[ns, UTC]")
        point["target"] = point.target.astype("datetime64[ns, UTC]")
        releases = budgets.assign(as_of=budgets.as_of.astype("datetime64[ns, UTC]"),
                                  target=budgets.target.astype("datetime64[ns, UTC]"))
        point = pd.merge_asof(
            point.sort_values("decision"), releases[["output", "target", "as_of", "value"]],
            by=["output", "target"], left_on="decision", right_on="as_of",
        ).rename(columns={"value": "budget"})
        point["target"] = point.target.dt.tz_convert(zone)
    point["paired"] = point.error.notna() & point.error_ref.notna()
    point["abs_error"] = point.error.abs()
    point["abs_ref"] = point.error_ref.abs()
    point["improved"] = point.abs_error < point.abs_ref
    point["improved_budget"] = point.budget.where(point.improved, 0.)
    point["abs_actual"] = point.actual.abs()
    grouped = point.groupby(["policy", "cutoff", "horizon"], sort=True)
    result = grouped.agg(
        target=("target", "first"), leaves=("output", "size"),
        paired=("paired", "sum"), improved=("improved", "sum"),
        budgeted=("budget", "count"), total_budget=("budget", "sum"),
        improved_budget=("improved_budget", "sum"), gross_error=("abs_error", "sum"),
        reference_gross_error=("abs_ref", "sum"), net_error=("error", "sum"),
        reference_net_error=("error_ref", "sum"), volume=("abs_actual", "sum"),
    ).reset_index()
    result["reference"] = reference
    complete = result.paired == result.leaves
    metrics = ["gross_error", "reference_gross_error", "net_error", "reference_net_error",
               "improved", "improved_budget"]
    result.loc[~complete, metrics] = np.nan
    result.loc[result.budgeted != result.leaves, ["total_budget", "improved_budget"]] = np.nan
    result["improved_share"] = result.improved / result.leaves
    result["budget_share_improved"] = result.improved_budget / result.total_budget.where(result.total_budget > 0)
    result["wape"] = result.gross_error / result.volume.where(result.volume > 0)
    return result
