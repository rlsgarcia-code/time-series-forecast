"""Prequential calibration of marginal intervals from previously disclosed outcomes."""

import math

import numpy as np
import pandas as pd

from .contracts import ValidationError


def interval_adjustment(lower, upper, actual, *, confidence=.95, min_samples=20, allow_shrink=False):
    """Finite-sample rank of signed interval discrepancies."""
    if not 0 < confidence < 1 or type(min_samples) is not int or min_samples < 1 or type(allow_shrink) is not bool:
        raise ValidationError("confiança ou tamanho mínimo de calibração inválido")
    lo, hi, y = (np.asarray(values, dtype=float) for values in (lower, upper, actual))
    if (lo.ndim != 1 or lo.shape != hi.shape or lo.shape != y.shape
            or not np.isfinite([lo, hi, y]).all() or np.any(lo > hi)):
        raise ValidationError("intervalos e realizados devem ser vetores finitos e alinhados")
    n = len(y)
    rank = math.ceil((n + 1) * confidence)
    if n < min_samples or rank > n:
        return {"n": n, "status": "insufficient_history", "offset": 0.}
    score = np.maximum(lo - y, y - hi)
    if not allow_shrink:
        score = np.maximum(score, 0.)
    return {"n": n, "status": "calibrated", "offset": float(np.partition(score, rank - 1)[rank - 1])}


def calibrate_intervals(cells, *, min_samples=20, lookback=None, allow_shrink=False):
    """Calibrate 95% intervals using outcomes disclosed by the issue date."""
    result = cells.reset_index(drop=True).copy()
    groups = ["policy", "output", "kind", "horizon"]
    groups.extend(name for name in ("hierarchy_id", "first_horizon") if name in result)
    required = set(groups + ["cutoff", "sequence", "observed_sequence", "actual", "lower", "upper"])
    if not required.issubset(result) or result.duplicated(groups + ["cutoff"]).any():
        raise ValidationError("células de calibração incompletas ou repetidas")
    interval_adjustment([], [], [], min_samples=min_samples, allow_shrink=allow_shrink)
    if lookback is not None and (type(lookback) is not int or lookback < min_samples):
        raise ValidationError("lookback de calibração deve comportar o tamanho mínimo")
    offsets = np.zeros(len(result))
    counts = np.zeros(len(result), dtype=int)
    statuses = np.full(len(result), "unpublished", dtype=object)
    for _, group in result.groupby(groups, sort=False):
        history = group.dropna(subset=["actual", "lower", "upper", "observed_sequence"]).sort_values("cutoff")
        lower, upper, actual, observed = (history[col].to_numpy() for col in
                                          ("lower", "upper", "actual", "observed_sequence"))
        cutoffs = history.cutoff.to_numpy()
        for row in group.itertuples():
            if pd.isna(row.lower):
                continue
            available = np.flatnonzero((cutoffs < row.cutoff) & (observed <= row.sequence))
            prior = available[-lookback:] if lookback is not None else available
            adjustment = interval_adjustment(lower[prior], upper[prior], actual[prior],
                                             min_samples=min_samples, allow_shrink=allow_shrink)
            offsets[row.Index] = max(adjustment["offset"], -(row.upper - row.lower) / 2)
            counts[row.Index] = adjustment["n"]
            statuses[row.Index] = adjustment["status"]
    result["offset"] = offsets
    result["calibration_n"] = counts
    result["calibration_status"] = statuses
    result["calibrated_lower"] = result.lower - result.offset
    result["calibrated_upper"] = result.upper + result.offset
    return result
