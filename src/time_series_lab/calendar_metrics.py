"""Metrics for an inclusive calendar window shared by chronological forecasts."""

import numpy as np
import pandas as pd

from .contracts import ValidationError


def normalize_calendar_window(window):
    if window is None:
        return None
    message = "calendar_window exige início e fim em AAAA-MM, em ordem, com até 24 meses"
    if not isinstance(window, (tuple, list)) or len(window) != 2 or any(
        not isinstance(month, str) for month in window
    ):
        raise ValidationError(message)
    try:
        first, last = (pd.Period(month, freq="M") for month in window)
    except (TypeError, ValueError) as exc:
        raise ValidationError(message) from exc
    if (window[0] != str(first) or window[1] != str(last) or pd.isna(first) or pd.isna(last)
            or not 0 <= last.ordinal - first.ordinal < 24):
        raise ValidationError(message)
    return str(first), str(last)


def calendar_slice(targets, window):
    first = pd.Period(window[0], freq="M")
    last = pd.Period(window[1], freq="M")
    origin = pd.Period(year=targets[0].year, month=targets[0].month, freq="M")
    start, stop = first.ordinal - origin.ordinal, last.ordinal - origin.ordinal + 1
    if start >= 0 and stop <= len(targets):
        return slice(start, stop)
    return None


def cumulative_errors(pairs):
    errors, percentage_errors = [], []
    for actual, mean in pairs:
        error = abs(actual - mean)
        errors.append(error)
        if actual != 0:
            percentage_errors.append(100 * (error / abs(actual)))
    return {
        "mae_cumulative": float(np.mean(errors)) if errors else None,
        **({"absolute_cumulative_error": float(errors[0])} if len(errors) == 1 else {}),
        "mape_cumulative_pct": float(np.mean(percentage_errors)) if percentage_errors else None,
        "n_cuts": len(errors),
        "n_pct_cuts": len(percentage_errors),
    }
