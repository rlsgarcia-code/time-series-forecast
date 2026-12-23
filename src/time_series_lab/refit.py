"""Monthly parameter reestimation schedule and fixed-parameter state updates."""

from dataclasses import dataclass
from math import isfinite

from .adapters import adapter_for, validate_fit
from .contracts import ValidationError
from .selection_config import ConfiguredSpec


@dataclass(frozen=True)
class RefitPolicy:
    """Reestimate at calendar intervals, with optional early triggers."""

    every_months: int = 1
    on_persistent_drift: bool = True
    revision_relative_tolerance: float | None = .05
    revision_absolute_tolerance: float = 0.

    def __post_init__(self):
        if type(self.every_months) is not int or self.every_months < 1:
            raise ValidationError("every_months deve ser um inteiro positivo")
        if type(self.on_persistent_drift) is not bool:
            raise ValidationError("on_persistent_drift deve ser booleano")
        tolerances = [self.revision_absolute_tolerance]
        if self.revision_relative_tolerance is not None:
            tolerances.append(self.revision_relative_tolerance)
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               or not isfinite(value) or value < 0 for value in tolerances):
            raise ValidationError("as tolerâncias de revisão devem ser finitas e não negativas")

    def revised_inputs(self, changes, cutoff):
        relative = self.revision_relative_tolerance
        if relative is None:
            return set()
        return {
            row["input_name"] for row in changes
            if row["target"] <= cutoff and (
                row["previous_value"] is None
                or abs(row["new_value"] - row["previous_value"])
                > self.revision_absolute_tolerance + relative * abs(row["previous_value"])
            )
        }


def update_fitted_state(engine, series, run):
    """Create a current-revision ModelRun retaining the previous parameters."""
    adapter = adapter_for(engine.models, run.spec)
    update = getattr(adapter, "update_state", None)
    if update is None or adapter.version != run.adapter_version:
        return None
    if not isinstance(run.spec, ConfiguredSpec):
        validate_fit(series, run.spec)
    state = update(series, run)
    if state is None:
        return None
    source = run.diagnostics.get("parameter_source", run.model_run_id)
    return engine._run_from_state(series, run.spec, adapter.version, state, {
        **run.diagnostics,
        "parameter_source": source,
        "parameter_cutoff": run.diagnostics.get("parameter_cutoff", run.cutoff),
        "state_cutoff": series.cutoff,
    })


def fit_decision(policy, series, previous, spec, *, persistent, revised, factor):
    if policy.every_months == 1:
        return "monthly"
    if policy.on_persistent_drift and persistent:
        return "persistent_drift"
    if revised:
        return "material_revision"
    if previous is None or previous.spec != spec or previous.series_id != series.series_id:
        return "no_compatible_fit"
    estimated = previous.diagnostics.get("parameter_cutoff", previous.cutoff)
    if scheduled_refit(policy, series.cutoff, estimated):
        return "scheduled"
    if factor:
        return "common_factor"
    return None


def scheduled_refit(policy, cutoff, estimated):
    month = cutoff.year * 12 + cutoff.month
    fit_month = estimated.year * 12 + estimated.month
    return month // policy.every_months > fit_month // policy.every_months


def describe_fit(run, reason):
    return {
        "action": "reestimated" if reason else "state_updated",
        "reason": reason,
        "family": run.spec.family,
        "parameter_cutoff": run.diagnostics.get("parameter_cutoff", run.cutoff),
        "state_cutoff": run.cutoff,
    }
