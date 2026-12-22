"""Context-local telemetry. Never include timing data in model or forecast identities."""
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import logging
from time import perf_counter
from uuid import uuid4

_LOG = logging.getLogger("time_series_lab.execution")
_LOG.addHandler(logging.NullHandler())
_current = ContextVar("lab_execution", default=None)


def event(code, *, level=logging.INFO, **fields):
    trace = _current.get()
    if trace is None or trace["detail"] == "off":
        return
    record = dict(event=code, at=datetime.now(timezone.utc).isoformat(),
                  elapsed_ms=round(1000 * (perf_counter() - trace["start"]), 3), **fields)
    if level != logging.DEBUG or trace["detail"] == "full":
        trace["rows"].append(record)
        _LOG.log(level, code, extra={"lab": {**trace["context"], **record}})


def operation(function):
    @wraps(function)
    def wrapped(self, workflow_id, *args, **kwargs):
        context = dict(execution_id=uuid4().hex, workflow_id=workflow_id, operation=function.__name__)
        token = _current.set(dict(context=context, detail=self.trace_level, rows=[], start=perf_counter()))
        try:
            event("execution.started")
            result = function(self, workflow_id, *args, **kwargs)
            event("execution.completed", idempotent=isinstance(result, dict) and result.get("idempotent_replay", False))
            return result
        except Exception as exc:
            event("execution.failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise
        finally:
            _current.reset(token)
    return wrapped


def set_cutoff(cutoff):
    trace = _current.get()
    if trace is not None:
        trace["context"]["cutoff"] = cutoff.isoformat()


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _current.get() is None or _current.get()["detail"] == "off":
                return function(*args, **kwargs)
            start = perf_counter()
            event(stage + ".started")
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                event(stage + ".failed", duration_ms=1000 * (perf_counter() - start),
                      error_type=type(exc).__name__, level=logging.WARNING)
                raise
            event(stage + ".completed", duration_ms=1000 * (perf_counter() - start))
            return result
        return wrapped
    return decorate


def record_decision(receipt):
    trace = _current.get()
    if trace is None or trace["detail"] == "off":
        return
    set_cutoff(receipt["cutoff"])
    factor = receipt.get("common_factor")
    if factor and factor["cutoff"] == receipt["cutoff"]:
        event("factor.summary", extractor=factor["policy"]["extractor"], active=len(factor["loadings"]),
              explained_variance=factor.get("explained_variance"), model=factor.get("temporal_model"))
        for name, loading in factor["loadings"].items():
            event("factor.loading", level=logging.DEBUG, input=name, loading=loading)
    for number, attempt in enumerate(receipt["attempts"], 1):
        event("publication.attempt", attempt=number, source=attempt["source"], status=attempt.get("status"))
        rejected = attempt.get("rejections", ()) if trace["detail"] == "full" else ()
        for item in rejected:
            event("candidate.rejected", level=logging.DEBUG, input=item.get("input"), family=item.get("family"))
        for item in attempt.get("violations", ()):
            event("constraint.violated", level=logging.WARNING, attempt=number,
                  **{k: item[k] for k in ("input", "output", "rule", "horizon") if k in item})
    for change in receipt["substitutions"]:
        event("model.substituted", input=change["input"], cause=change.get("cause"))
    event("publication.decided", status=receipt["status"], forecast_id=receipt["forecast_id"],
          failure=receipt["failure"], selection_run_id=receipt["selection_run_id"])
    receipt.update(execution_id=trace["context"]["execution_id"], operation=trace["context"]["operation"],
                   timeline=tuple(trace["rows"]))
