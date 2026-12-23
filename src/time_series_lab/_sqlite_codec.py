"""Versioned, allowlisted encoding for persisted engine records."""

from dataclasses import fields
from datetime import datetime
from io import BytesIO
import json
import math
from collections.abc import Mapping
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from .composition import ComposedForecast, CompositionRun, DependencyDiagnostics
from .contracts import (
    AR1Spec, ARIMASpec, ConstantSpec, CycleResult, EmpiricalDistribution, EmpiricalLevelSpec, EngineEvent, Forecast,
    GARCH11Spec, GaussianDistribution, GaussianMixtureDistribution, LaggedARIMASpec, LocalLevelSpec,
    LocalLinearTrendSpec, EnsembleSpec,
    ModelRun, MonitoringEvent, MonitoringPolicy, MonitoringSession, Observation,
    TimeSeries, TwoRegimeGaussianSpec, DampedTrendSpec, MedianSpec, ValidationError,
)

from .selection_config import ConfiguredSpec, InputCandidatePolicy


_TYPES = {
    cls.__name__: cls for cls in (
        AR1Spec, ARIMASpec, ConstantSpec, CycleResult, EmpiricalDistribution, EmpiricalLevelSpec, EngineEvent, Forecast,
        GARCH11Spec, GaussianDistribution, GaussianMixtureDistribution, LaggedARIMASpec, LocalLevelSpec,
        ModelRun, MonitoringEvent, MonitoringPolicy, MonitoringSession, Observation,
        TimeSeries, TwoRegimeGaussianSpec, ComposedForecast, CompositionRun,
        LocalLinearTrendSpec, EnsembleSpec,
        DependencyDiagnostics, DampedTrendSpec, MedianSpec, ConfiguredSpec, InputCandidatePolicy,
    )
}


def supports_model_spec(spec):
    cls = type(spec)
    if _TYPES.get(cls.__name__) is not cls:
        return False
    if isinstance(spec, ConfiguredSpec):
        return supports_model_spec(spec.model)
    if isinstance(spec, EnsembleSpec):
        return all(supports_model_spec(model) for model in spec.models)
    return True


def pack(value):
    """Store JSON structure and numeric NPY arrays in one SQLite BLOB."""
    output = BytesIO()
    index = 0
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        def encode(item):
            nonlocal index
            if isinstance(item, np.generic):
                return encode(item.item())
            if isinstance(item, float) and not math.isfinite(item):
                return {"type": "nonfinite", "value": str(item)}
            if item is None or isinstance(item, (str, float, int, bool)):
                return item
            if isinstance(item, pd.Timestamp):
                return {"type": "timestamp", "value": item.isoformat(),
                        "zone": str(item.tz) if item.tz is not None else None}
            if isinstance(item, pd.DatetimeIndex):
                return {"type": "index", "values": [encode(t) for t in item],
                        "name": encode(item.name), "freq": item.freqstr,
                        "zone": str(item.tz) if item.tz is not None else None}
            if isinstance(item, datetime):
                return {"type": "datetime", "value": item.isoformat()}
            if isinstance(item, np.ndarray):
                if item.dtype.kind not in "buif":
                    raise ValidationError("SQLite aceita apenas arrays numéricos ou booleanos")
                index += 1
                key = f"array-{index}.npy"
                buffer = BytesIO()
                np.save(buffer, item, allow_pickle=False)
                archive.writestr(key, buffer.getvalue())
                return {"type": "array", "key": key}
            if isinstance(item, Mapping):
                return {"type": "map", "values": [[encode(k), encode(v)] for k, v in item.items()]}
            if isinstance(item, (list, tuple)):
                return {"type": "tuple" if isinstance(item, tuple) else "list",
                        "values": [encode(v) for v in item]}
            cls = type(item)
            if _TYPES.get(cls.__name__) is cls:
                return {"type": "record", "name": cls.__name__,
                        "fields": {f.name: encode(getattr(item, f.name))
                                   for f in fields(item) if f.init}}
            raise ValidationError(f"tipo sem serialização SQLite: {cls.__name__}")

        archive.writestr("record.json", json.dumps(
            {"version": 1, "data": encode(value)}, ensure_ascii=False, allow_nan=False,
        ))
    return output.getvalue()


def unpack(payload):
    with ZipFile(BytesIO(payload)) as archive:
        document = json.loads(archive.read("record.json"))
        if document["version"] != 1:
            raise ValidationError("versão de registro SQLite incompatível")

        def decode(item):
            if not isinstance(item, dict):
                return item
            kind = item["type"]
            if kind == "nonfinite":
                return float(item["value"])
            if kind == "timestamp":
                t = pd.Timestamp(item["value"])
                if item["zone"] is not None:
                    try:
                        return t.tz_convert(item["zone"])
                    except (ValueError, KeyError):
                        return t  # UTC offset already present in ISO timestamp.
                return t
            if kind == "index":
                return pd.DatetimeIndex(
                    [decode(t) for t in item["values"]], tz=item["zone"],
                    name=decode(item["name"]), freq=item["freq"],
                )
            if kind == "datetime":
                return datetime.fromisoformat(item["value"])
            if kind == "array":
                return np.load(BytesIO(archive.read(item["key"])), allow_pickle=False)
            if kind == "map":
                return {decode(k): decode(v) for k, v in item["values"]}
            if kind in ("tuple", "list"):
                values = [decode(v) for v in item["values"]]
                return tuple(values) if kind == "tuple" else values
            if kind == "record" and item["name"] in _TYPES:
                return _TYPES[item["name"]](**{k: decode(v) for k, v in item["fields"].items()})
            raise ValidationError("tipo de registro SQLite incompatível")

        return decode(document["data"])
