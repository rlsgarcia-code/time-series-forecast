"""Optional declarations for marginal fits and composition reviews."""

from dataclasses import dataclass
import math
from typing import Literal

from .contracts import ModelSpec, ValidationError


Support = Literal["real", "positive", "nonnegative"]
Scale = Literal["identity", "log"]


@dataclass(frozen=True)
class InputCandidatePolicy:
    """Replace automatic proposals for one forecast input with explicit specs."""

    models: tuple[ModelSpec, ...]
    windows: tuple[int | None, ...] = (None,)
    outlier_mad: float | None = None
    support: Support = "real"
    scale: Scale = "identity"

    def __post_init__(self):
        object.__setattr__(self, "models", tuple(self.models))
        object.__setattr__(self, "windows", tuple(self.windows))
        if not self.models or not self.windows or any(
            size is not None and (type(size) is not int or size < 1) for size in self.windows
        ):
            raise ValidationError("declare modelos e janelas de treino positivas ou None")
        for model in self.models:
            _validate_candidate(model, self.outlier_mad, self.support, self.scale)

    def specifications(self):
        return tuple(dict.fromkeys(
            ConfiguredSpec(model, window, self.outlier_mad, self.support, self.scale)
            for model in self.models for window in self.windows
        ))


@dataclass(frozen=True)
class ConfiguredSpec:
    """Persist the training and support contract with an approved marginal model."""

    model: ModelSpec
    window: int | None = None
    outlier_mad: float | None = None
    support: Support = "real"
    scale: Scale = "identity"

    @property
    def family(self):
        return self.model.family

    def __post_init__(self):
        _validate_candidate(self.model, self.outlier_mad, self.support, self.scale)
        if self.window is not None and (type(self.window) is not int or self.window < 1):
            raise ValidationError("window deve ser uma janela de treino positiva ou None")


def _validate_candidate(model, outlier_mad, support, scale):
    if isinstance(model, ConfiguredSpec) or not isinstance(getattr(model, "family", None), str):
        raise ValidationError("declare uma especificação de modelo base")
    if outlier_mad is not None and (not math.isfinite(outlier_mad) or outlier_mad <= 0):
        raise ValidationError("outlier_mad deve ser finito e positivo")
    if support not in {"real", "positive", "nonnegative"}:
        raise ValidationError("support deve ser real, positive ou nonnegative")
    if scale not in {"identity", "log"} or (scale == "log" and support != "positive"):
        raise ValidationError("scale deve ser identity ou log para suporte positive")


@dataclass(frozen=True)
class MonthlySelectionObjective:
    """Guardrails on the central forecast of one composition output."""

    output: str
    cumulative_window: tuple[int, int] = (1, 6)
    min_origins: int = 4
    half_life_months: float | None = None

    def __post_init__(self):
        window = tuple(self.cumulative_window)
        object.__setattr__(self, "cumulative_window", window)
        if (not self.output.strip() or len(window) != 2
                or any(type(h) is not int for h in window) or not 1 <= window[0] <= window[1]):
            raise ValidationError("declare a saída e a janela acumulada inclusiva (início, fim)")
        if type(self.min_origins) is not int or self.min_origins < 1:
            raise ValidationError("min_origins deve ser positivo")
        if self.half_life_months is not None and (
            not math.isfinite(self.half_life_months) or self.half_life_months <= 0
        ):
            raise ValidationError("half_life_months deve ser finito e positivo")


@dataclass(frozen=True)
class JointSearchPolicy:
    """Compare complete factor and local model configurations on one output."""

    objective: MonthlySelectionObjective
    max_evaluations: int = 48
    local_combinations: int = 3
    h1_weight: float = 1.
    cumulative_weight: float = 1.
    crps_weight: float = 1.

    def __post_init__(self):
        if isinstance(self.objective, dict):
            object.__setattr__(self, "objective", MonthlySelectionObjective(**self.objective))
        if (not isinstance(self.objective, MonthlySelectionObjective)
                or type(self.max_evaluations) is not int or self.max_evaluations < 2
                or type(self.local_combinations) is not int or self.local_combinations < 1
                or self.local_combinations > self.max_evaluations
                or any(isinstance(w, bool) or not isinstance(w, (float, int)) or not math.isfinite(w) or w < 0
                       for w in (self.h1_weight, self.cumulative_weight, self.crps_weight))
                or self.h1_weight + self.cumulative_weight <= 0):
            raise ValidationError("objetivo, orçamento ou pesos inválidos para a busca conjunta")
