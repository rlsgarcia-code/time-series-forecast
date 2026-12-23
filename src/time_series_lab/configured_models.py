"""Fold-local training and predictive support for declared marginal candidates."""

from dataclasses import replace

import numpy as np

from .contracts import (
    EmpiricalDistribution, EmpiricalLevelSpec, ConstantSpec, IneligibleModelError,
)
from .selection_config import ConfiguredSpec


def effective_fallback(engine, series, preferred):
    constant = "constant" in engine.models.families and np.all(series.values == series.values[0])
    model = ConstantSpec() if constant else EmpiricalLevelSpec()
    if isinstance(preferred, ConfiguredSpec):
        if preferred.support == "real":
            return model
        return ConfiguredSpec(model, support=preferred.support)
    return model


def prepare_history(series, spec):
    if spec.window is not None and len(series.values) < spec.window:
        raise IneligibleModelError(f"janela exige {spec.window} observações de treino")
    values = series.values[-spec.window:] if spec.window is not None else series.values
    if spec.scale == "log":
        if np.any(values <= 0):
            raise IneligibleModelError("escala log exige observações de treino estritamente positivas")
        values = np.log(values)
    clipped = 0
    if spec.outlier_mad is not None:
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad > 0:
            radius = spec.outlier_mad * 1.4826 * mad
            limited = np.clip(values, median - radius, median + radius)
            clipped = int(np.count_nonzero(limited != values))
            values = limited
    return replace(series, timestamps=series.timestamps[-len(values):], values=values), clipped


def _check_support(paths, support):
    if not np.isfinite(paths).all():
        raise IneligibleModelError("a previsão contém trajetórias não finitas")
    if support == "positive" and np.any(paths <= 0):
        raise IneligibleModelError("a previsão contém trajetórias fora do suporte estritamente positivo")
    if support == "nonnegative" and np.any(paths < 0):
        raise IneligibleModelError("a previsão contém trajetórias fora do suporte não negativo")


class ConfiguredAdapter:
    def __init__(self, adapter, validate_fit, post_process):
        self.adapter = adapter
        self.validate_fit = validate_fit
        self.post_process = post_process
        self.version = f"{adapter.version}+configured.1"

    def fit(self, series, spec):
        if (spec.family == "ensemble" and spec.model.validation_months and spec.outlier_mad is not None):
            raise ValidationError("pesos aprendidos exigem treino sem winsorização global")
        prepared, clipped = prepare_history(series, spec)
        self.validate_fit(prepared, spec.model)
        state, diagnostics = self.adapter.fit(prepared, spec.model)
        return state, {**diagnostics, "training_observations": len(prepared.values),
                       "training_outliers_treated": clipped}

    @staticmethod
    def _inverse(paths, spec):
        if spec.scale == "log":
            with np.errstate(over="ignore", under="ignore"):
                paths = np.exp(paths)
        _check_support(paths, spec.support)
        return paths

    def update_state(self, series, run):
        spec = run.spec
        update = getattr(self.adapter, "update_state", None)
        if update is None or spec.outlier_mad is not None:
            return None
        prepared, _ = prepare_history(series, spec)
        self.validate_fit(prepared, spec.model)
        return update(prepared, replace(run, spec=spec.model))

    def forecast(self, run, horizon, *, seed):
        spec = run.spec
        distribution = self.adapter.forecast(replace(run, spec=spec.model), horizon, seed=seed)
        if spec.scale == "identity" and spec.support == "real":
            return distribution
        if isinstance(distribution, EmpiricalDistribution):
            paths = distribution.paths
        elif spec.scale == "log":
            paths = distribution.sample(600, seed=seed)
        else:
            raise IneligibleModelError(
                "distribuição sem suporte limitado na escala original; declare uma escala apropriada"
            )
        return EmpiricalDistribution(self._inverse(paths, spec))

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        spec = run.spec
        if spec.scale == "identity" and spec.support == "real":
            return self.adapter.simulate(replace(run, spec=spec.model), horizon, n_paths,
                                         scenario=scenario, seed=seed)
        # Apply shocks in the original units, after validating the baseline distribution.
        paths = self.forecast(run, horizon, seed=seed).sample(n_paths, seed=seed)
        paths = self.post_process(paths, scenario)
        _check_support(paths, spec.support)
        return paths
