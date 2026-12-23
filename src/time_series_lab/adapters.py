"""Adaptadores concretos das famílias estudadas nos notebooks."""

from __future__ import annotations

from dataclasses import asdict, replace
import warnings
from typing import Any, Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import theilslopes
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL

from .configured_models import ConfiguredAdapter, effective_fallback, prepare_history
from .selection_config import ConfiguredSpec
from .contracts import (
    AR1Spec,
    ARIMASpec,
    LaggedARIMASpec,
    AdditiveShockScenario,
    BaselineScenario,
    ConstantSpec,
    DampedTrendSpec,
    EmpiricalDistribution,
    EmpiricalLevelSpec,
    ForcedRegimeScenario,
    GARCH11Spec,
    GaussianDistribution,
    GaussianMixtureDistribution,
    IneligibleModelError,
    LocalLinearTrendSpec, EnsembleSpec,
    LocalLevelSpec,
    MedianSpec,
    ModelAdapter,
    ModelCapabilities,
    ModelRun,
    ModelSpec,
    ParameterShiftScenario,
    PredictiveDistribution,
    SimulationScenario,
    TimeSeries,
    TwoRegimeGaussianSpec,
    UnsupportedCapabilityError,
    ValidationError,
)
from .estimation import fit_ar1_ols
from .regime_switching import (
    forecast_regime_probabilities,
    hamilton_filter_gaussian,
)
from .state_space import kalman_filter_local_level
from .volatility import fit_garch11, garch_variance


def balanced_sample(distribution, n_paths, seed):
    """Reduce integration noise without truncating paths or changing their order in time."""
    rng = np.random.default_rng(seed)
    if isinstance(distribution, EmpiricalDistribution):
        paths = distribution.paths
        copies, remainder = divmod(n_paths, len(paths))
        indices = np.concatenate((np.tile(np.arange(len(paths)), copies),
                                  rng.choice(len(paths), remainder, replace=False)))
        return paths[rng.permutation(indices)]
    if isinstance(distribution, GaussianDistribution):
        half = n_paths // 2
        draws = distribution.sample(n_paths - half, seed=seed)
        return np.vstack((draws, 2 * distribution.mean - draws[:half]))
    return distribution.sample(n_paths, seed=seed)


def _validate_horizon_paths(horizon: int, n_paths: int) -> None:
    if horizon < 1 or n_paths < 1:
        raise ValidationError("horizon e n_paths devem ser positivos")


def _post_process_scenario(
    paths: np.ndarray, scenario: SimulationScenario
) -> np.ndarray:
    result = np.asarray(paths, dtype=float).copy()
    if isinstance(scenario, BaselineScenario):
        return result
    if isinstance(scenario, AdditiveShockScenario):
        start = scenario.step - 1
        stop = start + scenario.duration
        if start < 0 or stop > result.shape[1] or scenario.duration < 1:
            raise ValidationError("choque fora do horizonte simulado")
        result[:, start:stop] += scenario.magnitude
        return result
    if isinstance(scenario, (ParameterShiftScenario, ForcedRegimeScenario)):
        raise UnsupportedCapabilityError(
            f"cenário {scenario.name} não é suportado por este adaptador"
        )
    raise UnsupportedCapabilityError("cenário desconhecido")


def _ar1_covariance(phi: float, sigma: float, horizon: int) -> np.ndarray:
    covariance = np.empty((horizon, horizon), dtype=float)
    for i in range(horizon):
        accumulated = sigma**2 * sum(phi ** (2 * k) for k in range(i + 1))
        for j in range(i, horizon):
            covariance[i, j] = covariance[j, i] = phi ** (j - i) * accumulated
    return covariance


def _validate_ar1_state(phi: float, intercept: float, sigma: float, last: float) -> None:
    if not np.isfinite([phi, intercept, sigma, last]).all() or sigma < 0:
        raise IneligibleModelError("parâmetros estimados do AR(1) inválidos para previsão")
    # A few representable steps above unity can come from floating-point OLS.
    if abs(phi) > 1 + 8 * np.finfo(float).eps:
        raise IneligibleModelError(f"AR(1) explosivo para previsão: phi={phi:.8g}, |phi| > 1")


def _is_constant(values: np.ndarray) -> bool:
    return bool(np.all(values == values[0]))


def validate_fit(series: TimeSeries, spec: ModelSpec) -> None:
    """Reject structurally ineligible built-in specs before numerical fitting."""
    values = series.values
    if isinstance(spec, ConstantSpec):
        if not _is_constant(values):
            raise IneligibleModelError("modelo constante exige nível observado invariável")
        return
    if isinstance(spec, EmpiricalLevelSpec):
        return
    if not isinstance(spec, (AR1Spec, ARIMASpec, LocalLevelSpec, GARCH11Spec, TwoRegimeGaussianSpec)):
        return
    if _is_constant(values):
        raise IneligibleModelError("histórico sem variação")
    minimum = 30 if isinstance(spec, GARCH11Spec) else 8 if isinstance(spec, TwoRegimeGaussianSpec) else 4
    if isinstance(spec, ARIMASpec):
        p, d, q = spec.order
        minimum = max(minimum, p + d + q + 3)
    if isinstance(spec, LaggedARIMASpec):
        sp, sd, sq, period = spec.seasonal_order
        lag = max(p + sp * period, q + sq * period, *spec.ar_lags, *spec.ma_lags)
        minimum = max(minimum, 3 * period, lag + d + sd * period + 8)
    if len(values) < minimum:
        raise IneligibleModelError(f"histórico exige ao menos {minimum} observações")
    if isinstance(spec, AR1Spec):
        lagged = values[:-1]
        if spec.include_intercept and np.linalg.matrix_rank(np.column_stack((np.ones_like(lagged), lagged))) < 2:
            raise IneligibleModelError("AR(1) exige variação nos valores defasados")
        if not spec.include_intercept and not np.any(lagged):
            raise IneligibleModelError("AR(1) sem intercepto exige regressor não nulo")
    if isinstance(spec, ARIMASpec) and _is_constant(np.diff(values, n=spec.order[1])):
        raise IneligibleModelError("histórico diferenciado sem variação")
    if isinstance(spec, LaggedARIMASpec) and sd and _is_constant(values[period:] - values[:-period]):
        raise IneligibleModelError("histórico com diferença sazonal invariável")
    if isinstance(spec, TwoRegimeGaussianSpec):
        _, counts = np.unique(values, return_counts=True)
        if len(values) - counts.max() < 2:
            raise IneligibleModelError("dois regimes exigem variação além de uma ocorrência isolada")


def adapter_for(models, spec):
    adapter = models.get(spec.family)
    if isinstance(adapter, EnsembleAdapter):
        adapter = EnsembleAdapter(models)
    if isinstance(spec, ConfiguredSpec):
        return ConfiguredAdapter(adapter, validate_fit, _post_process_scenario)
    return adapter


def operational_spec(engine, series, preferred):
    """Resolve the deployed family using only the history available at this cutoff."""
    if isinstance(preferred, ConfiguredSpec):
        try:
            prepared, _ = prepare_history(series, preferred)
            validate_fit(prepared, preferred.model)
        except IneligibleModelError:
            fallback = effective_fallback(engine, series, preferred)
            if fallback.family not in engine.models.families:
                raise
            return fallback
        return preferred
    if _is_constant(series.values) and "constant" in engine.models.families:
        return ConstantSpec()
    try:
        validate_fit(series, preferred)
    except IneligibleModelError:
        if "empirical_level" not in engine.models.families:
            raise
        return EmpiricalLevelSpec()
    return preferred


class EmpiricalLevelAdapter:
    family = "empirical_level"
    version = "1.0"
    capabilities = ModelCapabilities()

    def fit(self, series, spec):
        if not isinstance(spec, EmpiricalLevelSpec):
            raise ValidationError("EmpiricalLevelAdapter exige EmpiricalLevelSpec")
        return {"values": series.values}, {"nobs": len(series.values), "n_nonzero": int(np.count_nonzero(series.values))}

    def update_state(self, series, run):
        # The empirical distribution has no dynamic state.
        return run.state

    def forecast(self, run, horizon, *, seed):
        _validate_horizon_paths(horizon, 1)
        values = run.state["values"]
        if len(values) == 1:
            return EmpiricalDistribution(np.full((2, horizon), values[0]))
        rng = np.random.default_rng(seed)
        return EmpiricalDistribution(np.column_stack([rng.permutation(values) for _ in range(horizon)]))

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        _validate_horizon_paths(horizon, n_paths)
        paths = np.random.default_rng(seed).choice(run.state["values"], size=(n_paths, horizon))
        return _post_process_scenario(paths, scenario)


class ConstantAdapter:
    family = "constant"
    version = "1.0"
    capabilities = ModelCapabilities()

    def fit(self, series, spec):
        if not isinstance(spec, ConstantSpec):
            raise ValidationError("ConstantAdapter exige ConstantSpec")
        validate_fit(series, spec)
        return {"level": float(series.values[-1])}, {"nobs": len(series.values)}

    def forecast(self, run, horizon, *, seed):
        return EmpiricalDistribution(self.simulate(run, horizon, 2, scenario=BaselineScenario(), seed=seed))

    def update_state(self, series, run):
        return {"level": float(series.values[-1])}

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        _validate_horizon_paths(horizon, n_paths)
        return _post_process_scenario(np.full((n_paths, horizon), run.state["level"]), scenario)


class ResidualBootstrapAdapter:
    version = "1.0"
    capabilities = ModelCapabilities()

    def forecast(self, run, horizon, *, seed):
        return EmpiricalDistribution(self.simulate(
            run, horizon, run.state["simulation_paths"], scenario=BaselineScenario(), seed=seed,
        ))

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        _validate_horizon_paths(horizon, n_paths)
        state = run.state
        steps = np.cumsum(state["damping"] ** np.arange(1, horizon + 1))
        location = state["level"] + state["slope"] * steps
        draws = np.random.default_rng(seed).choice(state["residuals"], size=(n_paths, horizon))
        paths = location + draws
        if not np.isfinite(paths).all():
            raise IneligibleModelError("tendência e resíduos produziram trajetórias não finitas")
        return _post_process_scenario(paths, scenario)

    @staticmethod
    def _state(spec, level, slope, damping, residuals):
        residuals = residuals - residuals.mean()
        return {
            "level": float(level), "slope": float(slope), "damping": damping,
            "residuals": residuals, "simulation_paths": spec.simulation_paths,
        }


class MedianAdapter(ResidualBootstrapAdapter):
    family = "median"

    def fit(self, series, spec):
        if not isinstance(spec, MedianSpec):
            raise ValidationError("MedianAdapter exige MedianSpec")
        if len(series.values) < spec.lookback:
            raise IneligibleModelError(f"mediana exige {spec.lookback} observações")
        values = series.values[-spec.lookback:]
        median = np.median(values)
        return self._state(spec, median, 0.0, 0.0, values - median), {"nobs": len(values)}

    def update_state(self, series, run):
        # The historical median and residual sample are both estimated quantities.
        return run.state


class DampedTrendAdapter(ResidualBootstrapAdapter):
    family = "damped_trend"

    def fit(self, series, spec):
        if not isinstance(spec, DampedTrendSpec):
            raise ValidationError("DampedTrendAdapter exige DampedTrendSpec")
        values = series.values
        period = spec.seasonal_period
        minimum = 2 * period if period is not None else 4
        if len(values) < minimum:
            raise IneligibleModelError(f"tendência exige {minimum} observações de treino")
        time = np.arange(1 - len(values), 1)
        if period is None:
            slope, level, _, _ = theilslopes(values, time)
            residuals = values - (level + slope * time)
        else:
            decomposition = STL(values, period=period, robust=True).fit()
            slope, _, _, _ = theilslopes(decomposition.trend, time)
            level = decomposition.trend[-1]
            residuals = decomposition.resid
        return self._state(spec, level, slope, spec.damping, residuals), {
            "nobs": len(values), "robust_slope": float(slope), "seasonal_period": period,
        }

    def update_state(self, series, run):
        return {**run.state, "level": float(series.values[-1])}


class AR1Adapter:
    family = "ar1"
    version = "1.1"
    capabilities = ModelCapabilities(
        scenarios=("baseline", "additive_shock", "parameter_shift")
    )

    def fit(
        self, series: TimeSeries, spec: ModelSpec
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(spec, AR1Spec):
            raise ValidationError("AR1Adapter exige AR1Spec")
        validate_fit(series, spec)
        intercept = 0.0
        if not spec.include_intercept:
            lagged, response = series.values[:-1], series.values[1:]
            phi = float(lagged @ response / (lagged @ lagged))
            residuals = response - phi * lagged
            sigma = float(np.sqrt(residuals @ residuals / (response.size - 1)))
        else:
            try:
                fit = fit_ar1_ols(series.values)
            except np.linalg.LinAlgError as exc:
                raise IneligibleModelError("regressão AR(1) numericamente singular") from exc
            intercept, phi, sigma, residuals = fit.intercept, fit.phi, fit.sigma, fit.residuals
        state = {
            "intercept": float(intercept),
            "phi": float(phi),
            "sigma": float(sigma),
            "last_value": float(series.values[-1]),
        }
        _validate_ar1_state(phi, intercept, sigma, state["last_value"])
        diagnostics = {
            "nobs": len(series.values) - 1,
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals, ddof=1)),
            "stationary": bool(abs(phi) < 1),
        }
        return state, diagnostics

    def update_state(self, series, run):
        return {**run.state, "last_value": float(series.values[-1])}

    def forecast(
        self, run: ModelRun, horizon: int, *, seed: int
    ) -> PredictiveDistribution:
        if horizon < 1:
            raise ValidationError("horizon deve ser positivo")
        c = float(run.state["intercept"])
        phi = float(run.state["phi"])
        sigma = float(run.state["sigma"])
        last = float(run.state["last_value"])
        _validate_ar1_state(phi, c, sigma, last)
        mean = np.empty(horizon)
        level = last
        for step in range(horizon):
            level = c + phi * level
            mean[step] = level
        if not np.isfinite(mean).all():
            raise IneligibleModelError("média do AR(1) excede a precisão numérica neste horizonte")
        if sigma == 0:
            return EmpiricalDistribution(np.broadcast_to(mean, (2, horizon)))
        try:
            covariance = _ar1_covariance(phi, sigma, horizon)
        except OverflowError as exc:
            raise IneligibleModelError("covariância do AR(1) excede a precisão numérica") from exc
        if not np.isfinite(covariance).all() or np.any(np.diag(covariance) == 0):
            raise IneligibleModelError("variância do AR(1) fora da faixa numérica representável")
        try:
            minimum = np.linalg.eigvalsh(covariance)[0]
        except np.linalg.LinAlgError as exc:
            raise IneligibleModelError("não foi possível decompor a covariância numérica do AR(1)") from exc
        if minimum < -1e-8:
            raise IneligibleModelError("covariância do AR(1) perdeu semidefinição positiva em precisão finita")
        return GaussianDistribution(mean, covariance)

    def simulate(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        *,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        _validate_horizon_paths(horizon, n_paths)
        rng = np.random.default_rng(seed)
        state = dict(run.state)
        c, phi, sigma = state["intercept"], state["phi"], state["sigma"]
        _validate_ar1_state(phi, c, sigma, float(state["last_value"]))
        if isinstance(scenario, ParameterShiftScenario):
            overrides = scenario.overrides
            values = [overrides.get("phi", phi), overrides.get("intercept", c), overrides.get("sigma", sigma)]
            if not np.isfinite(values).all() or abs(values[0]) > 1 + 8 * np.finfo(float).eps or values[2] < 0:
                raise ValidationError("cenário AR(1) exige parâmetros finitos, |phi| <= 1 e sigma >= 0")
        current = np.repeat(float(state["last_value"]), n_paths)
        paths = np.empty((n_paths, horizon))
        for step in range(horizon):
            if isinstance(scenario, ParameterShiftScenario) and step + 1 >= scenario.start_step:
                c = scenario.overrides.get("intercept", c)
                phi = scenario.overrides.get("phi", phi)
                sigma = scenario.overrides.get("sigma", sigma)
            current = c + phi * current + rng.normal(0.0, sigma, n_paths)
            if (
                isinstance(scenario, AdditiveShockScenario)
                and scenario.step <= step + 1 < scenario.step + scenario.duration
            ):
                current = current + scenario.magnitude
            paths[:, step] = current
        if isinstance(scenario, ForcedRegimeScenario):
            raise UnsupportedCapabilityError("AR1 não possui regimes discretos")
        if not np.isfinite(paths).all():
            error = IneligibleModelError if isinstance(scenario, BaselineScenario) else ValidationError
            raise error("simulação AR(1) excede a precisão numérica")
        return paths


class ARIMAAdapter:
    family = "arima"
    version = "1.0"
    capabilities = ModelCapabilities(scenarios=("baseline", "additive_shock"))

    @staticmethod
    def _result(state: Mapping[str, Any], history=None):
        history = np.asarray(state["history"] if history is None else history, dtype=float)
        model = ARIMA(history, order=state["order"], trend=state["trend"],
                      seasonal_order=state.get("seasonal_order", (0, 0, 0, 0)))
        return model.filter(np.asarray(state["parameters"], dtype=float))

    def fit(
        self, series: TimeSeries, spec: ModelSpec
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(spec, ARIMASpec):
            raise ValidationError("ARIMAAdapter exige ARIMASpec")
        seasonal = getattr(spec, "seasonal_order", (0, 0, 0, 0))
        p, d, q = spec.order
        order = (getattr(spec, "ar_lags", ()) or p, d, getattr(spec, "ma_lags", ()) or q)
        trend = spec.trend if spec.trend is not None else ("c" if d + seasonal[1] == 0 else "n")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                result = ARIMA(series.values, order=order, trend=trend, seasonal_order=seasonal).fit()
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise IneligibleModelError("ajuste ARIMA numericamente inválido") from exc
        if not np.isfinite(result.params).all() or not np.isfinite(result.llf):
            raise IneligibleModelError("ajuste ARIMA produziu parâmetros ou verossimilhança não finitos")
        if isinstance(spec, LaggedARIMASpec) and (
            np.any(np.abs(result.arroots) <= 1.) or np.any(np.abs(result.maroots) <= 1.)
        ):
            raise IneligibleModelError("ARIMA de screening fora da região de estabilidade ou invertibilidade")
        state = {
            "history": tuple(float(value) for value in series.values),
            "order": order,
            "trend": trend,
            "parameters": tuple(float(value) for value in result.params),
            "simulation_paths": spec.simulation_paths,
        }
        if seasonal[-1]:
            state["seasonal_order"] = seasonal
        diagnostics = {
            "aic": float(result.aic),
            "aicc": float(result.aicc),
            "nobs": int(result.nobs),
            "bic": float(result.bic),
            "loglikelihood": float(result.llf),
            "converged": bool(result.mle_retvals.get("converged", True)),
        }
        return state, diagnostics

    def update_state(self, series, run):
        # forecast() filters this history with the archived ARIMA coefficients.
        return {**run.state, "history": tuple(float(value) for value in series.values)}

    def forecast(
        self, run: ModelRun, horizon: int, *, seed: int
    ) -> PredictiveDistribution:
        try:
            result = self._result(run.state)
            paths = self._simulate_result(result, horizon, int(run.state["simulation_paths"]), seed=seed)
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise IneligibleModelError("simulação ARIMA numericamente inválida") from exc
        if not np.isfinite(paths).all():
            raise IneligibleModelError("ARIMA produziu trajetórias não finitas")
        return EmpiricalDistribution(paths)

    @staticmethod
    def _simulate_result(result, horizon: int, n_paths: int, *, seed: int | None) -> np.ndarray:
        _validate_horizon_paths(horizon, n_paths)
        values = np.asarray(
            result.simulate(
                nsimulations=horizon,
                repetitions=n_paths,
                anchor="end",
                rng=np.random.default_rng(seed),
            )
        )
        if values.ndim == 3:
            values = values[:, 0, :]
        if values.ndim == 1:
            values = values[:, None]
        return values.T

    def simulate(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        *,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        paths = self._simulate_result(self._result(run.state), horizon, n_paths, seed=seed)
        return _post_process_scenario(paths, scenario)


class LocalLevelAdapter:
    family = "local_level"
    version = "1.0"
    capabilities = ModelCapabilities(
        missing_values=True,
        scenarios=("baseline", "additive_shock", "parameter_shift"),
    )

    def fit(
        self, series: TimeSeries, spec: ModelSpec
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(spec, LocalLevelSpec):
            raise ValidationError("LocalLevelAdapter exige LocalLevelSpec")
        differences = np.diff(series.values)
        if differences.size < 3:
            raise ValidationError("nível local exige ao menos quatro observações")
        gamma0 = float(np.var(differences, ddof=1))
        gamma1 = float(
            np.mean(
                (differences[1:] - differences[1:].mean())
                * (differences[:-1] - differences[:-1].mean())
            )
        )
        observation_variance = max(-gamma1, 1e-8)
        state_variance = max(gamma0 - 2 * observation_variance, 1e-8)
        state, filtered = self._filter(series, spec, state_variance, observation_variance)
        diagnostics = {
            "loglikelihood": filtered.loglikelihood,
            "nobs": int(series.values.size),
        }
        return state, diagnostics

    @staticmethod
    def _filter(series, spec, state_variance, observation_variance):
        filtered = kalman_filter_local_level(
            series.values, initial_mean=float(series.values[0]), initial_variance=spec.initial_variance,
            state_variance=state_variance, observation_variance=observation_variance,
        )
        return {
            "filtered_mean": float(filtered.filtered_mean[-1]),
            "filtered_variance": float(filtered.filtered_variance[-1]),
            "state_variance": state_variance,
            "observation_variance": observation_variance,
        }, filtered

    def update_state(self, series, run):
        return self._filter(series, run.spec, run.state["state_variance"],
                            run.state["observation_variance"])[0]

    def forecast(
        self, run: ModelRun, horizon: int, *, seed: int
    ) -> PredictiveDistribution:
        q = float(run.state["state_variance"])
        r = float(run.state["observation_variance"])
        p = float(run.state["filtered_variance"])
        mean = np.repeat(float(run.state["filtered_mean"]), horizon)
        steps = np.arange(1, horizon + 1)
        covariance = p + q * np.minimum.outer(steps, steps)
        covariance += np.eye(horizon) * r
        return GaussianDistribution(mean, covariance)

    def simulate(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        *,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        _validate_horizon_paths(horizon, n_paths)
        rng = np.random.default_rng(seed)
        q = float(run.state["state_variance"])
        r = float(run.state["observation_variance"])
        latent = rng.normal(
            float(run.state["filtered_mean"]),
            np.sqrt(float(run.state["filtered_variance"])),
            n_paths,
        )
        paths = np.empty((n_paths, horizon))
        for step in range(horizon):
            if isinstance(scenario, ParameterShiftScenario) and step + 1 >= scenario.start_step:
                q = scenario.overrides.get("state_variance", q)
                r = scenario.overrides.get("observation_variance", r)
            latent = latent + rng.normal(0.0, np.sqrt(q), n_paths)
            paths[:, step] = latent + rng.normal(0.0, np.sqrt(r), n_paths)
        return _post_process_scenario(paths, scenario) if not isinstance(
            scenario, ParameterShiftScenario
        ) else paths


class LocalLinearTrendAdapter:
    family = "local_linear_trend"
    version = "1.0"
    capabilities = ModelCapabilities()
    transition = np.array([[1., 1.], [0., 1.]])

    def fit(self, series, spec):
        if not isinstance(spec, LocalLinearTrendSpec):
            raise ValidationError("tendência linear local exige LocalLinearTrendSpec")
        if len(series.values) < 4:
            raise IneligibleModelError("tendência linear local exige quatro observações")
        process = np.diag([spec.level_variance, spec.slope_variance])
        location = np.array([series.values[0], 0.])
        covariance = np.eye(2) * spec.initial_variance
        predicted, variances = [], []
        for step, actual in enumerate(series.values):
            if step:
                location = self.transition @ location
                covariance = self.transition @ covariance @ self.transition.T + process
            variance = covariance[0, 0] + spec.observation_variance
            gain = covariance[:, 0] / variance
            predicted.append(location[0])
            variances.append(variance)
            location += gain * (actual - location[0])
            correction = np.eye(2)
            correction[:, 0] -= gain
            covariance = (correction @ covariance @ correction.T
                          + np.outer(gain, gain) * spec.observation_variance)
        if not np.isfinite(location).all() or not np.isfinite(covariance).all():
            raise IneligibleModelError("estado de Kalman não finito")
        return {"location": location, "covariance": covariance, "predicted": np.array(predicted),
                "innovation_variance": np.array(variances)}, {"nobs": len(predicted), "slope": float(location[1])}

    def forecast(self, run, horizon, *, seed):
        _validate_horizon_paths(horizon, 1)
        spec = run.spec
        steps = np.arange(1, horizon + 1, dtype=float)
        design = np.column_stack((np.ones(horizon), steps))
        # An innovation to the slope at j affects the level at h by (h - j)+.
        slope = np.maximum(steps[:, None] - steps, 0.)
        covariance = design @ run.state["covariance"] @ design.T
        covariance += spec.level_variance * np.minimum.outer(steps, steps)
        covariance += spec.slope_variance * (slope @ slope.T)
        covariance += spec.observation_variance * np.eye(horizon)
        return GaussianDistribution(design @ run.state["location"], covariance)

    def update_state(self, series, run):
        # All variances are specified. fit() only runs the Kalman filter.
        return self.fit(series, run.spec)[0]

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        paths = self.forecast(run, horizon, seed=seed).sample(n_paths, seed=seed)
        return _post_process_scenario(paths, scenario)


class EnsembleAdapter:
    family = "ensemble"
    version = "1.0"
    capabilities = ModelCapabilities()

    def __init__(self, registry=None):
        self.registry = registry

    def _component(self, model):
        if isinstance(model, ConfiguredSpec):
            raise ValidationError("configure a janela e a escala na mistura, fora dos componentes")
        if self.registry is None:
            from .contracts import ModelRegistry
            self.registry = ModelRegistry(built_in_adapters())
        return self.registry.get(model.family)

    def _learn_weights(self, series, spec):
        size = len(spec.models)
        uniform = np.full(size, 1 / size)
        if spec.weights is not None:
            return np.array(spec.weights)
        if not spec.validation_months:
            return uniform
        start = len(series.values) - spec.validation_months
        if start < 4:
            raise IneligibleModelError("treino insuficiente antes da validação da mistura")
        losses = np.zeros(size)
        for origin in range(start, len(series.values)):
            train = replace(series, timestamps=series.timestamps[:origin], values=series.values[:origin])
            for index, model in enumerate(spec.models):
                adapter = self._component(model)
                validate_fit(train, model)
                state, diagnostics = adapter.fit(train, model)
                run = ModelRun("validation", train.series_id, train.revision, train.cutoff,
                               model, adapter.version, state, diagnostics)
                draws = adapter.forecast(run, 1, seed=origin).sample(400, seed=origin + 1)[:, 0]
                ordered = np.sort(draws)
                coefficients = 2 * np.arange(len(draws)) + 1 - len(draws)
                losses[index] += (np.abs(draws - series.values[origin]).mean()
                                  - ordered @ coefficients / len(draws)**2)
        inverse = 1 / np.maximum(losses, 1e-12)
        return (1 - spec.regularization) * inverse / inverse.sum() + spec.regularization * uniform

    def fit(self, series, spec):
        if not isinstance(spec, EnsembleSpec):
            raise ValidationError("mistura exige EnsembleSpec")
        weights = self._learn_weights(series, spec)
        states = []
        for model in spec.models:
            validate_fit(series, model)
            states.append(self._component(model).fit(series, model)[0])
        return {"states": tuple(states), "weights": weights}, {
            "nobs": len(series.values), "weights": weights, "validation_months": spec.validation_months,
        }

    def forecast(self, run, horizon, *, seed):
        paths = self.simulate(run, horizon, run.spec.simulation_paths, scenario=BaselineScenario(), seed=seed)
        return EmpiricalDistribution(paths)

    def update_state(self, series, run):
        states = []
        for model, state in zip(run.spec.models, run.state["states"], strict=True):
            adapter = self._component(model)
            validate_fit(series, model)
            component = replace(run, spec=model, state=state)
            update = getattr(adapter, "update_state", None)
            if update is None:
                return None
            updated = update(series, component)
            if updated is None:
                return None
            states.append(updated)
        return {**run.state, "states": tuple(states)}

    def simulate(self, run, horizon, n_paths, *, scenario, seed):
        _validate_horizon_paths(horizon, n_paths)
        rng = np.random.default_rng(seed)
        weights = run.state["weights"]
        assignments = rng.choice(len(weights), size=n_paths, p=weights)
        paths = np.empty((n_paths, horizon))
        for index, (model, state) in enumerate(zip(run.spec.models, run.state["states"], strict=True)):
            adapter = self._component(model)
            component = replace(run, spec=model, state=state, adapter_version=adapter.version)
            dist = adapter.forecast(component, horizon, seed=int(rng.integers(2**32)))
            mask = assignments == index
            if mask.any():
                paths[mask] = dist.sample(int(mask.sum()), seed=int(rng.integers(2**32)))
        return _post_process_scenario(paths, scenario)



class GARCH11Adapter:
    family = "garch11"
    version = "1.0"
    capabilities = ModelCapabilities(
        scenarios=("baseline", "additive_shock", "parameter_shift")
    )

    def fit(
        self, series: TimeSeries, spec: ModelSpec
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(spec, GARCH11Spec):
            raise ValidationError("GARCH11Adapter exige GARCH11Spec")
        mean = float(np.mean(series.values)) if spec.mean == "constant" else 0.0
        centered = series.values - mean
        try:
            fit = fit_garch11(centered)
        except (ValueError, FloatingPointError) as error:
            raise IneligibleModelError("ajuste GARCH produziu variância inválida") from error
        if not np.isfinite(fit.variance).all():
            raise IneligibleModelError("ajuste GARCH produziu variância não finita")
        state = {
            "omega": fit.omega,
            "alpha": fit.alpha,
            "beta": fit.beta,
            "mean": mean,
            "last_return": float(centered[-1]),
            "last_variance": float(fit.variance[-1]),
            "simulation_paths": spec.simulation_paths,
        }
        diagnostics = {
            "converged": fit.success,
            "persistence": fit.alpha + fit.beta,
            "unconditional_variance": fit.omega / (1 - fit.alpha - fit.beta),
        }
        return state, diagnostics

    def update_state(self, series, run):
        state = run.state
        centered = series.values - state["mean"]
        variance = garch_variance(centered, state["omega"], state["alpha"], state["beta"])
        return {**state, "last_return": float(centered[-1]), "last_variance": float(variance[-1])}

    def _paths(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        _validate_horizon_paths(horizon, n_paths)
        rng = np.random.default_rng(seed)
        omega, alpha, beta = (
            float(run.state["omega"]),
            float(run.state["alpha"]),
            float(run.state["beta"]),
        )
        mean = float(run.state["mean"])
        previous_return = np.repeat(float(run.state["last_return"]), n_paths)
        previous_variance = np.repeat(float(run.state["last_variance"]), n_paths)
        paths = np.empty((n_paths, horizon))
        for step in range(horizon):
            if isinstance(scenario, ParameterShiftScenario) and step + 1 >= scenario.start_step:
                omega = scenario.overrides.get("omega", omega)
                alpha = scenario.overrides.get("alpha", alpha)
                beta = scenario.overrides.get("beta", beta)
            if omega <= 0 or min(alpha, beta) < 0 or alpha + beta >= 1:
                raise ValidationError("mudança de parâmetro torna GARCH inválido")
            variance = omega + alpha * previous_return**2 + beta * previous_variance
            previous_return = np.sqrt(variance) * rng.normal(size=n_paths)
            paths[:, step] = mean + previous_return
            previous_variance = variance
        return _post_process_scenario(paths, scenario) if not isinstance(
            scenario, ParameterShiftScenario
        ) else paths

    def forecast(
        self, run: ModelRun, horizon: int, *, seed: int
    ) -> PredictiveDistribution:
        paths = self._paths(
            run,
            horizon,
            int(run.state["simulation_paths"]),
            BaselineScenario(),
            seed,
        )
        return EmpiricalDistribution(paths)

    def simulate(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        *,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        return self._paths(run, horizon, n_paths, scenario, seed)


def _unpack_markov(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean0 = raw[0]
    means = np.array([mean0, mean0 + np.exp(raw[1])])
    scales = np.exp(raw[2:4])
    p00, p11 = expit(raw[4]), expit(raw[5])
    transition = np.array([[p00, 1 - p00], [1 - p11, p11]])
    return transition, means, scales


class TwoRegimeGaussianAdapter:
    family = "markov_switching"
    version = "1.0"
    capabilities = ModelCapabilities(
        scenarios=("baseline", "additive_shock", "parameter_shift", "forced_regime")
    )

    def fit(
        self, series: TimeSeries, spec: ModelSpec
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        if not isinstance(spec, TwoRegimeGaussianSpec):
            raise ValidationError("TwoRegimeGaussianAdapter exige TwoRegimeGaussianSpec")
        values = series.values
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = max(float(np.std(values)), 1e-3)
        initial = np.array(
            [q25, np.log(max(q75 - q25, 0.2)), np.log(scale / 2), np.log(scale / 2), logit(0.9), logit(0.9)]
        )

        def objective(raw: np.ndarray) -> float:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    transition, means, scales = _unpack_markov(raw)
                    return -hamilton_filter_gaussian(
                        values, transition=transition, means=means, standard_deviations=scales,
                    ).loglikelihood
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return 1e100

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            options={"maxiter": spec.max_iterations},
        )
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                transition, means, scales = _unpack_markov(result.x)
                filtered = hamilton_filter_gaussian(
                    values, transition=transition, means=means, standard_deviations=scales,
                )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            raise IneligibleModelError("ajuste de dois regimes produziu densidade inválida") from error
        state = {
            "transition": transition.tolist(),
            "means": means.tolist(),
            "scales": scales.tolist(),
            "last_probabilities": filtered.filtered_probabilities[-1].tolist(),
        }
        diagnostics = {
            "converged": bool(result.success),
            "loglikelihood": filtered.loglikelihood,
            "message": str(result.message),
        }
        return state, diagnostics

    def update_state(self, series, run):
        state = run.state
        try:
            filtered = hamilton_filter_gaussian(
                series.values, transition=state["transition"], means=state["means"],
                standard_deviations=state["scales"],
            )
        except FloatingPointError as exc:
            raise IneligibleModelError("estado de regimes não finito") from exc
        return {**state, "last_probabilities": filtered.filtered_probabilities[-1].tolist()}

    def forecast(
        self, run: ModelRun, horizon: int, *, seed: int
    ) -> PredictiveDistribution:
        transition = np.asarray(run.state["transition"], dtype=float)
        weights = forecast_regime_probabilities(
            run.state["last_probabilities"], transition, horizon
        )
        return GaussianMixtureDistribution(
            weights,
            np.asarray(run.state["means"], dtype=float),
            np.asarray(run.state["scales"], dtype=float),
            transition,
        )

    def simulate(
        self,
        run: ModelRun,
        horizon: int,
        n_paths: int,
        *,
        scenario: SimulationScenario,
        seed: int | None,
    ) -> np.ndarray:
        _validate_horizon_paths(horizon, n_paths)
        transition = np.asarray(run.state["transition"], dtype=float)
        means = np.asarray(run.state["means"], dtype=float)
        scales = np.asarray(run.state["scales"], dtype=float)
        if isinstance(scenario, ParameterShiftScenario):
            if scenario.start_step != 1:
                raise UnsupportedCapabilityError(
                    "Markov aceita mudança de parâmetro apenas desde o primeiro passo"
                )
            means = np.array([scenario.overrides.get(f"mean_{i}", value) for i, value in enumerate(means)])
            scales = np.array([scenario.overrides.get(f"scale_{i}", value) for i, value in enumerate(scales)])
        rng = np.random.default_rng(seed)
        states = np.empty((n_paths, horizon), dtype=int)
        initial = np.asarray(run.state["last_probabilities"], dtype=float) @ transition
        states[:, 0] = [rng.choice(2, p=initial) for _ in range(n_paths)]
        for step in range(1, horizon):
            if isinstance(scenario, ForcedRegimeScenario) and step + 1 >= scenario.start_step:
                if scenario.regime not in (0, 1):
                    raise ValidationError("regime deve ser 0 ou 1")
                states[:, step] = scenario.regime
            else:
                states[:, step] = [rng.choice(2, p=transition[state]) for state in states[:, step - 1]]
        paths = rng.normal(means[states], scales[states])
        return _post_process_scenario(paths, scenario) if isinstance(
            scenario, (BaselineScenario, AdditiveShockScenario)
        ) else paths


def built_in_adapters() -> tuple[ModelAdapter, ...]:
    return (
        ConstantAdapter(),
        MedianAdapter(),
        DampedTrendAdapter(),
        EmpiricalLevelAdapter(),
        AR1Adapter(),
        ARIMAAdapter(),
        LocalLevelAdapter(),
        LocalLinearTrendAdapter(),
        EnsembleAdapter(),
        GARCH11Adapter(),
        TwoRegimeGaussianAdapter(),
    )


__all__ = [
    "AR1Adapter",
    "ARIMAAdapter",
    "GARCH11Adapter",
    "LocalLevelAdapter",
    "LocalLinearTrendAdapter",
    "EnsembleAdapter",
    "TwoRegimeGaussianAdapter",
    "built_in_adapters",
]
