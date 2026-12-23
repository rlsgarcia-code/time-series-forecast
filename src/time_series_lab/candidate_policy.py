"""Geração explicável e limitada de candidatos a partir da caracterização."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
from statistics import NormalDist
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from .contracts import (
    AR1Spec,
    ARIMASpec,
    ConstantSpec,
    DampedTrendSpec,
    EmpiricalLevelSpec,
    EnsembleSpec,
    GARCH11Spec,
    LaggedARIMASpec,
    LocalLevelSpec,
    LocalLinearTrendSpec,
    MedianSpec,
    ModelSpec,
    SeriesProfile,
    TwoRegimeGaussianSpec,
    ValidationError,
    content_id,
)


CandidateMode = Literal["auto", "always", "never"]
DifferencingMode = Literal["auto", "compare", "never"]


@dataclass(frozen=True)
class CandidateDecision:
    """Uma decisão auditável tomada durante a construção do conjunto candidato."""

    status: Literal["included", "excluded"]
    rule: str
    family: str
    spec: ModelSpec | None
    reason: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    @property
    def specification(self) -> str:
        return repr(self.spec) if self.spec is not None else "—"


@dataclass(frozen=True)
class CandidatePlan:
    """Candidatos propostos junto com a trilha completa de decisão."""

    plan_id: str
    series_id: str
    candidates: tuple[ModelSpec, ...]
    decisions: tuple[CandidateDecision, ...]
    summary: Mapping[str, Any]
    policy: Mapping[str, Any]

    def to_frame(self, *, include_excluded: bool = True) -> pd.DataFrame:
        decisions = (
            self.decisions
            if include_excluded
            else tuple(item for item in self.decisions if item.status == "included")
        )
        return pd.DataFrame(
            [
                {
                    "status": item.status,
                    "rule": item.rule,
                    "family": item.family,
                    "specification": item.specification,
                    "reason": item.reason,
                    "evidence": "; ".join(
                        f"{key}={value}" for key, value in item.evidence.items()
                    ),
                }
                for item in decisions
            ]
        )

    def explain(self) -> str:
        lines = [
            (
                f"Plano {self.plan_id} — série {self.series_id}: "
                f"{len(self.candidates)} candidatos."
            ),
        ]
        if "stationarity_assessment" in self.summary:
            lines.append("Estacionariedade: " + self.summary["stationarity_assessment"]
                         + f"; limite ACF/PACF={self.summary['correlation_threshold']:.3f}.")
        for item in self.decisions:
            symbol = "+" if item.status == "included" else "−"
            lines.append(f"{symbol} {item.specification}: {item.reason}")
        return "\n".join(lines)


@dataclass(frozen=True)
class CandidatePolicy:
    """Converte evidências em hipóteses para backtest, nunca em vencedor automático.

    A política mantém uma grade pequena porque a escolha entre muitos modelos no mesmo
    backtest também pode sobreajustar. A caracterização inclui/exclui hipóteses; o CRPS e os
    guardrails continuam responsáveis pela seleção final.
    """

    significance_level: float = 0.05
    max_ar_order: int = 2
    max_ma_order: int = 2
    max_total_order: int = 3
    max_candidates: int | None = 14
    differencing: DifferencingMode = "auto"
    garch: CandidateMode = "auto"
    markov_switching: CandidateMode = "auto"
    minimum_garch_observations: int = 40
    # Dois regimes gaussianos têm 6 parâmetros livres: 2 médias, 2 escalas e
    # 2 probabilidades de transição. Seis observações por parâmetro dão 36.
    minimum_markov_observations: int = 36
    change_ratio_threshold: float = 0.15
    simulation_paths: int = 300
    exhaustive: bool = False
    expand_lags: bool = False

    @classmethod
    def full_catalog(cls):
        """Monthly quickstart defaults, without a candidate budget."""
        return cls(max_candidates=None, exhaustive=True, expand_lags=True)

    def __post_init__(self) -> None:
        if not 0 < self.significance_level < 0.5:
            raise ValidationError("significance_level deve estar entre 0 e 0.5")
        if self.max_ar_order < 1 or self.max_ma_order < 1:
            raise ValidationError("ordens AR/MA máximas devem ser positivas")
        if self.max_total_order < 1 or (self.max_candidates is not None and self.max_candidates < 4):
            raise ValidationError("limites da política de candidatos são inválidos")
        if self.differencing not in {"auto", "compare", "never"}:
            raise ValidationError("differencing deve ser auto, compare ou never")
        if self.garch not in {"auto", "always", "never"}:
            raise ValidationError("garch deve ser auto, always ou never")
        if self.markov_switching not in {"auto", "always", "never"}:
            raise ValidationError("markov_switching deve ser auto, always ou never")
        if self.minimum_garch_observations < 30:
            raise ValidationError("GARCH exige mínimo de ao menos 30 observações")
        if self.minimum_markov_observations < 20:
            raise ValidationError("mínimo de Markov switching é muito pequeno")
        if self.change_ratio_threshold < 0 or self.simulation_paths < 100:
            raise ValidationError("limiar de mudança/simulações inválido")

    def propose(
        self,
        profile: SeriesProfile,
        *,
                        series_kind: str = "level",
        available_families: Sequence[str] = (
            "constant", "empirical_level", "median", "damped_trend", "ar1", "arima",
            "local_level", "local_linear_trend", "ensemble", "garch11", "markov_switching",
        ),
    ) -> CandidatePlan:
        if series_kind not in {"level", "returns"}:
            raise ValidationError("series_kind deve ser level ou returns")

        available = set(available_families)
        if self.exhaustive:
            plan = self.catalog_plan(profile.series_id, available, series_kind=series_kind)
            additions = self.lag_candidates(profile.values) if "arima" in available else ()
            if not additions:
                return plan
            specs = (*plan.candidates, *(decision.spec for decision in additions))
            return CandidatePlan(content_id("candidate_plan", (profile.series_id, specs, self)),
                                 profile.series_id, specs, (*plan.decisions, *additions),
                                 {**plan.summary, "candidate_count": len(specs)}, plan.policy)
        if profile.suggested_models in (("constant",), ("empirical_level",)):
            spec = ConstantSpec() if profile.suggested_models == ("constant",) else EmpiricalLevelSpec()
            if spec.family not in available:
                raise ValidationError(f"adaptador {spec.family} não está registrado no motor")
            reason = profile.evidence[0].interpretation
            decision = CandidateDecision("included", "limited_history", spec.family, spec, reason, {})
            return CandidatePlan(
                content_id("candidate_plan", (profile.series_id, spec, profile.nobs, self)),
                profile.series_id, (spec,), (decision,),
                {"series_kind": series_kind, "candidate_count": 1, "candidate_budget": self.max_candidates},
                asdict(self),
            )
        decisions: list[CandidateDecision] = []
        candidates: list[ModelSpec] = []
        seen: set[ModelSpec] = set()

        threshold = NormalDist().inv_cdf(1 - self.significance_level / 2) / np.sqrt(
            profile.nobs
        )
        stationarity = self._stationarity_assessment(profile)
        level_p = self._suggested_order(profile.pacf, self.max_ar_order, threshold)
        level_q = self._suggested_order(profile.acf, self.max_ma_order, threshold)
        difference_p = self._suggested_order(
            profile.differenced_pacf, self.max_ar_order, threshold
        )
        difference_q = self._suggested_order(
            profile.differenced_acf, self.max_ma_order, threshold
        )
        serial_memory = profile.ljung_box_pvalue < self.significance_level

        common_evidence = {
            "nobs": profile.nobs,
            "adf_pvalue": round(profile.adf_pvalue, 5),
            "kpss_pvalue": round(profile.kpss_pvalue, 5),
        }

        def add(
            spec: ModelSpec,
            *,
            rule: str,
            reason: str,
            evidence: Mapping[str, Any] | None = None,
        ) -> None:
            if spec in seen:
                return
            seen.add(spec)
            family = spec.family
            details = dict(evidence or {})
            if family not in available:
                decisions.append(
                    CandidateDecision(
                        "excluded",
                        "adapter_unavailable",
                        family,
                        spec,
                        f"adaptador {family} não está registrado no motor",
                        details,
                    )
                )
                return
            if self.max_candidates is not None and len(candidates) >= self.max_candidates:
                decisions.append(
                    CandidateDecision(
                        "excluded",
                        "candidate_budget",
                        family,
                        spec,
                        f"orçamento de {self.max_candidates} candidatos atingido",
                        details,
                    )
                )
                return
            candidates.append(spec)
            decisions.append(
                CandidateDecision("included", rule, family, spec, reason, details)
            )

        def exclude(
            *,
            rule: str,
            family: str,
            spec: ModelSpec | None,
            reason: str,
            evidence: Mapping[str, Any] | None = None,
        ) -> None:
            decisions.append(
                CandidateDecision(
                    "excluded", rule, family, spec, reason, dict(evidence or {})
                )
            )

        if profile.summary.get("zero_fraction", 0.0) >= 0.5 and "empirical_level" in available:
            add(
                EmpiricalLevelSpec(), rule="intermittent_benchmark",
                reason="ao menos metade dos realizados é zero; baseline preserva a massa observada em zero",
                evidence={"zero_fraction": profile.summary["zero_fraction"]},
            )

        # Benchmarks simples permanecem mesmo quando a caracterização é ambígua.
        add(
            ARIMASpec(order=(0, 0, 0), simulation_paths=self.simulation_paths),
            rule="mean_baseline",
            reason="baseline sem memória; mede se dinâmica adicional realmente ajuda",
            evidence={"stationarity": stationarity},
        )
        add(
            AR1Spec(),
            rule="transparent_ar1_baseline",
            reason="benchmark autoregressivo analítico e interpretável",
            evidence={"lag1_pacf": round(profile.pacf[1], 4)},
        )
        add(
            LocalLevelSpec(),
            rule="state_space_baseline",
            reason=(
                "nível latente é plausível diante de tendência/quebra/não estacionariedade"
                if stationarity != "stationary"
                or profile.summary["trend_strength"] >= 1
                or profile.change_improvement_ratio >= self.change_ratio_threshold
                else "benchmark de estado-espaço para nível lentamente variável"
            ),
            evidence={
                "trend_strength": round(profile.summary["trend_strength"], 4),
                "change_ratio": round(profile.change_improvement_ratio, 4),
            },
        )

        # Grade d=0: primeira ordem sempre; ordens maiores só com barras significativas.
        level_p = max(1, level_p if serial_memory else 1)
        level_q = max(1, level_q if serial_memory else 1)
        level_evidence = {
            **common_evidence,
            "pacf_order_signal": level_p,
            "acf_order_signal": level_q,
            "correlation_threshold": round(threshold, 4),
        }
        # Primeiro reservamos espaço para a grade mínima e para famílias especializadas.
        self._add_arima_grid(
            add,
            d=0,
            max_p=1,
            max_q=1,
            rule="level_acf_pacf",
            reason_prefix="ACF/PACF do nível propõem",
            evidence=level_evidence,
        )

        use_difference = self.differencing == "compare" or (
            self.differencing == "auto" and stationarity != "stationary"
        )
        if use_difference:
            difference_p = max(1, difference_p)
            difference_q = max(1, difference_q)
            difference_evidence = {
                **common_evidence,
                "stationarity": stationarity,
                "differenced_pacf_order_signal": difference_p,
                "differenced_acf_order_signal": difference_q,
            }
            self._add_arima_grid(
                add,
                d=1,
                max_p=1,
                max_q=1,
                rule="differenced_acf_pacf",
                reason_prefix="ADF/KPSS e ACF/PACF da diferença propõem",
                evidence=difference_evidence,
            )
        else:
            reason = (
                "diferenciação desabilitada pela política"
                if self.differencing == "never"
                else "ADF e KPSS são compatíveis com estacionariedade; d=1 foi podado"
            )
            exclude(
                rule="differencing_gate",
                family="arima",
                spec=ARIMASpec(
                    order=(0, 1, 0), simulation_paths=self.simulation_paths
                ),
                reason=reason,
                evidence=common_evidence,
            )

        self._consider_garch(
            profile, series_kind, available, add, exclude
        )
        self._consider_markov(profile, available, add, exclude)

        # Só depois das famílias especializadas usamos o restante do orçamento
        # para ordens 2 sugeridas pelas correlações.
        if level_p > 1 or level_q > 1:
            self._add_arima_grid(
                add,
                d=0,
                max_p=level_p,
                max_q=level_q,
                rule="level_acf_pacf",
                reason_prefix="ACF/PACF do nível propõem",
                evidence=level_evidence,
            )
        if use_difference and (difference_p > 1 or difference_q > 1):
            self._add_arima_grid(
                add,
                d=1,
                max_p=difference_p,
                max_q=difference_q,
                rule="differenced_acf_pacf",
                reason_prefix="ADF/KPSS e ACF/PACF da diferença propõem",
                evidence=difference_evidence,
            )

        summary = {
            "stationarity_assessment": stationarity,
            "correlation_threshold": float(threshold),
            "level_ar_order_signal": level_p,
            "level_ma_order_signal": level_q,
            "differenced_ar_order_signal": difference_p,
            "differenced_ma_order_signal": difference_q,
            "series_kind": series_kind,
            "candidate_count": len(candidates),
            "candidate_budget": self.max_candidates,
        }
        policy_snapshot = asdict(self)
        plan_payload = {
            "series_id": profile.series_id,
            "candidates": tuple(candidates),
            "decisions": tuple(decisions),
            "summary": summary,
            "policy": policy_snapshot,
        }
        return CandidatePlan(
            plan_id=content_id("candidate_plan", plan_payload),
            series_id=profile.series_id,
            candidates=tuple(candidates),
            decisions=tuple(decisions),
            summary=summary,
            policy=policy_snapshot,
        )

    def catalog_plan(self, series_id, available_families, *, series_kind="level"):
        available = set(available_families)
        paths = self.simulation_paths
        empirical, local = EmpiricalLevelSpec(), LocalLevelSpec()
        specs = (
            ConstantSpec(), empirical, MedianSpec(simulation_paths=paths),
            DampedTrendSpec(simulation_paths=paths),
            DampedTrendSpec(seasonal_period=12, simulation_paths=paths),
            AR1Spec(), local, LocalLinearTrendSpec(),
            GARCH11Spec(mean="constant", simulation_paths=paths), TwoRegimeGaussianSpec(),
            *(ARIMASpec(order=(p, d, q), simulation_paths=paths)
              for d, p, q in product(range(2), range(self.max_ar_order + 1), range(self.max_ma_order + 1))
              if p + q <= self.max_total_order),
        )
        if {"empirical_level", "local_level"} <= available:
            specs += (EnsembleSpec((empirical, local), simulation_paths=paths),)
        candidates = tuple(spec for spec in specs if spec.family in available)
        decisions = [
            CandidateDecision("included" if spec.family in available else "excluded", "full_catalog",
                              spec.family, spec, "candidato do catálogo completo" if spec.family in available
                              else "adaptador não registrado no motor", {})
            for spec in specs
        ]
        families = {spec.family for spec in specs} | {"ensemble"}
        decisions.extend(CandidateDecision("excluded", "no_default_spec", family, None,
                                           "adaptador externo exige uma especificação explícita", {})
                         for family in sorted(available - families))
        if "ensemble" in available and not {"empirical_level", "local_level"} <= available:
            decisions.append(CandidateDecision("excluded", "adapter_unavailable", "ensemble", None,
                                               "mistura padrão exige nível empírico e nível local", {}))
        if not candidates:
            raise ValidationError("catálogo sem especificações registradas; declare os modelos por entrada")
        summary = {"series_kind": series_kind, "candidate_count": len(candidates), "candidate_budget": None}
        return CandidatePlan(content_id("candidate_plan", (series_id, candidates, self)), series_id,
                             candidates, tuple(decisions), summary, asdict(self))

    def lag_candidates(self, values):
        """Propose a few additions using only the supplied training prefix."""
        from .diagnostics import _acf_tuple, _pacf_tuple

        n = len(values)
        if not self.expand_lags or n < 18 or np.ptp(values) == 0:
            return ()
        time = np.arange(n, dtype=float)
        trend = np.polyval(np.polyfit(time, values, 1), time)
        detrended = values - trend
        diff = np.diff(values)
        quantile = NormalDist().inv_cdf(1 - self.significance_level / 2)
        decisions = []

        def add(spec, rule, reason, evidence):
            decisions.append(CandidateDecision("included", rule, spec.family, spec, reason, evidence))

        for values_view, label, d in ((detrended, "sem tendência linear", 0), (diff, "primeira diferença", 1)):
            limit = min(24, len(values_view) // 3 - 1)
            threshold = quantile / np.sqrt(len(values_view))
            selected_lags = {}
            for kind, coefficients in (("PACF", _pacf_tuple(values_view, limit)),
                                       ("ACF", _acf_tuple(values_view, limit))):
                core = self.max_ar_order if kind == "PACF" else self.max_ma_order
                peaks = [lag for lag in range(core + 1, len(coefficients))
                         if abs(coefficients[lag]) > threshold
                         and abs(coefficients[lag]) >= abs(coefficients[lag - 1])
                         and (lag == limit or abs(coefficients[lag]) >= abs(coefficients[lag + 1]))]
                if not peaks:
                    continue
                lag = max(peaks, key=lambda step: abs(coefficients[step]))
                lags = (1, lag) if abs(coefficients[1]) > threshold else (lag,)
                selected_lags[kind] = lags
                spec = LaggedARIMASpec(order=(0, d, 0), trend="ct" if d == 0 else None,
                                       simulation_paths=self.simulation_paths,
                                       **{"ar_lags" if kind == "PACF" else "ma_lags": lags})
                add(spec, "screening_lag", f"{kind} {label} sugere lags {', '.join(map(str, lags))}",
                    {"lag": lag, "coeficiente": round(coefficients[lag], 3),
                     "limiar": round(threshold, 3), "pares": len(values_view) - lag})
            if len(selected_lags) == 2:
                add(LaggedARIMASpec(order=(0, d, 0), trend="ct" if d == 0 else None,
                                    simulation_paths=self.simulation_paths,
                                    ar_lags=selected_lags["PACF"], ma_lags=selected_lags["ACF"]),
                    "screening_lag", f"ACF e PACF {label} sustentam testar termos AR e MA juntos",
                    {"lags AR": selected_lags["PACF"], "lags MA": selected_lags["ACF"],
                     "limiar": round(threshold, 3)})

        # Require a peak and corroboration at its first harmonic. Search
        # periods with at least three cycles, without assuming an annual lag.
        maximum = min(24, n // 3)
        correlations = _acf_tuple(detrended, 2 * maximum)
        threshold = quantile / np.sqrt(n)
        periods = [period for period in range(2, maximum + 1)
                   if correlations[period] > threshold and correlations[2 * period] > threshold
                   and correlations[period] > correlations[period - 1]
                   and correlations[period] >= correlations[period + 1]]
        if periods:
            period = max(periods, key=lambda step: correlations[step] + correlations[2 * step])
            evidence = {"período": period, "ACF no período": round(correlations[period], 3),
                        "ACF no dobro": round(correlations[2 * period], 3),
                        "limiar": round(threshold, 3), "ciclos completos": n // period}
            add(LaggedARIMASpec(order=(1, 0, 0), seasonal_order=(1, 0, 0, period), trend="ct",
                                simulation_paths=self.simulation_paths),
                "screening_seasonal", f"Picos repetidos na ACF sem tendência sugerem período de {period} meses",
                evidence)
        return tuple(decisions)

    def _stationarity_assessment(self, profile: SeriesProfile) -> str:
        if not (
            np.isfinite(profile.adf_pvalue) and np.isfinite(profile.kpss_pvalue)
        ):
            return "ambiguous"
        adf_rejects_unit_root = (
            profile.adf_pvalue < self.significance_level
        )
        kpss_does_not_reject = (
            profile.kpss_pvalue > self.significance_level
        )
        if adf_rejects_unit_root and kpss_does_not_reject:
            return "stationary"
        if not adf_rejects_unit_root and not kpss_does_not_reject:
            return "nonstationary"
        return "ambiguous"

    @staticmethod
    def _suggested_order(
        correlations: Sequence[float], maximum: int, threshold: float
    ) -> int:
        significant = [
            lag
            for lag in range(1, min(maximum, len(correlations) - 1) + 1)
            if abs(correlations[lag]) > threshold
        ]
        return max(significant, default=0)

    def _add_arima_grid(
        self,
        add,
        *,
        d: int,
        max_p: int,
        max_q: int,
        rule: str,
        reason_prefix: str,
        evidence: Mapping[str, Any],
    ) -> None:
        orders: list[tuple[int, int, int]] = [(1, d, 0), (0, d, 1), (1, d, 1)]
        if d == 1:
            orders.insert(0, (0, 1, 0))
        orders.extend((p, d, 0) for p in range(2, max_p + 1))
        orders.extend((0, d, q) for q in range(2, max_q + 1))
        orders.extend(
            (p, d, q)
            for p in range(1, max_p + 1)
            for q in range(1, max_q + 1)
            if p + q <= self.max_total_order
        )
        for order in dict.fromkeys(orders):
            add(
                ARIMASpec(order=order, simulation_paths=self.simulation_paths),
                rule=rule,
                reason=f"{reason_prefix} ARIMA{order}",
                evidence=evidence,
            )

    def _consider_garch(self, profile, series_kind, available, add, exclude) -> None:
        spec = GARCH11Spec(mean="constant", simulation_paths=max(500, self.simulation_paths))
        evidence = {
            "series_kind": series_kind,
            "arch_lm_pvalue": round(profile.arch_lm_pvalue, 5),
            "nobs": profile.nobs,
        }
        if self.garch == "never":
            exclude(rule="garch_gate", family="garch11", spec=spec,
                    reason="GARCH desabilitado pela política", evidence=evidence)
        elif self.garch == "auto" and series_kind != "returns":
            exclude(rule="garch_gate", family="garch11", spec=spec,
                    reason="GARCH automático exige SERIES_KIND='returns'", evidence=evidence)
        elif profile.nobs < self.minimum_garch_observations:
            exclude(rule="garch_gate", family="garch11", spec=spec,
                    reason=f"GARCH exige ao menos {self.minimum_garch_observations} observações",
                    evidence=evidence)
        elif self.garch == "auto" and (
            not np.isfinite(profile.arch_lm_pvalue)
            or profile.arch_lm_pvalue >= self.significance_level
        ):
            exclude(rule="garch_gate", family="garch11", spec=spec,
                    reason="ARCH-LM não indica volatilidade condicional", evidence=evidence)
        else:
            add(spec, rule="conditional_variance",
                reason="retornos e ARCH-LM sustentam testar variância GARCH",
                evidence=evidence)

    def _consider_markov(self, profile, available, add, exclude) -> None:
        spec = TwoRegimeGaussianSpec(max_iterations=200)
        evidence = {
            "change_ratio": round(profile.change_improvement_ratio, 5),
            "threshold": self.change_ratio_threshold,
            "nobs": profile.nobs,
            "free_parameters": 6,
            "observations_per_parameter": round(profile.nobs / 6, 2),
        }
        if self.markov_switching == "never":
            exclude(rule="markov_gate", family="markov_switching", spec=spec,
                    reason="Markov switching desabilitado pela política", evidence=evidence)
        elif profile.nobs < self.minimum_markov_observations:
            exclude(rule="markov_gate", family="markov_switching", spec=spec,
                    reason=f"Markov switching exige ao menos {self.minimum_markov_observations} observações",
                    evidence=evidence)
        elif self.markov_switching == "auto" and (
            profile.change_improvement_ratio < self.change_ratio_threshold
        ):
            exclude(rule="markov_gate", family="markov_switching", spec=spec,
                    reason="sinal de mudança estrutural abaixo do limiar", evidence=evidence)
        else:
            short_sample_note = (
                "; amostra curta: interpretar a hipótese de regimes como exploratória"
                if profile.nobs < 80
                else ""
            )
            add(spec, rule="regime_signal",
                reason=(
                    "sinal de quebra e razão observações/parâmetro sustentam testar dois regimes"
                    + short_sample_note
                ),
                evidence=evidence)
