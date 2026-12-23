"""Grafo pequeno para composição probabilística de séries previstas e conhecidas.

O módulo não ajusta modelos. Ele representa expressões, avalia matrizes de
trajetórias e estima a dependência usada pelo :class:`ForecastEngine`.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from heapq import heappop, heappush
import logging
from multiprocessing import get_context
from os import getpid
from pickle import PicklingError, dumps
from time import perf_counter
from typing import Any, Callable, Literal, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

from .adapters import adapter_for, balanced_sample, operational_spec
from .composition_selection import central_challengers, central_metrics, forecast_impact
from .common_factor import (
    CommonFactorPolicy, factor_distribution, factor_mean, factor_paths, fit_common_factor, mark_factor_fit, reconstruct_levels, validate_factor_specs,
)
from .configured_models import effective_fallback
from .calendar_metrics import calendar_slice, cumulative_errors
from .execution_trace import event, execution_field, timed
from .selection_config import JointSearchPolicy, ConfiguredSpec, InputCandidatePolicy, MonthlySelectionObjective
from .candidate_policy import CandidatePolicy
from .contracts import (
    BacktestConfig,
    AR1Spec,
    ConstantSpec,
    EmpiricalDistribution,
    GaussianDistribution,
    EmpiricalLevelSpec,
    IneligibleModelError,
    LocalLevelSpec,
    ModelRun,
    ModelSpec,
    PredictiveDistribution,
    TimeSeries,
    ValidationError,
    content_id,
    pit_probability,
    utc_now,
)


FloatArray = NDArray[np.float64]
VariableMode = Literal["forecast", "known", "constant", "scenario"]
DependencyMode = Literal["residual_copula", "independent"]


def _readonly_matrix(values: Any, *, name: str) -> FloatArray:
    result = np.asarray(values, dtype=float).copy()
    if result.ndim != 2 or np.any(~np.isfinite(result)):
        raise ValidationError(f"{name} deve ser uma matriz bidimensional finita")
    result.setflags(write=False)
    return result


def _source_signature(mode: VariableMode, source: Any) -> Mapping[str, Any]:
    if mode == "constant":
        return {"value": float(source)}
    if mode == "scenario":
        return {"scenarios": tuple(sorted(str(key) for key in source))}
    return {}


@dataclass(frozen=True, eq=False)
class ForecastVariable:
    """Uma folha ou expressão imutável do grafo probabilístico.

    ``source`` e a função privada existem somente em memória. O identificador
    estrutural usa nomes, modos, operadores e versões, nunca serializa o código.
    """

    kind: Literal["leaf", "operator", "transform"]
    name: str
    mode: VariableMode | None = None
    source: Any = field(default=None, repr=False, compare=False)
    vintages: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    operator: str | None = None
    operands: tuple["ForecastVariable", ...] = ()
    transform_version: str | None = None
    function: Callable[..., Any] | None = field(default=None, repr=False, compare=False)
    expression_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValidationError("nome da variável/transformação não pode ser vazio")
        if self.kind == "leaf":
            if self.mode not in {"forecast", "known", "constant", "scenario"}:
                raise ValidationError("modo de variável inválido")
            payload = {
                "kind": "leaf",
                "name": self.name,
                "mode": self.mode,
                **_source_signature(self.mode, self.source),
            }
        elif self.kind == "operator":
            if self.operator not in {"add", "sub", "mul", "div", "neg", "pow"}:
                raise ValidationError("operador de composição inválido")
            expected = 1 if self.operator == "neg" else 2
            if len(self.operands) != expected:
                raise ValidationError("quantidade inválida de operandos")
            payload = {
                "kind": "operator",
                "operator": self.operator,
                "operands": tuple(item.expression_id for item in self.operands),
            }
        elif self.kind == "transform":
            if self.function is None or not self.transform_version or not self.operands:
                raise ValidationError("transformação exige função, versão e entradas")
            payload = {
                "kind": "transform",
                "name": self.name,
                "version": self.transform_version,
                "operands": tuple(item.expression_id for item in self.operands),
            }
        else:
            raise ValidationError("tipo de nó inválido")
        object.__setattr__(self, "expression_id", content_id("expression", payload))

    @classmethod
    def leaf(
        cls,
        name: str,
        *,
        mode: VariableMode,
        source: Any,
        vintages: pd.DataFrame | None = None,
    ) -> "ForecastVariable":
        return cls("leaf", name, mode=mode, source=source, vintages=vintages)

    @classmethod
    def transform(
        cls,
        name: str,
        function: Callable[..., Any],
        operands: Sequence["ForecastVariable"],
        *,
        version: str,
    ) -> "ForecastVariable":
        return cls(
            "transform",
            name,
            operands=tuple(operands),
            transform_version=version,
            function=function,
        )

    def _binary(self, other: Any, operator: str) -> "ForecastVariable":
        right = _coerce_variable(other)
        return ForecastVariable(
            "operator",
            operator,
            operator=operator,
            operands=(self, right),
        )

    def __add__(self, other: Any) -> "ForecastVariable":
        return self._binary(other, "add")

    def __radd__(self, other: Any) -> "ForecastVariable":
        return _coerce_variable(other)._binary(self, "add")

    def __sub__(self, other: Any) -> "ForecastVariable":
        return self._binary(other, "sub")

    def __rsub__(self, other: Any) -> "ForecastVariable":
        return _coerce_variable(other)._binary(self, "sub")

    def __mul__(self, other: Any) -> "ForecastVariable":
        return self._binary(other, "mul")

    def __rmul__(self, other: Any) -> "ForecastVariable":
        return _coerce_variable(other)._binary(self, "mul")

    def __truediv__(self, other: Any) -> "ForecastVariable":
        return self._binary(other, "div")

    def __rtruediv__(self, other: Any) -> "ForecastVariable":
        return _coerce_variable(other)._binary(self, "div")

    def __neg__(self) -> "ForecastVariable":
        return ForecastVariable("operator", "neg", operator="neg", operands=(self,))

    def __pow__(self, exponent: Any) -> "ForecastVariable":
        if not np.isscalar(exponent) or not np.isfinite(float(exponent)):
            raise ValidationError("a potência deve usar expoente escalar finito")
        return self._binary(float(exponent), "pow")

    def to_payload(self) -> Mapping[str, Any]:
        """Referência segura: deliberadamente não revela a árvore nem a função."""
        return {"expression_id": self.expression_id, "name": self.name}


def _coerce_variable(value: Any) -> ForecastVariable:
    if isinstance(value, ForecastVariable):
        return value
    if np.isscalar(value) and np.isfinite(float(value)):
        scalar = float(value)
        return ForecastVariable.leaf(
            f"constant:{scalar.hex()}", mode="constant", source=scalar
        )
    raise ValidationError("operandos devem ser ForecastVariable ou escalares finitos")


@dataclass(frozen=True)
class CompositionPolicy:
    preselect_top_k: int = 2
    max_combinations: int = 32
    dependency: DependencyMode = "residual_copula"
    min_paired_errors: int = 12
    n_backtest_paths: int = 600
    confidence: float = 0.95
    coverage_range: tuple[float, float] | None = (0.80, 1.0)
    shrinkage: float | Literal["auto"] = "auto"
    output_weights: Mapping[str, float] = field(default_factory=dict)
    allow_noncausal_known: bool = False
    store_backtest_rows: bool = False
    max_dependency_errors: int | None = None
    common_factor: CommonFactorPolicy | None = None
    joint_search: JointSearchPolicy | None = None
    store_backtest_paths: bool = False

    def __post_init__(self) -> None:
        if type(self.store_backtest_paths) is not bool:
            raise ValidationError("store_backtest_paths deve ser booleano")
        if isinstance(self.common_factor, Mapping):
            object.__setattr__(self, "common_factor", CommonFactorPolicy(**self.common_factor))
        if self.common_factor is not None and not isinstance(self.common_factor, CommonFactorPolicy):
            raise ValidationError("common_factor exige CommonFactorPolicy")
        if isinstance(self.joint_search, Mapping):
            object.__setattr__(self, "joint_search", JointSearchPolicy(**self.joint_search))
        if self.joint_search is not None and (
            not isinstance(self.joint_search, JointSearchPolicy) or self.common_factor is None
            or self.common_factor.extractor != "pca" or self.common_factor.variant is not None
        ):
            raise ValidationError("a busca conjunta exige um fator PCA sem configuração fixa")
        if self.preselect_top_k < 1 or self.max_combinations < 1:
            raise ValidationError("limites de pré-seleção/composição devem ser positivos")
        if self.dependency not in {"residual_copula", "independent"}:
            raise ValidationError("dependency deve ser residual_copula ou independent")
        if self.min_paired_errors < 3 or self.n_backtest_paths < 100:
            raise ValidationError("dependência exige >=3 pares e backtest >=100 caminhos")
        if self.max_dependency_errors is not None and self.max_dependency_errors < 1:
            raise ValidationError("max_dependency_errors deve ser positivo")
        if not 0 < self.confidence < 1:
            raise ValidationError("confidence deve estar em (0,1)")
        if self.coverage_range is not None:
            low, high = self.coverage_range
            if not 0 <= low <= high <= 1:
                raise ValidationError("coverage_range inválido")
        if self.shrinkage != "auto" and not 0 <= float(self.shrinkage) <= 1:
            raise ValidationError("shrinkage deve ser auto ou pertencer a [0,1]")
        if any(value <= 0 for value in self.output_weights.values()):
            raise ValidationError("pesos das saídas devem ser positivos")
        object.__setattr__(self, "output_weights", dict(self.output_weights))


@dataclass(frozen=True)
class DependencyDiagnostics:
    variable_names: tuple[str, ...]
    correlation: FloatArray
    paired_errors: int
    shrinkage: float
    fallback: bool
    reason: str
    realized_rank_correlation: FloatArray | None = None

    def __post_init__(self) -> None:
        correlation = _readonly_matrix(self.correlation, name="correlation")
        if correlation.shape != (len(self.variable_names), len(self.variable_names)):
            raise ValidationError("correlation incompatível com variable_names")
        object.__setattr__(self, "correlation", correlation)
        if self.realized_rank_correlation is not None:
            realized = _readonly_matrix(
                self.realized_rank_correlation, name="realized_rank_correlation"
            )
            object.__setattr__(self, "realized_rank_correlation", realized)

    def to_payload(self) -> Mapping[str, Any]:
        return {
            "variable_names": self.variable_names,
            "correlation": self.correlation,
            "paired_errors": self.paired_errors,
            "shrinkage": self.shrinkage,
            "fallback": self.fallback,
            "reason": self.reason,
            "realized_rank_correlation": self.realized_rank_correlation,
        }


@dataclass(frozen=True)
class CompositionRun:
    composition_run_id: str
    expression_ids: Mapping[str, str]
    selected_model_runs: Mapping[str, str]
    selected_specs: Mapping[str, ModelSpec]
    input_revisions: Mapping[str, int]
    metrics: Mapping[str, float]
    scores: tuple[Mapping[str, Any], ...]
    dependency: DependencyDiagnostics
    causal: bool
    created_at: datetime = field(default_factory=utc_now)
    rejections: tuple[Mapping[str, Any], ...] = ()
    search_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    backtest_rows: tuple[Mapping[str, Any], ...] = ()
    common_factor: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "expression_ids",
            "selected_model_runs",
            "selected_specs",
            "input_revisions",
            "metrics",
        ):
            object.__setattr__(self, field_name, dict(getattr(self, field_name)))

    def to_payload(self) -> Mapping[str, Any]:
        return {
            "composition_run_id": self.composition_run_id,
            "expression_ids": self.expression_ids,
            "selected_model_runs": self.selected_model_runs,
            "input_revisions": self.input_revisions,
            "metrics": self.metrics,
            "dependency": self.dependency,
            "causal": self.causal,
            # selected_specs é necessário para auditoria, mas nenhuma árvore/função é persistida.
            "selected_specs": self.selected_specs,
            "rejections": self.rejections,
            "search_diagnostics": self.search_diagnostics,
            **({"common_factor": self.common_factor} if self.common_factor is not None else {}),
        }


@dataclass(frozen=True)
class ComposedForecast:
    forecast_id: str
    composition_run_id: str
    targets: pd.DatetimeIndex
    distributions: Mapping[str, EmpiricalDistribution]
    expression_ids: Mapping[str, str]
    selected_model_runs: Mapping[str, str]
    input_revisions: Mapping[str, int]
    dependency: DependencyDiagnostics
    scenario: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)
    input_paths: Mapping[str, FloatArray] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        targets = pd.DatetimeIndex(self.targets).copy()
        if targets.tz is None or not targets.is_monotonic_increasing or not targets.is_unique:
            raise ValidationError("targets compostos devem ser ordenados, únicos e com timezone")
        distributions = dict(self.distributions)
        if not distributions or any(item.horizon != len(targets) for item in distributions.values()):
            raise ValidationError("distribuições compostas incompatíveis com targets")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "distributions", distributions)
        object.__setattr__(self, "expression_ids", dict(self.expression_ids))
        object.__setattr__(self, "selected_model_runs", dict(self.selected_model_runs))
        object.__setattr__(self, "input_revisions", dict(self.input_revisions))
        object.__setattr__(self, "metadata", dict(self.metadata))
        shapes = {distribution.paths.shape for distribution in distributions.values()}
        inputs = {}
        for name, values in self.input_paths.items():
            paths = np.array(values, dtype=float, copy=True)
            if shapes != {paths.shape} or not np.isfinite(paths).all():
                raise ValidationError(f"{name}: trajetórias de entrada incompatíveis com o forecast")
            paths.setflags(write=False)
            inputs[name] = paths
        object.__setattr__(self, "input_paths", inputs)

    @property
    def paths(self) -> Mapping[str, FloatArray]:
        return {name: distribution.paths for name, distribution in self.distributions.items()}


def normalize_outputs(
    outputs: ForecastVariable | Mapping[str, ForecastVariable],
) -> dict[str, ForecastVariable]:
    if isinstance(outputs, ForecastVariable):
        return {outputs.name: outputs}
    result = dict(outputs)
    if not result or any(not str(name).strip() for name in result):
        raise ValidationError("outputs deve conter ao menos uma saída nomeada")
    if any(not isinstance(item, ForecastVariable) for item in result.values()):
        raise ValidationError("todas as saídas devem ser ForecastVariable")
    return result


def collect_leaves(outputs: Mapping[str, ForecastVariable]) -> dict[str, ForecastVariable]:
    leaves: dict[str, ForecastVariable] = {}
    visited: set[str] = set()

    def visit(node: ForecastVariable) -> None:
        if node.expression_id in visited:
            return
        visited.add(node.expression_id)
        if node.kind == "leaf":
            previous = leaves.get(node.name)
            if previous is not None and previous.expression_id != node.expression_id:
                raise ValidationError(f"nome de variável reutilizado com outro contrato: {node.name}")
            leaves[node.name] = node
            return
        for operand in node.operands:
            visit(operand)

    for output in outputs.values():
        visit(output)
    return leaves


def evaluate_outputs(
    outputs: Mapping[str, ForecastVariable],
    leaf_values: Mapping[str, FloatArray],
) -> dict[str, FloatArray]:
    cache: dict[str, FloatArray] = {}
    expected_shape: tuple[int, int] | None = None
    for values in leaf_values.values():
        shape = np.asarray(values).shape
        if len(shape) == 2:
            expected_shape = shape
            break
    if expected_shape is None:
        raise ValidationError("ao menos uma folha deve fornecer matriz de trajetórias")

    def evaluate(node: ForecastVariable) -> FloatArray:
        if node.expression_id in cache:
            return cache[node.expression_id]
        if node.kind == "leaf":
            try:
                result = np.asarray(leaf_values[node.expression_id], dtype=float)
            except KeyError as error:
                raise ValidationError(f"valor ausente para a folha {node.name}") from error
        else:
            values = [evaluate(item) for item in node.operands]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if node.kind == "transform":
                    assert node.function is not None
                    result = np.asarray(node.function(*values), dtype=float)
                elif node.operator == "add":
                    result = values[0] + values[1]
                elif node.operator == "sub":
                    result = values[0] - values[1]
                elif node.operator == "mul":
                    result = values[0] * values[1]
                elif node.operator == "div":
                    result = values[0] / values[1]
                elif node.operator == "neg":
                    result = -values[0]
                elif node.operator == "pow":
                    result = values[0] ** values[1]
                else:  # pragma: no cover - protegido pelo construtor
                    raise ValidationError("operador desconhecido")
        if result.shape != expected_shape or np.any(~np.isfinite(result)):
            raise ValidationError(
                f"nó {node.name} produziu forma/valores inválidos; esperado {expected_shape}"
            )
        readonly = np.asarray(result, dtype=float).copy()
        readonly.setflags(write=False)
        cache[node.expression_id] = readonly
        return readonly

    return {name: evaluate(node) for name, node in outputs.items()}


def estimate_dependency(
    errors: pd.DataFrame,
    variable_names: Sequence[str],
    *,
    mode: DependencyMode,
    min_paired_errors: int,
    shrinkage: float | Literal["auto"],
) -> DependencyDiagnostics:
    names = tuple(variable_names)
    dimension = len(names)
    identity = np.eye(dimension)
    if dimension <= 1:
        return DependencyDiagnostics(names, identity, len(errors), 1.0, False, "uma variável")
    # A marginal with too few PITs must not remove evidence from longer histories.
    active = [i for i, name in enumerate(names)
              if name in errors and errors[name].count() >= min_paired_errors and errors[name].nunique() > 1]
    if len(active) < 2:
        active = [i for i, name in enumerate(names) if name in errors and errors[name].nunique() > 1]
    paired = errors.reindex(columns=[names[i] for i in active]).dropna()
    while len(active) > 2 and len(paired) < min_paired_errors:
        active.remove(min(active, key=lambda i: errors[names[i]].count()))
        paired = errors.reindex(columns=[names[i] for i in active]).dropna()
    n_pairs = len(paired)
    if mode == "independent":
        return DependencyDiagnostics(names, identity, n_pairs, 1.0, True, "independência solicitada")
    if len(active) < 2:
        return DependencyDiagnostics(names, identity, n_pairs, 1.0, True, "menos de duas séries com variação no PIT")
    if n_pairs < min_paired_errors:
        return DependencyDiagnostics(
            names,
            identity,
            n_pairs,
            1.0,
            True,
            f"{n_pairs} erros emparelhados; mínimo={min_paired_errors}",
        )
    sample = _correlation(paired.to_numpy(dtype=float))
    amount = (
        min(1.0, (len(active) + 1) / max(n_pairs - 1, 1))
        if shrinkage == "auto"
        else float(shrinkage)
    )
    correlation = (1 - amount) * sample + amount * np.eye(len(active))
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    correlation = (eigenvectors * np.clip(eigenvalues, 1e-8, None)) @ eigenvectors.T
    scale = np.sqrt(np.diag(correlation))
    correlation = correlation / np.outer(scale, scale)
    np.fill_diagonal(correlation, 1.0)
    return DependencyDiagnostics(
        names,
        _embed_correlation(identity, active, correlation),
        n_pairs,
        amount,
        False,
        ("cópula gaussiana estimada de erros PIT sincronizados"
         if len(active) == dimension else
         f"cópula estimada para {len(active)}/{dimension} entradas; demais independentes"),
    )


def _correlation(values):
    centered = values - values.mean(axis=0)
    lengths = np.linalg.norm(centered, axis=0)
    unit = np.divide(centered, lengths, out=np.zeros_like(centered), where=lengths > 0)
    matrix = unit.T @ unit
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _embed_correlation(matrix, active, correlation):
    matrix[np.ix_(active, active)] = correlation
    return matrix


def impose_rank_dependence(
    paths: Mapping[str, FloatArray],
    diagnostics: DependencyDiagnostics,
    *,
    seed: int,
    preserve=(),
) -> tuple[dict[str, FloatArray], DependencyDiagnostics]:
    names = diagnostics.variable_names
    if not names:
        return dict(paths), diagnostics
    n_paths = np.asarray(paths[names[0]]).shape[0]
    if any(np.asarray(paths[name]).shape[0] != n_paths for name in names):
        raise ValidationError("todas as variáveis devem possuir o mesmo número de caminhos")
    rng = np.random.default_rng(seed)
    # Use the symmetric root so the identity case retains the same common draws.
    eigenvalues, eigenvectors = np.linalg.eigh(diagnostics.correlation)
    if eigenvalues[0] < -1e-8:
        raise ValidationError("correlação da cópula deve ser semidefinida positiva")
    root = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))) @ eigenvectors.T
    latent = rng.standard_normal((n_paths, len(names))) @ root
    reordered: dict[str, FloatArray] = dict(paths)
    realized_scores = np.empty((n_paths, len(names)))
    for column, name in enumerate(names):
        original = np.asarray(paths[name], dtype=float)
        variable_columns = np.any(original != original[0], axis=0)
        if not variable_columns.any():
            realized_scores[:, column] = 0.0
            continue
        scale = np.std(original, axis=0, ddof=1)
        scale = np.where(scale > 1e-12, scale, 1.0)
        severity = np.mean((original - np.mean(original, axis=0)) / scale, axis=1)
        sorted_paths = original[np.argsort(severity)]
        if name in preserve:
            aligned = original
        else:
            latent_order = np.argsort(latent[:, column])
            aligned = np.empty_like(original)
            aligned[latent_order] = sorted_paths
        reordered[name] = aligned
        realized_scores[:, column] = np.mean(
            (aligned - np.mean(aligned, axis=0)) / scale, axis=1
        )
    if len(names) == 1:
        realized = np.ones((1, 1))
    else:
        ranks = pd.DataFrame(realized_scores).rank().to_numpy()
        realized = _correlation(ranks)
    updated = DependencyDiagnostics(
        names,
        diagnostics.correlation,
        diagnostics.paired_errors,
        diagnostics.shrinkage,
        diagnostics.fallback,
        diagnostics.reason,
        realized,
    )
    return reordered, updated


def isolate_factor_entries(dependency, factor):
    """Keep the existing dependence model for the remaining entries."""
    active = set(factor["loadings"]) if factor is not None else set()
    if not active:
        return dependency
    matrix = dependency.correlation.copy()
    for i, name in enumerate(dependency.variable_names):
        if name in active:
            matrix[i, :] = matrix[:, i] = 0.
            matrix[i, i] = 1.
    note = "entradas com fator usam choques próprios independentes"
    reason = dependency.reason if note in dependency.reason else f"{dependency.reason}; {note}"
    return replace(dependency, correlation=matrix, reason=reason)


def _spec_id(spec: ModelSpec) -> str:
    return content_id("candidate", spec)


def _origin_seed(seed, cutoff, stream, name=""):
    return int(content_id("seed", (seed, cutoff, stream, name)).split("_")[-1][:16], 16)


def _sample_crps(paths: FloatArray, actual: FloatArray, *, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    paired = paths[rng.permutation(paths.shape[0])]
    return np.mean(np.abs(paths - actual[None, :]), axis=0) - 0.5 * np.mean(
        np.abs(paths - paired), axis=0
    )


def _series_values(source: Any, targets: pd.DatetimeIndex, *, name: str) -> FloatArray:
    if np.isscalar(source):
        result = np.full(len(targets), float(source))
    elif isinstance(source, pd.Series):
        index = pd.DatetimeIndex(source.index)
        if index.tz is None:
            raise ValidationError(f"{name}: série conhecida deve ter timezone")
        selected = source.reindex(targets)
        if selected.isna().any():
            missing = [str(item) for item in selected.index[selected.isna()][:3]]
            raise ValidationError(f"{name}: valores conhecidos ausentes em {missing}")
        result = selected.to_numpy(dtype=float)
    else:
        raise ValidationError(f"{name}: fonte deve ser escalar ou pandas.Series")
    if np.any(~np.isfinite(result)):
        raise ValidationError(f"{name}: valores conhecidos devem ser finitos")
    return result


class _UnavailableVintage(ValidationError):
    """A historical origin lacks part of its known calendar."""


def _vintage_values(
    leaf: ForecastVariable,
    targets: pd.DatetimeIndex,
    *,
    as_of: pd.Timestamp,
) -> FloatArray:
    assert leaf.vintages is not None
    frame = leaf.vintages
    available = frame.loc[frame["as_of"] <= as_of].sort_values("as_of")
    latest = available.drop_duplicates("target", keep="last").set_index("target")["value"]
    selected = latest.reindex(targets)
    if selected.isna().any():
        missing = [str(item) for item in selected.index[selected.isna()][:3]]
        raise _UnavailableVintage(
            f"{leaf.name}: vintage indisponível no cutoff {as_of}; alvos {missing}"
        )
    return selected.to_numpy(dtype=float)


def _deterministic_source(leaf: ForecastVariable, scenario: str | None) -> Any:
    if leaf.mode != "scenario":
        return leaf.source
    if scenario is None:
        if "observed" in leaf.source:
            return leaf.source["observed"]
        if len(leaf.source) != 1:
            raise ValidationError(f"{leaf.name}: informe scenario")
        return next(iter(leaf.source.values()))
    try:
        return leaf.source[scenario]
    except KeyError as error:
        raise ValidationError(f"{leaf.name}: cenário desconhecido: {scenario}") from error


def materialize_leaves(
    leaves: Mapping[str, ForecastVariable],
    forecast_paths: Mapping[str, FloatArray],
    targets: pd.DatetimeIndex,
    *,
    n_paths: int,
    scenario: str | None,
    as_of: pd.Timestamp | None = None,
    use_vintages: bool = False,
) -> dict[str, FloatArray]:
    values: dict[str, FloatArray] = {}
    for leaf in leaves.values():
        if leaf.mode == "forecast":
            try:
                array = np.asarray(forecast_paths[leaf.name], dtype=float)
            except KeyError as error:
                raise ValidationError(f"caminhos ausentes para {leaf.name}") from error
        elif leaf.mode == "constant":
            array = np.full((n_paths, len(targets)), float(leaf.source))
        elif leaf.mode == "known" and use_vintages and leaf.vintages is not None:
            if as_of is None:
                raise ValidationError("as_of é obrigatório para vintages")
            vector = _vintage_values(leaf, targets, as_of=as_of)
            array = np.broadcast_to(vector, (n_paths, len(targets)))
        else:
            source = _deterministic_source(leaf, scenario)
            vector = _series_values(source, targets, name=leaf.name)
            array = np.broadcast_to(vector, (n_paths, len(targets)))
        readonly = np.asarray(array, dtype=float).copy()
        if readonly.shape != (n_paths, len(targets)) or np.any(~np.isfinite(readonly)):
            raise ValidationError(f"{leaf.name}: matriz de caminhos inválida")
        readonly.setflags(write=False)
        values[leaf.expression_id] = readonly
    return values


def _forecast_histories(engine: Any, leaves: Sequence[ForecastVariable]) -> tuple[pd.DatetimeIndex, dict[str, TimeSeries]]:
    original = {leaf.name: engine.get_series(str(leaf.source)) for leaf in leaves}
    frequencies = {series.frequency for series in original.values()}
    cutoffs = {series.cutoff for series in original.values()}
    timezones = {str(series.timestamps.tz) for series in original.values()}
    if len(frequencies) != 1 or len(cutoffs) != 1 or len(timezones) != 1:
        raise ValidationError("variáveis previstas exigem frequência, timezone e cutoff comuns")
    # All series end at the same cutoff, so the longest index is the union.
    return min(original.values(), key=lambda series: series.timestamps[0]).timestamps, original


def _univariate_records(
    engine: Any,
    series: TimeSeries,
    specs: Sequence[ModelSpec],
    config: BacktestConfig,
    *,
    calendar: pd.DatetimeIndex,
    origins: Sequence[int],
    n_paths: int,
    rejections: list[dict[str, Any]],
    name: str,
    validate_full_horizon: bool = False,
    pit_only: bool = False,
    allow_fallback: bool = True,
    factor_origins: Mapping[int, Any] | None = None,
    candidate_origins: Mapping[ModelSpec, int] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, int], FloatArray]]:
    records: dict[str, list[dict[str, Any]]] = {}
    path_cache: dict[tuple[str, int], FloatArray] = {}
    last_progress = perf_counter()
    for index, origin in enumerate(origins, 1):
        cutoff = calendar[origin - 1]
        end = series.timestamps.searchsorted(cutoff, side="right")
        if not end:
            continue
        targets = calendar[origin : origin + config.horizon]
        actual = series.values[end : end + len(targets)]
        train = TimeSeries(
            series.series_id, series.timestamps[:end], series.values[:end],
            series.frequency, series.metadata, revision=origin,
        )
        factor = None
        if factor_origins is not None:
            prepared, loading, factor, logarithmic = factor_origins[origin]
            if factor is not None:
                train = prepared
        forecasts = {}
        horizon = config.horizon if validate_full_horizon else len(targets)
        seed = _origin_seed(config.seed, cutoff, "marginal", name)

        def predict(spec):
            if spec not in forecasts:
                run = engine._make_run(train, spec)
                forecasts[spec] = adapter_for(engine.models, spec).forecast(run, horizon, seed=seed)
            return forecasts[spec]

        for spec in specs:
            if candidate_origins is not None and origin < candidate_origins.get(spec, 0):
                continue
            candidate_id = _spec_id(spec)
            effective = spec
            try:
                distribution = predict(spec)
            except IneligibleModelError as exc:
                if pit_only:
                    continue
                rejection = {"input": name, "candidate_id": candidate_id, "family": spec.family,
                             "series_id": series.series_id, "origin": origin, "cutoff": cutoff,
                             "reason": str(exc), "fallback": None}
                rejections.append(rejection)
                if not allow_fallback:
                    continue
                effective = (effective_fallback(engine, train, spec) if validate_full_horizon
                             else operational_spec(engine, train, EmpiricalLevelSpec()))
                if effective == spec or effective.family not in engine.models.families:
                    continue
                try:
                    distribution = predict(effective)
                except IneligibleModelError as failure:
                    if not validate_full_horizon:
                        raise
                    rejection["fallback_rejection"] = str(failure)
                    continue
                rejection["fallback"] = effective.family
            observed = len(targets)
            if pit_only:
                padded = np.pad(actual, (0, horizon - observed), mode="edge")
                cdf = np.clip(pit_probability(distribution, padded)[0], engine.config.pit_clip, 1 - engine.config.pit_clip)
                records.setdefault(candidate_id, []).append({
                    "targets": targets, "deterministic_first_step": distribution.variance[0] == 0,
                    "pit_z": (norm.ppf(cdf),),
                })
                continue
            paths = distribution.sample(n_paths, seed=seed + 1)[:, :observed]
            if factor is not None:
                try:
                    paths = reconstruct_levels(paths, factor, loading, series.values[end - 1],
                                               logarithmic=logarithmic)
                except IneligibleModelError as exc:
                    rejections.append({"input": name, "origin": origin, "cutoff": cutoff,
                                       "family": spec.family, "candidate_id": candidate_id,
                                       "reason": str(exc), "fallback": None})
                    continue
                distribution = EmpiricalDistribution(paths)
                horizon_for_cdf = observed
            else:
                horizon_for_cdf = horizon
            alpha = 1 - config.confidence
            bounds = distribution.quantile([alpha / 2, 1 - alpha / 2])[:, :observed]
            # The CDF is marginal. Padding supplies a shape for the API, and the
            # CDF values past the last observed target are discarded.
            padded = np.pad(actual, (0, horizon_for_cdf - observed), mode="edge")
            cdf = np.clip(pit_probability(distribution, padded)[:observed],
                          engine.config.pit_clip, 1 - engine.config.pit_clip)
            crps = _sample_crps(paths, actual, seed=seed + 2)
            path_cache[(candidate_id, origin)] = paths
            records.setdefault(candidate_id, []).append(
                {
                    "origin": origin,
                    "cutoff": train.cutoff,
                    "targets": targets,
                    "actual": actual,
                    "mean": distribution.mean[:observed],
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "crps": crps,
                    "pit_z": norm.ppf(cdf),
                    "deterministic_first_step": distribution.variance[0] == 0,
                    "effective_family": effective.family,
                    "used_fallback": effective != spec,
                }
            )
        if perf_counter() - last_progress >= 15:
            event("marginal.origins.progress", input=name, completed=index, total=len(origins))
            last_progress = perf_counter()
    return records, path_cache


class _MarginalTask(NamedTuple):
    name: str
    series: TimeSeries
    fit_series: TimeSeries
    specs: tuple[ModelSpec, ...]
    declared: frozenset[ModelSpec] | None
    configured: bool
    catalog: bool
    options: dict[str, Any]


def _evaluate_marginal(engine, task: _MarginalTask):
    started = perf_counter()
    name, series, fit_series, specs, declared, configured, catalog, options = task
    rejected = []
    fits = {}
    if configured:
        fits, declared = _admit_operational_specs(
            engine, fit_series, specs, declared, options["config"], name, len(options["calendar"]), rejected,
        )
        eligible = tuple(fits)
    else:
        eligible = specs
    evaluated = tuple(dict.fromkeys((*specs, *eligible))) if catalog else eligible
    records, paths = _univariate_records(engine, series, evaluated, name=name, rejections=rejected, **options)
    return eligible, declared, fits, records, paths, rejected, (
        getpid(), 1000 * (perf_counter() - started),
    )


_worker_engine = None


def _start_marginal_worker(config, models):
    from .engine import ForecastEngine

    global _worker_engine
    _worker_engine = ForecastEngine(repository=None, config=config, models=models)


def _run_marginal_worker(task):
    return _evaluate_marginal(_worker_engine, task)


def _run_marginals(engine, tasks):
    workers = min(engine.n_cpus, len(tasks))
    event("marginal.started", inputs=len(tasks), n_cpus=engine.n_cpus, workers=workers,
          execution_mode="processes" if workers > 1 else "sequential")

    def progress(task, completed):
        event("marginal.input.dispatched", input=task.name, completed=completed, total=len(tasks),
              candidates=len(task.specs), origins=len(task.options["origins"]))

    if workers <= 1:
        for index, task in enumerate(tasks, 1):
            progress(task, index - 1)
            yield task, _evaluate_marginal(engine, task), index
        return

    try:
        dumps(engine.models)
        for task in tasks:
            dumps(task)
    except (PicklingError, AttributeError, TypeError) as exc:
        raise ValidationError("n_cpus>1 exige adaptadores, especificações e metadados serializáveis") from exc

    completed = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_start_marginal_worker,
                             initargs=(engine.config, engine.models)) as pool:
        tasks_by_index = iter(enumerate(tasks))
        pending = {}

        def submit_next():
            item = next(tasks_by_index, None)
            if item is not None:
                index, task = item
                pending[pool.submit(_run_marginal_worker, task)] = index
                progress(task, completed)

        for _ in range(workers):
            submit_next()
        while pending:
            done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            if not done:
                event("marginal.progress", completed=completed, total=len(tasks),
                      in_flight=[tasks[index].name for index in pending.values()])
            for future in sorted(done, key=pending.__getitem__):
                index = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    event("marginal.input.failed", level=logging.ERROR, input=tasks[index].name,
                          error_type=type(exc).__name__)
                    for unfinished in pending:
                        unfinished.cancel()
                    raise
                completed += 1
                submit_next()
                yield tasks[index], result, completed


def _log_marginal_completion(task, result, completed, total, selected, window):
    eligible, _, _, records, _, rejected, (pid, duration) = result
    model = repr(selected[0]) if selected else None
    message = (f"marginal.input.completed input={task.name!r} progress={completed}/{total} "
               f"preselected_model={model} duration_ms={duration:.1f}")
    fields = {}
    if window is not None:
        pairs = []
        if selected:
            for record in records.get(_spec_id(selected[0]), ()):
                span = calendar_slice(record["targets"], window)
                if span is not None:
                    pairs.append((record["actual"][span].sum(), record["mean"][span].sum()))
        fields = {"calendar_window": window, **cumulative_errors(pairs)}
        mae, mape = fields["mae_cumulative"], fields["mape_cumulative_pct"]
        message += (f" calendar_window={window[0]}..{window[1]}"
                    f" mae_cumulative={mae if mae is None else format(mae, '.6g')}"
                    f" mape_cumulative_pct={mape if mape is None else format(mape, '.6g')}"
                    f" n_cuts={fields['n_cuts']} n_pct_cuts={fields['n_pct_cuts']}")
    event("marginal.input.completed", message=message, input=task.name, completed=completed, total=total,
          worker_pid=pid, duration_ms=round(duration, 3), eligible=len(eligible),
          scored=len(records), rejections=len(rejected),
          preselected_model=model, **fields)


def _aggregate_univariate(records: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
    actual = np.concatenate([item["actual"] for item in records])
    mean = np.concatenate([item["mean"] for item in records])
    lower = np.concatenate([item["lower"] for item in records])
    upper = np.concatenate([item["upper"] for item in records])
    crps = np.concatenate([item["crps"] for item in records])
    return {
        "mae": float(np.mean(np.abs(actual - mean))),
        "rmse": float(np.sqrt(np.mean((actual - mean) ** 2))),
        "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width": float(np.mean(upper - lower)),
        "crps": float(np.mean(crps)),
    }


def _marginal_by_horizon(records):
    """Score the candidate's forecasts, excluding forecasts from substituted models."""
    direct = [record for record in records if not record["used_fallback"]]
    horizon = max((len(record["actual"]) for record in direct), default=0)
    result = []
    for step in range(horizon):
        errors, scores, covered = [], [], []
        for record in direct:
            if step >= len(record["actual"]):
                continue
            actual, mean, crps = (record[key][step] for key in ("actual", "mean", "crps"))
            if not np.isfinite([actual, mean, crps]).all():
                continue
            errors.append(actual - mean)
            scores.append(crps)
            covered.append(record["lower"][step] <= actual <= record["upper"][step])
        result.append({"n": len(errors), "mae": float(np.mean(np.abs(errors))),
                       "crps": float(np.mean(scores)), "bias": float(np.mean(errors)),
                       "coverage": float(np.mean(covered))} if errors else {"n": 0})
    return result


def _crps_scale(values):
    if len(values) < 2:
        return 1.0
    typical_change = float(np.mean(np.abs(np.diff(values))))
    if typical_change > 1e-12:
        return typical_change
    scale = float(np.std(values, ddof=1))
    return scale if scale > 1e-12 else 1.0


def _pit_frame(
    names: Sequence[str],
    selected: Mapping[str, ModelSpec],
    records: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    before: pd.Timestamp | None = None,
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for name in names:
        candidate_records = records[name].get(_spec_id(selected[name]), ())
        values: dict[pd.Timestamp, float] = {}
        for item in candidate_records:
            target = pd.Timestamp(item["targets"][0])
            if not item["deterministic_first_step"] and (before is None or target <= before):
                values[target] = float(item["pit_z"][0])
        columns[name] = pd.Series(values, dtype=float)
    return pd.DataFrame(columns).sort_index()


def _actual_leaf_values(
    leaves: Mapping[str, ForecastVariable],
    aligned: Mapping[str, TimeSeries],
    targets: pd.DatetimeIndex,
    *,
    scenario: str | None = None,
) -> dict[str, FloatArray]:
    values: dict[str, FloatArray] = {}
    for leaf in leaves.values():
        if leaf.mode == "forecast":
            series = aligned[leaf.name]
            positions = series.timestamps.get_indexer(targets)
            if np.any(positions < 0):
                raise ValidationError(f"realizados ausentes para {leaf.name}")
            vector = series.values[positions]
        else:
            vector = _series_values(
                _deterministic_source(leaf, scenario), targets, name=leaf.name
            )
        values[leaf.expression_id] = np.asarray(vector, dtype=float)[None, :]
    return values


fit_current_factor = timed("factor.fit")(fit_common_factor)


def train_expression(
    engine: Any,
    outputs_input: ForecastVariable | Mapping[str, ForecastVariable],
    *,
    backtest: BacktestConfig,
    candidate_policy: CandidatePolicy | None,
    policy: CompositionPolicy | None,
    promote_as: str | None,
    incumbent: Mapping[str, ModelSpec] | None = None,
    fixed_specs: Mapping[str, ModelSpec] | None = None,
    evaluation_start: pd.Timestamp | None = None,
    input_policies: Mapping[str, InputCandidatePolicy] | None = None,
    objective: MonthlySelectionObjective | None = None,
    compare_specs: Mapping[str, ModelSpec] | None = None,
    publication_policy=None, incumbent_variant=None, publication_sample=None, _trial=None,
) -> CompositionRun:
    outputs = normalize_outputs(outputs_input)
    leaves = collect_leaves(outputs)
    forecast_leaves = tuple(sorted((item for item in leaves.values() if item.mode == "forecast"),
                                   key=lambda item: item.name))
    if not forecast_leaves:
        raise ValidationError("backtest composto exige ao menos uma variável forecast")
    policy = policy or CompositionPolicy()
    candidate_policy = candidate_policy or CandidatePolicy()
    if policy.joint_search is not None:
        from .joint_search import train_joint
        if fixed_specs is not None or evaluation_start is not None or compare_specs is not None:
            raise ValidationError("avaliação fixa exige a configuração resolvida da busca conjunta")
        if objective is not None and objective != policy.joint_search.objective:
            raise ValidationError("objetivo mensal difere da busca conjunta")
        return train_joint(engine, outputs, backtest, policy, candidate_policy, input_policies,
                           incumbent, incumbent_variant, publication_policy, publication_sample, promote_as)
    noncausal_known = [
        item.name
        for item in leaves.values()
        if item.mode == "known" and isinstance(item.source, pd.Series) and item.vintages is None
    ]
    scenario_inputs = [item.name for item in leaves.values() if item.mode == "scenario"]
    causal = not noncausal_known and not scenario_inputs
    if (noncausal_known or scenario_inputs) and (objective is not None or not policy.allow_noncausal_known):
        affected = noncausal_known + scenario_inputs
        raise ValidationError(
            "backtest causal exige vintages para known e não avalia cenários retrospectivos: "
            + ", ".join(affected)
        )
    if promote_as and not causal:
        raise ValidationError("resultado não causal não pode ser promovido")

    calendar, histories = _forecast_histories(engine, forecast_leaves)
    origins = range(backtest.initial_train_size, len(calendar), backtest.step)
    names = tuple(item.name for item in forecast_leaves)
    input_policies = dict(input_policies or {})
    configured = bool(input_policies) or objective is not None or (
        candidate_policy.exhaustive and fixed_specs is None
    )
    unknown_inputs = set(input_policies) - set(names)
    if unknown_inputs:
        raise ValidationError(f"políticas exigem nomes de entradas forecast: {sorted(unknown_inputs)}")
    if input_policies and fixed_specs is not None:
        raise ValidationError("avaliação fixa usa os contratos já presentes nas especificações")
    if objective is not None:
        offset = pd.tseries.frequencies.to_offset(next(iter(histories.values())).frequency)
        if (objective.output not in outputs or backtest.step != 1
                or objective.cumulative_window[1] > backtest.horizon or offset.n != 1
                or not isinstance(offset, (pd.offsets.MonthEnd, pd.offsets.MonthBegin))):
            raise ValidationError("objetivo exige saída válida, janela no horizonte e origens mensais consecutivas")
        if fixed_specs is not None or promote_as:
            raise ValidationError("objetivo mensal exige uma busca, sem promoção direta por alias")
    validate_full_horizon = configured or compare_specs is not None or any(
        isinstance(spec, ConfiguredSpec) for spec in (fixed_specs or incumbent or {}).values()
    )
    if fixed_specs is not None and (set(fixed_specs) != set(names) or incumbent is not None or promote_as):
        raise ValidationError("avaliação fixa exige uma especificação por entrada e não promove modelos")
    if compare_specs is not None and (fixed_specs is None or set(compare_specs) != set(names)):
        raise ValidationError("comparação operacional exige duas combinações fixas completas")
    if evaluation_start is not None:
        evaluation_start = pd.Timestamp(evaluation_start)
        if fixed_specs is None or evaluation_start not in calendar:
            raise ValidationError("evaluation_start exige fixed_specs e um primeiro alvo no calendário")
    if incumbent is not None and (set(incumbent) != set(names) or policy.max_combinations < 2):
        raise ValidationError("revisão exige a combinação atual e espaço para um challenger")

    from .diagnostics import characterize_series, correlation_views

    training, factor_state, factor_origins, origin_states = histories, None, None, {}
    if policy.common_factor is not None:
        factor_policy = policy.common_factor
        validate_factor_specs(factor_policy, {
            name: input_policies[name].specifications() if name in input_policies else ()
            for name in names
        })
        for specs in (incumbent, fixed_specs, compare_specs):
            validate_factor_specs(factor_policy, {name: (spec,) for name, spec in (specs or {}).items()})
        fold_cache = _trial.prefix_cache if _trial is not None else {}
        training, factor_state = fit_current_factor(
            histories, calendar[-1], factor_policy, engine=engine, cache=fold_cache,
        )
        factor_origins = {}
        for origin in origins:
            prepared, context = fit_common_factor(
                histories, calendar[origin - 1], factor_policy, engine=engine, cache=fold_cache,
            )
            origin_states[origin] = {"loadings": tuple(context["loadings"])}

            targets = calendar[origin : origin + backtest.horizon]
            temporal = factor_distribution(engine, context, len(targets))
            shared = factor_paths(
                context, targets, policy.n_backtest_paths, backtest.seed, distribution=temporal,
            ) if factor_policy.shared else None

            def for_origin(name, prepared=prepared, context=context, targets=targets, shared=shared, temporal=temporal):
                if name not in context["loadings"]:
                    return None, None, None, False
                paths = shared if shared is not None else factor_paths(
                    context, targets, policy.n_backtest_paths, backtest.seed, name=name, distribution=temporal,
                )
                return prepared[name], context["loadings"][name], paths, name in factor_policy.log_inputs

            factor_origins[origin] = for_origin

    rejections: list[dict[str, Any]] = []
    records: dict[str, dict[str, list[dict[str, Any]]]] = {}
    caches: dict[str, dict[tuple[str, int], FloatArray]] = {}
    preselected: dict[str, tuple[ModelSpec, ...]] = {}
    candidate_priority: dict[tuple[str, str], float] = {}
    operational_fits = {}
    marginal_specs, decisions, screening, comparisons = {}, {}, {}, {}
    tasks, selection_context = [], {}
    event("marginal.planning.started", inputs=len(forecast_leaves), origins=len(origins))
    for leaf in forecast_leaves:
        series = histories[leaf.name]
        leaf_origins = [i for i in origins if series.timestamps[0] <= calendar[i - 1]]
        first_cutoff = calendar[leaf_origins[0] - 1] if leaf_origins else series.cutoff
        end = series.timestamps.searchsorted(first_cutoff, side="right")
        initial = TimeSeries(series.series_id, series.timestamps[:end], series.values[:end],
                             series.frequency, series.metadata, series.revision)
        screened_own = False
        leaf_factor = ({origin: factor_origins[origin](leaf.name) for origin in leaf_origins}
                       if factor_origins is not None else None)
        if leaf_factor:
            own, _, _, _ = leaf_factor[leaf_origins[0]]
            if own is not None:
                initial = own
                screened_own = True
        fit_series = training[leaf.name]
        catalog = candidate_policy.exhaustive and fixed_specs is None and leaf.name not in input_policies
        additions = {}
        if fixed_specs is not None:
            specs = (fixed_specs[leaf.name],)
            if compare_specs is not None:
                specs = tuple(dict.fromkeys((*specs, compare_specs[leaf.name])))
        elif leaf.name in input_policies:
            specs = input_policies[leaf.name].specifications()
        elif catalog:
            plan = candidate_policy.catalog_plan(
                series.series_id, engine.models.families, series_kind=str(series.metadata.get("series_kind", "level")),
            )
            specs = plan.candidates
            if "arima" in engine.models.families and candidate_policy.expand_lags:
                for origin in (*leaf_origins, len(calendar)):
                    cutoff = calendar[origin - 1]
                    prefix = series.values[:series.timestamps.searchsorted(cutoff, side="right")]
                    if origin == len(calendar):
                        prefix = fit_series.values
                    elif leaf_factor is not None:
                        own, _, _, _ = leaf_factor[origin]
                        if own is not None:
                            prefix = own.values
                    for addition in candidate_policy.lag_candidates(prefix):
                        additions.setdefault(addition.spec, (origin, cutoff, addition))
                if incumbent is not None:
                    additions.pop(incumbent[leaf.name], None)
                specs = tuple(dict.fromkeys((*specs, *additions)))
            decisions[leaf.name] = (
                *plan.to_frame().to_dict("records"),
                *({"status": "included", "rule": decision.rule, "family": decision.family,
                   "specification": decision.specification, "reason": decision.reason,
                   "evidence": " · ".join(f"{key}={value}" for key, value in decision.evidence.items()),
                   "cutoff": cutoff}
                  for _, cutoff, decision in additions.values()),
            )
        else:
            profile = characterize_series(initial)
            plan = candidate_policy.propose(
                profile, series_kind=str(series.metadata.get("series_kind", "level")),
                available_families=engine.models.families,
            )
            specs = plan.candidates
            decisions[leaf.name] = tuple(plan.to_frame().to_dict("records"))
            screening[leaf.name] = {
                "cutoff": initial.cutoff, "views": correlation_views(profile),
                "adf": profile.adf_pvalue, "kpss": profile.kpss_pvalue, "ljung_box": profile.ljung_box_pvalue,
                "summary": dict(plan.summary), "alpha": candidate_policy.significance_level,
                "component": "own" if screened_own else "level",
            }
        automatic = fixed_specs is None and leaf.name not in input_policies and not catalog
        if automatic and specs in ((ConstantSpec(),), (EmpiricalLevelSpec(),)):
            # Fixed challengers become estimable as the series gains observations.
            specs = tuple(dict.fromkeys((*specs, *(spec for spec in (EmpiricalLevelSpec(), AR1Spec(), LocalLevelSpec())
                                                   if spec.family in engine.models.families))))
        elif automatic and "empirical_level" in engine.models.families:
            specs = tuple(dict.fromkeys((*specs, EmpiricalLevelSpec())))
        if incumbent is not None and incumbent[leaf.name] not in specs:
            specs = (*specs, incumbent[leaf.name])
        if automatic and "constant" in engine.models.families and np.all(fit_series.values == fit_series.values[0]):
            specs = tuple(dict.fromkeys((*specs, ConstantSpec())))
        declared = (frozenset(input_policies[leaf.name].specifications()) if leaf.name in input_policies
                    else frozenset(specs) if catalog else None)
        marginal_specs[leaf.name] = specs
        tasks.append(_MarginalTask(leaf.name, series, fit_series, specs, declared, configured, catalog, dict(
            config=backtest,
            calendar=calendar,
            origins=leaf_origins,
            n_paths=policy.n_backtest_paths,
            validate_full_horizon=validate_full_horizon,
            allow_fallback=compare_specs is None and not catalog,
            factor_origins=leaf_factor,
            candidate_origins={spec: origin for spec, (origin, _, _) in additions.items()} or None,
        )))
        selection_context[leaf.name] = automatic, additions, end
        event("marginal.input.planned", input=leaf.name, planned=len(tasks), total=len(forecast_leaves),
              observations=len(series.values), first_date=series.timestamps[0], last_date=series.cutoff,
              candidates=len(specs), screening_added=len(additions), origins=len(leaf_origins))

    marginal_rejections = {}
    log_window = execution_field("calendar_window")
    for task, result, completed in _run_marginals(engine, tasks):
        name, series, fit_series, _, _, configured, catalog, options = task
        leaf_origins = options["origins"]
        automatic, additions, end = selection_context[name]
        specs, declared, fits, leaf_records, leaf_cache, rejected, _ = result
        marginal_rejections[name] = rejected
        operational_fits.update({(name, spec): fit for spec, fit in fits.items()})
        records[name] = leaf_records
        caches[name] = leaf_cache
        if fixed_specs is not None:
            preselected[name] = specs
            candidate_priority[(name, _spec_id(specs[0]))] = 0.0
            _log_marginal_completion(task, result, completed, len(tasks), specs, log_window)
            event("marginal.input.selected", input=name, specifications=[repr(specs[0])], fixed=True)
            continue
        scored = [
            (spec, _aggregate_univariate(leaf_records[_spec_id(spec)]))
            for spec in specs if _spec_id(spec) in leaf_records
            and (spec in declared if declared is not None else operational_spec(engine, fit_series, spec) == spec)
            and (not configured or any(not row["used_fallback"] for row in leaf_records[_spec_id(spec)]))
        ]
        if policy.coverage_range is not None:
            low, high = policy.coverage_range
            eligible = [item for item in scored if low <= item[1]["coverage"] <= high]
            if eligible:
                scored = eligible
        if configured:
            scored.sort(key=lambda item: (item[1]["crps"], _spec_id(item[0])))
        else:
            scored.sort(key=lambda item: item[1]["crps"])
        if additions:
            base = next((spec for spec, _ in scored if spec not in additions), None)
            if base is not None:
                base_records = {item["origin"]: item for item in leaf_records[_spec_id(base)]}
                challengers = []
                for spec, _ in scored:
                    if spec not in additions:
                        continue
                    paired = [item for item in leaf_records[_spec_id(spec)] if item["origin"] in base_records]
                    if not paired:
                        continue
                    reference = _aggregate_univariate([base_records[item["origin"]] for item in paired])["crps"]
                    paired_crps = _aggregate_univariate(paired)["crps"]
                    gain = reference - paired_crps
                    improves = len(paired) >= 3 and gain > 0
                    comparisons[(name, spec)] = {
                        "reference": repr(base), "paired_origins": len(paired),
                        "reference_crps": reference, "candidate_crps": paired_crps,
                        "improves": improves,
                    }
                    if improves:
                        challengers.append((gain, _spec_id(spec), spec))
                ordered = [item[2] for item in sorted(challengers, reverse=True)]
                ordered.extend(spec for spec, _ in scored if spec not in additions)
                scored = [(spec, None) for spec in ordered]
        selected = tuple(item[0] for item in scored[: policy.preselect_top_k])
        if (automatic or catalog) and np.all(fit_series.values == fit_series.values[0]) and ConstantSpec() in specs:
            selected = (ConstantSpec(),)
        if not selected:
            if configured:
                selected = tuple(spec for spec in specs if declared is None or spec in declared)[:1]
            elif (leaf_origins and factor_origins is None) or "empirical_level" not in engine.models.families:
                raise IneligibleModelError(f"nenhum candidato pré-selecionado para {name}")
            else:
                selected = (operational_spec(engine, fit_series, EmpiricalLevelSpec()),)
        preselected[name] = selected
        _log_marginal_completion(task, result, completed, len(tasks), selected, log_window)
        event("marginal.input.selected", input=name, specifications=[repr(spec) for spec in selected])
        marginal_scale = _crps_scale(series.values[:end])
        for spec in selected:
            observed = leaf_records.get(_spec_id(spec))
            candidate_priority[(name, _spec_id(spec))] = (
                _aggregate_univariate(observed)["crps"] / marginal_scale if observed else 0.0
            )

    for name in names:
        rejections.extend(marginal_rejections[name])
    reference = tuple(preselected[name][0] for name in names)
    event("composition.started", inputs=len(names), max_combinations=policy.max_combinations)
    search_details = {}
    if compare_specs is not None:
        combinations = list(dict.fromkeys((reference, tuple(compare_specs[name] for name in names))))
    elif objective is None:
        combinations = _best_combinations(names, preselected, candidate_priority, policy.max_combinations)
    else:
        combinations, search_details = _impact_combinations(
            outputs[objective.output], objective, calendar, origins, names,
            preselected, caches, reference, incumbent, policy.max_combinations,
        )
    if incumbent is not None:
        current = tuple(incumbent[name] for name in names)
        if configured:
            if any((name, spec) not in operational_fits for name, spec in incumbent.items()):
                raise IneligibleModelError("a combinação vigente não é elegível no corte para o horizonte solicitado")
            combinations = [current, *(combo for combo in combinations if combo != current)]
        elif all(operational_spec(engine, training[name], spec) == spec for name, spec in incumbent.items()):
            combinations = [current, *(combo for combo in combinations if combo != current)]
        combinations = combinations[:policy.max_combinations]
    comparable = {}
    for name, specs in zip(names, zip(*combinations), strict=True):
        candidate_ids = {_spec_id(spec) for spec in specs}
        comparable[name] = {
            origin for origin in origins if all((candidate, origin) in caches[name] for candidate in candidate_ids)
        }
    output_leaves = {name: collect_leaves({name: expression}) for name, expression in outputs.items()}
    first_actual = {output: _first_known_observation(variables, calendar)
                    for output, variables in output_leaves.items()}
    combination_scores: list[dict[str, Any]] = []
    backtest_rows = []
    specifications_by_id = {}
    saved_paths = {}
    fallback_by_origin = {(name, candidate, row["origin"]): row["effective_family"]
                          for name, candidates in records.items() for candidate, samples in candidates.items()
                          for row in samples if row["used_fallback"]} if policy.store_backtest_paths else {}

    for index, combo in enumerate(combinations, 1):
        event("composition.combination.started", index=index, total=len(combinations), origins=len(origins))
        selected = dict(zip(names, combo))
        combination_id = content_id(
            "combination", {name: spec for name, spec in selected.items()}
        )
        specifications_by_id[combination_id] = selected
        rows: list[dict[str, Any]] = []
        origin_paths = {}
        for origin in origins:
            cutoff = calendar[origin - 1]
            targets = calendar[origin : origin + backtest.horizon]
            if evaluation_start is not None and targets[0] < evaluation_start:
                continue
            raw_paths = {
                name: caches[name][(_spec_id(selected[name]), origin)] for name in names
                if origin in comparable[name]
            }
            eligible_outputs = {
                name: outputs[name] for name, variables in output_leaves.items()
                if targets[0] >= first_actual[name]
                and all(leaf.mode != "forecast" or origin in comparable[leaf.name] for leaf in variables.values())
            }
            if not eligible_outputs:
                continue
            prior_errors = _pit_frame(names, selected, records, before=cutoff)
            if policy.max_dependency_errors is not None:
                prior_errors = prior_errors.tail(policy.max_dependency_errors)
            dependency = estimate_dependency(
                prior_errors,
                tuple(raw_paths),
                mode=policy.dependency,
                min_paired_errors=policy.min_paired_errors,
                shrinkage=policy.shrinkage,
            )
            dependency = isolate_factor_entries(dependency, origin_states.get(origin))
            joint_paths, _ = impose_rank_dependence(
                raw_paths,
                dependency,
                seed=_origin_seed(backtest.seed, cutoff, "dependence"),
                preserve=origin_states.get(origin, {}).get("loadings", ()),
            )
            used_leaves = collect_leaves(eligible_outputs)
            leaf_paths = materialize_leaves(
                used_leaves,
                joint_paths,
                targets,
                n_paths=policy.n_backtest_paths,
                scenario=None,
                as_of=cutoff,
                use_vintages=True,
            )
            predicted = evaluate_outputs(eligible_outputs, leaf_paths)
            actual_leaf = _actual_leaf_values(used_leaves, histories, targets)
            actual_outputs = evaluate_outputs(eligible_outputs, actual_leaf)
            if policy.store_backtest_paths:
                substitutions = {name: family for name in raw_paths
                                 if (family := fallback_by_origin.get((name, _spec_id(selected[name]), origin)))}
                origin_paths[cutoff] = {
                    "targets": targets,
                    "input_paths": {leaf.name: leaf_paths[leaf.expression_id] for leaf in used_leaves.values()
                                    if leaf.mode != "constant"},
                    "output_paths": predicted,
                    "actual_inputs": {leaf.name: actual_leaf[leaf.expression_id][0] for leaf in used_leaves.values()
                                      if leaf.mode != "constant"},
                    "actual_outputs": {name: values[0] for name, values in actual_outputs.items()},
                    "fallback_inputs": substitutions,
                }
            alpha = 1 - policy.confidence
            for output_name, paths in predicted.items():
                actual = actual_outputs[output_name][0]
                mean = np.where(np.all(paths == paths[0], axis=0), paths[0], paths.mean(axis=0))
                bounds = np.quantile(paths, [alpha / 2, 1 - alpha / 2], axis=0)
                seed = _origin_seed(backtest.seed, cutoff, "crps", output_name)
                crps = _sample_crps(paths, actual, seed=seed)
                summary = _backtest_cells(output_name, origin, cutoff, targets, actual, mean, bounds, crps)
                rows.extend(summary)
                if policy.store_backtest_rows:
                    provenance = {"combination_id": combination_id, "paired_errors": dependency.paired_errors,
                                  "dependency_fallback": dependency.fallback}
                    backtest_rows.extend({**row, **provenance, "kind": "point"} for row in summary)
                    cumulative = np.cumsum(paths, axis=1)
                    cumulative_actual = np.cumsum(actual)
                    summary = _backtest_cells(
                        output_name, origin, cutoff, targets, cumulative_actual, cumulative.mean(axis=0),
                        np.quantile(cumulative, [alpha / 2, 1 - alpha / 2], axis=0),
                        _sample_crps(cumulative, cumulative_actual, seed=seed),
                    )
                    backtest_rows.extend({**row, **provenance, "kind": "cumulative"} for row in summary)
        by_output: dict[str, Mapping[str, float]] = {}
        normalized: dict[str, float] = {}
        for output_name in outputs:
            selected_rows = [item for item in rows if item["output"] == output_name]
            if not selected_rows:
                continue
            actual = np.array([item["actual"] for item in selected_rows])
            mean = np.array([item["mean"] for item in selected_rows])
            lower = np.array([item["lower"] for item in selected_rows])
            upper = np.array([item["upper"] for item in selected_rows])
            crps = np.array([item["crps"] for item in selected_rows])
            horizons = np.array([item["horizon"] for item in selected_rows])
            scale = _crps_scale(actual)
            by_output[output_name] = {
                "mae": float(np.mean(np.abs(actual - mean))),
                "bias": float(np.mean(actual - mean)),
                "rmse": float(np.sqrt(np.mean((actual - mean) ** 2))),
                "coverage": float(np.mean((actual >= lower) & (actual <= upper))),
                "mean_width": float(np.mean(upper - lower)),
                "crps": float(np.mean(crps)),
                "scale": scale,
                "normalized_crps": float(np.mean(crps) / scale),
                "by_horizon": {
                    step: {
                        "n": int(np.count_nonzero(mask)),
                        **({"crps": float(np.mean(crps[mask])),
                            "bias": float(np.mean(actual[mask] - mean[mask])),
                            "mean_width": float(np.mean(upper[mask] - lower[mask])),
                            "normalized_crps": float(np.mean(crps[mask]) / scale),
                            "coverage": float(np.mean((actual[mask] >= lower[mask]) &
                                                      (actual[mask] <= upper[mask])))}
                           if mask.any() else {}),
                    }
                    for step in range(1, backtest.horizon + 1)
                    for mask in [horizons == step]
                },
            }
            normalized[output_name] = float(np.mean(crps) / scale)
        weights = {
            name: float(policy.output_weights.get(name, 1.0)) for name in by_output
        }
        if not weights:
            continue
        total_weight = sum(weights[name] for name in sorted(weights))
        aggregate_crps = sum(weights[name] * normalized[name] for name in sorted(weights)) / total_weight
        aggregate_coverage = sum(
            weights[name] * by_output[name]["coverage"] for name in sorted(weights)
        ) / total_weight
        score = {
            "combination_id": combination_id,
            "specifications": {name: repr(spec) for name, spec in selected.items()},
            "aggregate_normalized_crps": float(aggregate_crps),
            "aggregate_coverage": float(aggregate_coverage),
            "by_output": by_output,
            "n": len(rows),
            "effective_families": {
                name: dict(Counter(item["effective_family"] for item in records[name].get(_spec_id(spec), ())))
                for name, spec in selected.items()
            },
        }
        if objective is not None:
            score["central_objective"] = central_metrics(
                (row for row in rows if row["output"] == objective.output), objective,
            )
        combination_scores.append(score)
        if policy.store_backtest_paths:
            if len(combinations) == 1 and _trial is None:
                saved_paths[combination_id] = origin_paths
            else:
                from ._sqlite_codec import pack

                saved_paths[combination_id] = pack(origin_paths)
        event("composition.combination.completed", completed=index, total=len(combinations), cells=len(rows))

    combination_scores.sort(key=lambda row: row["combination_id"])
    backtest_rows.sort(key=lambda row: (row["combination_id"], row["output"], row["origin"], row["horizon"], row["kind"]))
    search_diagnostics = _search_diagnostics(names, preselected, combinations)
    search_diagnostics["candidate_decisions"] = decisions
    if screening:
        search_diagnostics["candidate_screening"] = screening
    ranking = {}
    for name in names:
        rows = []
        for spec in dict.fromkeys((*marginal_specs[name], *preselected[name])):
            samples = records[name].get(_spec_id(spec), ())
            rows.append({"candidate_id": _spec_id(spec), "family": spec.family,
                         "specification": repr(spec), "origins": len(samples),
                         "fallback_origins": sum(int(row["used_fallback"]) for row in samples),
                         "preselected": spec in preselected[name],
                         **({"screening_comparison": comparisons[(name, spec)]} if (name, spec) in comparisons else {}),
                         "by_horizon": _marginal_by_horizon(samples),
                         **(_aggregate_univariate(samples) if samples else {})})
        ranking[name] = tuple(sorted(rows, key=lambda r: (r.get("crps", float("inf")), r["candidate_id"])))
    search_diagnostics["marginal_candidates"] = ranking
    if candidate_policy.exhaustive:
        search_diagnostics["candidate_policy"] = asdict(candidate_policy)
    from ._sqlite_codec import supports_model_spec

    search_diagnostics["marginal_candidate_specs"] = {
        name: {_spec_id(spec): spec for spec in dict.fromkeys((*marginal_specs[name], *preselected[name]))
               if supports_model_spec(spec)}
        for name in names
    }
    search_diagnostics["backtest_config"] = asdict(backtest)
    event("candidates.scored", inputs=len(ranking), candidates=sum(map(len, ranking.values())),
          combinations=len(combinations), rejections=len(rejections))
    if evaluation_start is not None:
        search_diagnostics["evaluation_start"] = evaluation_start
    if input_policies:
        search_diagnostics["input_policies"] = {name: asdict(item) for name, item in input_policies.items()}
    eligible_scores = combination_scores
    if policy.coverage_range is not None and fixed_specs is None:
        low, high = policy.coverage_range
        eligible_scores = [
            item for item in combination_scores if low <= item["aggregate_coverage"] <= high
        ]
    if _trial is not None:
        return _trial.evaluate(
            scores=combination_scores, specs=specifications_by_id, rows=backtest_rows,
            reference=dict(zip(names, reference, strict=True)), factor=factor_state,
            records=records, training=training, fits=operational_fits, rejections=rejections,
            details={**search_diagnostics, **search_details}, combinations=len(combinations),
            saved_paths=saved_paths,
        )
    if not eligible_scores and combination_scores and objective is None:
        raise IneligibleModelError("nenhuma combinação passou o guardrail de cobertura")
    if not eligible_scores and compare_specs is not None:
        raise IneligibleModelError("comparação operacional sem origens observadas em comum")
    if not eligible_scores and (promote_as or fixed_specs is not None or (incumbent is not None and objective is None)):
        raise ValidationError("seleção exige ao menos uma saída com backtest observado")
    winner = None
    if objective is not None:
        alternatives, reference_id, incumbent_id = central_challengers(
            combination_scores, objective=objective, names=names, reference=reference, incumbent=incumbent,
        )
        eligible_ids = {item["combination_id"] for item in eligible_scores}
        candidates = [item for item in alternatives if item["combination_id"] in eligible_ids]
        for item in combination_scores:
            if item["combination_id"] not in eligible_ids:
                item["central_rejections"] += ("cobertura fora do guardrail",)
        winner = min(candidates, key=lambda item: (item["aggregate_normalized_crps"], item["combination_id"]),
                     default=None)
        fallback_id = incumbent_id or reference_id
        search_diagnostics.update(
            search_details, objective=asdict(objective), reference_id=reference_id, incumbent_id=incumbent_id,
            decision="challenger" if winner is not None else "no_qualified_challenger",
            selected_combination_id=winner["combination_id"] if winner is not None else fallback_id,
        )
        if winner is None:
            winner = next((item for item in combination_scores if item["combination_id"] == fallback_id), None)
            winner_specs = dict(incumbent) if incumbent is not None else dict(zip(names, reference, strict=True))
        else:
            winner_specs = specifications_by_id[winner["combination_id"]]
    else:
        alternatives = eligible_scores
        if incumbent is not None:
            current_id = content_id("combination", incumbent)
            if all(score["combination_id"] != current_id for score in eligible_scores):
                raise ValidationError("combinação vigente sem backtest comparável ou inelegível no corte")
            alternatives = [score for score in eligible_scores if score["combination_id"] != current_id]
        winner = min(alternatives or eligible_scores, key=lambda item: item["aggregate_normalized_crps"], default=None)
        winner_specs = (specifications_by_id[winner["combination_id"]] if winner is not None
                        else dict(zip(names, reference, strict=True)))
    if compare_specs is not None:
        winner_specs = dict(fixed_specs)
        effective_id = content_id("combination", winner_specs)
        winner = next((score for score in eligible_scores if score["combination_id"] == effective_id), None)
    fitted = {}
    for name, spec in winner_specs.items():
        series = training[name]
        try:
            fit = operational_fits.get((name, spec)) or engine._make_run(series, spec)
            if not configured and (spec.family == "ar1" or isinstance(spec, ConfiguredSpec)):
                adapter_for(engine.models, spec).forecast(fit, backtest.horizon, seed=backtest.seed)
            fitted[name] = engine._save_fit(mark_factor_fit(fit, series, factor_state or {}, name))
        except IneligibleModelError as exc:
            if configured:
                raise
            fallback = (effective_fallback(engine, series, spec) if isinstance(spec, ConfiguredSpec)
                        else operational_spec(engine, series, EmpiricalLevelSpec()))
            if fallback == spec or fallback.family not in engine.models.families:
                raise
            fitted[name] = engine._save_fit(mark_factor_fit(
                engine._make_run(series, fallback), series, factor_state or {}, name,
            ))
            rejections.append({"input": name, "series_id": series.series_id, "origin": len(calendar),
                               "cutoff": series.cutoff, "candidate_id": _spec_id(spec), "family": spec.family,
                               "reason": str(exc), "fallback": fallback.family})
    final_errors = _pit_frame(names, winner_specs, records)
    if policy.max_dependency_errors is not None:
        final_errors = final_errors.tail(policy.max_dependency_errors)
    dependency = estimate_dependency(
        final_errors,
        names,
        mode=policy.dependency,
        min_paired_errors=policy.min_paired_errors,
        shrinkage=policy.shrinkage,
    )
    # Retain typed specifications and paired validation evidence for operational alternatives.
    search_diagnostics["alternatives"] = tuple({
        "combination_id": score["combination_id"],
        "specs": specifications_by_id[score["combination_id"]],
        "crps": score["aggregate_normalized_crps"],
        "coverage_by_output": {name: metrics["coverage"] for name, metrics in score["by_output"].items()},
        "origins": {name: metrics["by_horizon"][1]["n"] for name, metrics in score["by_output"].items()},
    } for score in eligible_scores if not score.get("central_rejections"))
    expression_ids = {name: node.expression_id for name, node in outputs.items()}
    input_revisions = {
        name: engine.get_series(str(leaves[name].source)).revision for name in names
    }
    payload = {
        "expression_ids": expression_ids,
        "selected_model_runs": {name: run.model_run_id for name, run in fitted.items()},
        "input_revisions": input_revisions,
        "metrics": winner,
        "dependency": dependency,
        "causal": causal,
        "scores": combination_scores,
        "rejections": rejections,
        "search_diagnostics": search_diagnostics,
        **({"common_factor": factor_state} if factor_state is not None else {}),
        "backtest_rows": content_id("backtest_rows", backtest_rows) if backtest_rows else None,
    }
    run = CompositionRun(
        content_id("composition", payload),
        expression_ids,
        {name: item.model_run_id for name, item in fitted.items()},
        winner_specs,
        input_revisions,
        ({
            "normalized_crps": winner["aggregate_normalized_crps"],
            "coverage": winner["aggregate_coverage"],
        } if winner is not None else {}),
        tuple(combination_scores),
        dependency,
        causal,
        rejections=tuple(rejections),
        search_diagnostics=search_diagnostics,
        backtest_rows=tuple(backtest_rows), common_factor=factor_state,
    )
    if policy.store_backtest_paths and hasattr(engine.repository, "save_selection_backtest_paths"):
        winner_id = content_id("combination", winner_specs)
        origins_archive = saved_paths.get(winner_id, {})
        if isinstance(origins_archive, bytes):
            from ._sqlite_codec import unpack

            origins_archive = unpack(origins_archive)
        paths_archive = {
            "specifications": {name: _spec_id(spec) for name, spec in winner_specs.items()},
            "origins": origins_archive,
        }
        with engine.repository.transaction():
            engine.repository.save_composition_run(run)
            engine.repository.save_selection_backtest_paths(run.composition_run_id, paths_archive)
    elif hasattr(engine.repository, "save_composition_run"):
        engine.repository.save_composition_run(run)
    if promote_as:
        if not hasattr(engine.repository, "set_composition_alias"):
            raise ValidationError("repositório não suporta aliases de composição")
        engine.repository.set_composition_alias(promote_as, run.composition_run_id)
    return run


def operational_policy(state):
    """Apply the approved factor rule without repeating selection on monthly refits."""
    policy = CompositionPolicy(**state["composition_policy"])
    variant = state.get("factor_variant")
    if variant is None:
        return policy
    factor = replace(policy.common_factor, search=None, variant=variant)
    return replace(policy, joint_search=None, common_factor=factor)


def _admit_operational_specs(engine, series, specs, declared, backtest, name, origin, rejections):
    fits = {}

    def admit(spec):
        try:
            fit = engine._make_run(series, spec)
            adapter_for(engine.models, spec).forecast(fit, backtest.horizon, seed=backtest.seed)
        except IneligibleModelError as exc:
            rejections.append({
                "input": name, "series_id": series.series_id, "origin": origin, "cutoff": series.cutoff,
                "candidate_id": _spec_id(spec), "family": spec.family, "reason": str(exc), "fallback": None,
            })
        else:
            fits[spec] = fit

    for spec in specs:
        admit(spec)
    if any(declared is None or spec in declared for spec in fits):
        return fits, declared

    preferred = next(spec for spec in specs if declared is None or spec in declared)
    last_rejection = rejections[-1]
    fallback = effective_fallback(engine, series, preferred)
    if fallback not in specs and fallback.family in engine.models.families:
        admit(fallback)
    if fallback not in fits:
        reason = rejections[-1]["reason"]
        raise IneligibleModelError(f"{name}: sem candidato elegível para {backtest.horizon} passos: {reason}")
    last_rejection["fallback"] = fallback.family
    return fits, frozenset((fallback,)) if declared is not None else None


def _backtest_cells(output, origin, cutoff, targets, actual, mean, bounds, crps):
    return [
        {"output": output, "origin": origin, "cutoff": cutoff, "target": target, "horizon": h + 1,
         "actual": float(actual[h]), "mean": float(mean[h]), "lower": float(bounds[0, h]),
         "upper": float(bounds[1, h]), "error": float(actual[h] - mean[h]), "crps": float(crps[h])}
        for h, target in enumerate(targets)
    ]


def _search_diagnostics(names, preselected, combinations):
    tested = {name: len(set(specs)) for name, specs in zip(names, zip(*combinations), strict=True)}
    return {"combinations": len(combinations), "inputs": len(names),
            "inputs_varied": sum(count > 1 for count in tested.values()),
            "inputs_with_alternatives": sum(len(specs) > 1 for specs in preselected.values()),
            "distinct_specs_by_input": tested,
            "preselected_specs_by_input": {name: len(preselected[name]) for name in names}}


def _first_known_observation(leaves, calendar):
    deterministic = (_deterministic_source(leaf, None) for leaf in leaves.values() if leaf.mode != "forecast")
    return max((source.index.min() for source in deterministic if isinstance(source, pd.Series)),
               default=calendar[0])


def _impact_combinations(expression, objective, calendar, origins, names, preselected,
                         caches, reference, incumbent, limit):
    """Rank one-at-a-time substitutions on up to two shared historical origins."""
    leaves = collect_leaves({objective.output: expression})
    active = tuple(name for name in names if name in leaves)
    base = dict(zip(names, reference, strict=True))
    first, last = objective.cumulative_window
    probe_origins = []
    first_actual = _first_known_observation(leaves, calendar)
    alternatives = any(len(preselected[name]) > 1 for name in active)
    probe_horizons = dict.fromkeys((1, last)) if alternatives else ()
    for horizon in probe_horizons:
        for origin in reversed(origins):
            if origin + horizon > len(calendar) or calendar[origin] < first_actual:
                continue
            if all((_spec_id(base[name]), origin) in caches[name] for name in active):
                probe_origins.append(origin)
                break
    probes = []
    for origin in dict.fromkeys(probe_origins):
        targets = calendar[origin:origin + last]
        cutoff = calendar[origin - 1]
        raw = {name: caches[name][_spec_id(base[name]), origin][:, :len(targets)] for name in active}
        n_paths = next(iter(raw.values())).shape[0]
        paths = materialize_leaves(leaves, raw, targets, n_paths=n_paths, scenario=None,
                                   as_of=cutoff, use_vintages=True)
        predicted = evaluate_outputs({objective.output: expression}, paths)[objective.output]
        probes.append((origin, paths, predicted))
    rankings = []
    for position, name in enumerate(names):
        if name not in active:
            continue
        for spec in preselected[name]:
            if spec == base[name]:
                continue
            impacts = []
            for origin, paths, predicted in probes:
                candidate = caches[name].get((_spec_id(spec), origin))
                if candidate is None:
                    continue
                substituted = {**paths, leaves[name].expression_id: candidate[:, :predicted.shape[1]]}
                trial = evaluate_outputs({objective.output: expression}, substituted)[objective.output]
                impacts.append(forecast_impact(predicted, trial, first, last))
            if impacts:
                h1 = max(result[0] for result in impacts)
                accumulated = max(result[1] for result in impacts)
                rankings.append((position, spec, h1, accumulated, len(impacts)))
    ranks = sorted(rankings, key=lambda item: (
        -max(item[2], item[3] / (last - first + 1)), names[item[0]], _spec_id(item[1]),
    ))
    selected = [reference]
    if incumbent is not None:
        deployed = tuple(incumbent[name] for name in names)
        if deployed != reference:
            selected.append(deployed)
    first_by_input = {}
    extra = []
    for position, spec, *_ in ranks:
        trial = (*reference[:position], spec, *reference[position + 1:])
        if trial in selected:
            continue
        if position in first_by_input:
            extra.append(trial)
        else:
            first_by_input[position] = trial
    selected.extend((*first_by_input.values(), *extra)[:limit - len(selected)])
    details = {
        "impact_probe_origins": tuple(calendar[o - 1] for o, _, _ in probes),
        "impact_probes": tuple({
            "input": names[position], "candidate_id": _spec_id(spec),
            "h1": h1, "cumulative": accumulated, "n_origins": count,
        } for position, spec, h1, accumulated, count in ranks),
    }
    return selected, details


def _best_combinations(names, preselected, priorities, limit):
    """Enumerate the most promising combinations without materializing the grid."""
    choices = [sorted(preselected[name], key=lambda spec: priorities[name, _spec_id(spec)])
               for name in names]
    costs = [[priorities[name, _spec_id(spec)] for spec in choices[i]]
             for i, name in enumerate(names)]
    first = (0,) * len(choices)
    pending = [(sum(row[0] for row in costs), first)]
    visited = {first}
    result = []
    while pending and len(result) < limit:
        _, positions = heappop(pending)
        result.append(tuple(row[index] for row, index in zip(choices, positions)))
        for axis, index in enumerate(positions):
            if index + 1 == len(choices[axis]):
                continue
            neighbor = (*positions[:axis], index + 1, *positions[axis + 1:])
            if neighbor not in visited:
                visited.add(neighbor)
                heappush(pending, (sum(row[i] for row, i in zip(costs, neighbor)), neighbor))
    return result


def compose_outputs(
    engine: Any,
    outputs_input: ForecastVariable | Mapping[str, ForecastVariable],
    *,
    model_ref: str | CompositionRun,
    horizon: int,
    n_paths: int,
    seed: int,
    scenario: str | None,
    metadata: Mapping[str, Any] | None,
    persist: bool = True,
    balanced: bool = False,
    marginal_means: dict | None = None,
    fitted_runs: Mapping[str, ModelRun] | None = None,
) -> ComposedForecast:
    if horizon < 1 or n_paths < 2:
        raise ValidationError("horizon deve ser positivo e n_paths >=2")
    outputs = normalize_outputs(outputs_input)
    leaves = collect_leaves(outputs)
    if isinstance(model_ref, CompositionRun):
        run = model_ref
    else:
        if not hasattr(engine.repository, "get_composition_run"):
            raise ValidationError("repositório não suporta composições persistidas")
        try:
            run = engine.repository.get_composition_run(model_ref)
        except (KeyError, LookupError):
            run_id = engine.repository.get_composition_alias(model_ref)
            if run_id is None:
                raise ValidationError(f"composição/alias não encontrado: {model_ref}")
            run = engine.repository.get_composition_run(run_id)
    expression_ids = {name: node.expression_id for name, node in outputs.items()}
    if expression_ids != dict(run.expression_ids):
        raise ValidationError("a expressão reconstruída não corresponde ao CompositionRun")
    forecast_leaves = tuple(item for item in leaves.values() if item.mode == "forecast")
    _forecast_histories(engine, forecast_leaves)
    raw_paths: dict[str, FloatArray] = {}
    targets: pd.DatetimeIndex | None = None
    input_revisions: dict[str, int] = {}
    for leaf in sorted(forecast_leaves, key=lambda item: item.name):
        series = engine.get_series(str(leaf.source))
        expected_revision = run.input_revisions.get(leaf.name)
        if expected_revision != series.revision:
            raise ValidationError(f"entrada {leaf.name} mudou de revisão; refaça o treinamento")
        model_run = (fitted_runs[leaf.name] if fitted_runs is not None
                     else engine.repository.get_model_run(run.selected_model_runs[leaf.name]))
        if model_run.series_revision != series.revision or model_run.cutoff != series.cutoff:
            raise ValidationError(f"modelo obsoleto para {leaf.name}")
        adapter = adapter_for(engine.models, model_run.spec)
        stream = _origin_seed(seed, series.cutoff, "publication", leaf.name)
        distribution = adapter.forecast(model_run, horizon, seed=stream)
        if marginal_means is not None:
            marginal_means[leaf.name] = distribution.mean
        raw_paths[leaf.name] = (balanced_sample(distribution, n_paths, stream + 1) if balanced
                                else distribution.sample(n_paths, seed=stream + 1))
        offset = pd.tseries.frequencies.to_offset(series.frequency)
        leaf_targets = pd.date_range(series.cutoff + offset, periods=horizon, freq=series.frequency)
        if targets is None:
            targets = leaf_targets
        elif not targets.equals(leaf_targets):
            raise ValidationError("targets incompatíveis entre variáveis")
        input_revisions[leaf.name] = series.revision
    assert targets is not None
    factor = run.common_factor
    joint_paths, dependency = impose_rank_dependence(
        raw_paths, isolate_factor_entries(run.dependency, factor), seed=seed + 99,
        preserve=factor["loadings"] if factor is not None else (),
    )
    if factor is not None:
        temporal = factor_distribution(engine, factor, horizon)
        shared = factor_paths(
            factor, targets, n_paths, seed, balanced=balanced, distribution=temporal,
        ) if factor["policy"]["shared"] else None
        contributions = {}
        for name, loading in factor["loadings"].items():
            draws = shared if shared is not None else factor_paths(
                factor, targets, n_paths, seed, name, balanced=balanced, distribution=temporal,
            )
            last = engine.get_series(str(leaves[name].source)).values[-1]
            own = joint_paths[name]
            if name in factor["policy"].get("log_inputs", ()):
                levels = reconstruct_levels(own, draws, loading, last, logarithmic=True)
                joint_paths[name] = levels
                # Split the level change along the straight line in log space.
                # expm1(x)/x tends to 1 at zero, even for cancelling effects.
                common_change = np.cumsum(loading * draws, axis=1)
                change = np.cumsum(own + loading * draws, axis=1)
                slope = np.divide(levels - last, change, out=np.full_like(change, last),
                                  where=np.abs(change) > 1e-10)
                effect = (slope * common_change).mean(axis=0)
                contributions[name] = {"last": float(last), "factor": effect,
                                       "own": (levels - last).mean(axis=0) - effect}
                if marginal_means is not None:
                    marginal_means.pop(name, None)
                continue
            contributions[name] = {
                "last": float(last),
                "factor": np.cumsum(loading * draws.mean(axis=0)),
                "own": np.cumsum(own.mean(axis=0)),
            }
            joint_paths[name] = reconstruct_levels(own, draws, loading, last)
            if marginal_means is not None:
                central = factor_mean(factor, targets, temporal)
                marginal_means[name] = last + np.cumsum(marginal_means[name] + loading * central)
        metadata = {**(metadata or {}), "common_factor": factor, "factor_contributions": contributions}
        if shared is not None:
            metadata["factor_paths"] = shared
    leaf_paths = materialize_leaves(
        leaves,
        joint_paths,
        targets,
        n_paths=n_paths,
        scenario=scenario,
    )
    evaluated = evaluate_outputs(outputs, leaf_paths)
    distributions = {name: EmpiricalDistribution(paths) for name, paths in evaluated.items()}
    input_paths = {leaf.name: leaf_paths[leaf.expression_id] for leaf in leaves.values()
                   if leaf.mode != "constant"}
    if marginal_means is not None:
        metadata = {**(metadata or {}), "marginal_means": dict(marginal_means)}
    payload = {
        "composition_run_id": run.composition_run_id,
        "targets": targets,
        "expression_ids": expression_ids,
        "input_revisions": input_revisions,
        "scenario": scenario,
        "paths": {name: content_id("paths", paths) for name, paths in evaluated.items()},
        "input_paths": {name: content_id("paths", paths) for name, paths in input_paths.items()},
        "metadata": metadata or {},
    }
    result = ComposedForecast(
        content_id("composed_forecast", payload),
        run.composition_run_id,
        targets,
        distributions,
        expression_ids,
        run.selected_model_runs,
        input_revisions,
        dependency,
        scenario,
        metadata or {},
        input_paths=input_paths,
    )
    if persist and hasattr(engine.repository, "save_composed_forecast"):
        engine.repository.save_composed_forecast(result)
    return result


__all__ = [
    "ComposedForecast",
    "CompositionPolicy",
    "CompositionRun",
    "DependencyDiagnostics",
    "ForecastVariable",
    "compose_outputs",
    "train_expression",
]
