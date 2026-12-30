"""Persistent monthly closing for a versioned hierarchy of composed forecasts."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import reduce
from operator import add
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._sqlite_codec import pack
from .calendar_metrics import normalize_calendar_window
from .execution_trace import event, execution_field, execution_fields, operation, record_decision, set_cutoff, timed
from .adapters import adapter_for, operational_spec
from .configured_models import effective_fallback
from .selection_config import ConfiguredSpec, InputCandidatePolicy, MonthlySelectionObjective
from .operational import (
    OperationalFitError, local_substitutes, next_substitute, qualify_factor_levels, qualify_local, refit_dependency, resolve_fit,
)
from .publication import PublicationError, PublicationPolicy
from .refit import RefitPolicy, describe_fit, fit_decision, scheduled_refit, update_fitted_state
from .common_factor import CommonFactorPolicy, advance_common_factor, fit_common_factor, validate_factor_specs
from .model_config import comparison_table, effective_spec, store_version, validate_snapshot
from .attribution import ProjectionAttribution, _target_position, identity
from .candidate_policy import CandidatePolicy
from .composition import (
    ComposedForecast, CompositionPolicy, CompositionRun, ForecastVariable,
    _origin_seed, collect_leaves, evaluate_outputs, operational_policy,
)
from .contracts import (
    BacktestConfig, EmpiricalLevelSpec, IneligibleModelError, Observation, RepositoryConflictError,
    TimeSeries, ValidationError, content_id, utc_now,
)
from .detectors import CusumDetector, EwmaDetector
from .engine import ForecastEngine
from .sqlite_repository import SQLiteRepository, _timestamp_key

if TYPE_CHECKING:
    from .monthly_data import MonthlyData


@dataclass(frozen=True)
class HierarchyNode:
    node_id: str
    parent_id: str | None
    kind: Literal["leaf", "group", "total"]
    output_name: str
    formula_id: str | None = None
    formula_version: str | None = None


@dataclass(frozen=True)
class HierarchyVersion:
    nodes: tuple[HierarchyNode, ...]

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        by_id = {node.node_id: node for node in self.nodes}
        roots = [node for node in self.nodes if node.parent_id is None]
        if (len(roots) != 1 or roots[0].kind == "group" or len(by_id) != len(self.nodes)
                or len({node.output_name for node in self.nodes}) != len(self.nodes)):
            raise ValidationError("a hierarquia exige raiz única, IDs e saídas únicos")
        parents = {node.parent_id for node in self.nodes if node.parent_id is not None}
        for node in self.nodes:
            if (not node.node_id.strip() or not node.output_name.strip()
                    or node.kind not in ("leaf", "group", "total")
                    or (node.kind == "total" and node.parent_id is not None)):
                raise ValidationError("nó de hierarquia inválido")
            if node.kind == "leaf":
                if node.node_id in parents or not node.formula_id or not node.formula_version:
                    raise ValidationError("a folha exige fórmula versionada e não pode ter filhos")
            elif node.node_id not in parents or node.formula_id is not None or node.formula_version is not None:
                raise ValidationError("o agregado exige filhos e soma suas saídas")
            visited = {node.node_id}
            parent = node.parent_id
            while parent is not None:
                if parent not in by_id or parent in visited:
                    raise ValidationError("pai inexistente ou ciclo na hierarquia")
                visited.add(parent)
                parent = by_id[parent].parent_id

    @property
    def root(self):
        return next(node for node in self.nodes if node.parent_id is None)


@dataclass(frozen=True)
class KnownVintage:
    input_name: str
    target: pd.Timestamp
    as_of: pd.Timestamp
    value: float

    def __post_init__(self):
        target, as_of = pd.Timestamp(self.target), pd.Timestamp(self.as_of)
        value = float(self.value)
        if (not self.input_name.strip() or not _is_month_end(target) or as_of.tz is None
                or not np.isfinite(value)):
            raise ValidationError("vintage exige entrada, alvo no fim do mês, as_of com fuso e valor finito")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "value", value)


def _is_month_end(timestamp):
    return timestamp.tz is not None and timestamp.is_month_end and timestamp == timestamp.normalize()


def _finite_map(values):
    result = {name: float(value) for name, value in values.items()}
    if any(not name.strip() or not np.isfinite(value) for name, value in result.items()):
        raise ValidationError("entradas exigem nomes e valores finitos")
    return result


class MonthlyWorkflow:
    """Application service. Formulas are Python builders supplied by the consumer."""

    def __init__(
        self, engine: ForecastEngine, *,
        trace_level: Literal["off", "summary", "full"] = "summary",
        formulas: Mapping[tuple[str, str], Callable[[Mapping[str, ForecastVariable]], ForecastVariable]],
    ):
        if not isinstance(engine.repository, SQLiteRepository):
            raise ValidationError("o fechamento mensal requer SQLiteRepository")
        if trace_level not in ("off", "summary", "full"):
            raise ValidationError("trace_level deve ser off, summary ou full")
        self.trace_level = trace_level
        self.engine = engine
        self.repository = engine.repository
        self.formulas = dict(formulas)

    def _state(self, workflow_id):
        return self.repository._required("SELECT payload FROM workflows WHERE id=?", workflow_id)

    def _update(self, state):
        self.repository._sql(
            "UPDATE workflows SET hierarchy_id=?,champion_id=?,forecast_id=?,payload=? WHERE id=?",
            state["hierarchy_id"], state["champion_id"], state["forecast_id"],
            pack(state), state["workflow_id"],
        )

    def _store_tree(self, workflow_id, hierarchy):
        nodes = tuple(asdict(node) for node in hierarchy.nodes)
        version_id = content_id("hierarchy", (workflow_id, nodes))
        repo = self.repository
        if repo._sql("INSERT INTO hierarchy_versions VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
                     version_id, workflow_id, pack(nodes)).rowcount:
            for ordinal, node in enumerate(hierarchy.nodes):
                repo._sql("INSERT INTO hierarchy_nodes VALUES (?, ?, ?, ?, ?, ?)",
                          version_id, node.node_id, node.parent_id, node.kind, node.output_name, ordinal)
        return version_id

    def get_hierarchy(self, workflow_id: str, version_id: str | None = None) -> HierarchyVersion:
        version_id = version_id or self._state(workflow_id)["hierarchy_id"]
        rows = self.repository._required(
            "SELECT payload FROM hierarchy_versions WHERE id=? AND workflow_id=?",
            version_id, workflow_id,
        )
        return HierarchyVersion(tuple(HierarchyNode(**row) for row in rows))

    def get_model_config(self, workflow_id, version_id=None):
        """Get the active model configuration or a historical version."""
        if version_id is None:
            version_id = self._state(workflow_id)["model_config_id"]
        return self.repository._required(
            "SELECT payload FROM model_config_versions WHERE workflow_id=? AND id=?",
            workflow_id, version_id,
        )

    def list_model_configs(self, workflow_id):
        """Return the configuration history in activation order."""
        self._state(workflow_id)
        return self.repository._records(
            "SELECT payload FROM model_config_versions WHERE workflow_id=? ORDER BY sequence",
            workflow_id,
        )

    def preview_model_override(self, workflow_id, input_name, spec):
        """Fit a proposed replacement and compare it to the last valid edition."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            current = self.get_model_config(workflow_id, state["model_config_id"])
            replacement = effective_spec(state, input_name, spec, previous=current["specs"].get(input_name))
            specs = current["specs"] | {input_name: replacement}
            _, _, forecast, violations, token = validate_snapshot(self, state, specs)
            previous = self.get_latest_forecast(workflow_id)
            baseline = previous if previous is not None and previous.targets.equals(forecast.targets) else None
            return {
                "version_id": current["version_id"], "preview_token": token, "forecast": forecast,
                "comparison_forecast_id": baseline.forecast_id if baseline else None,
                "comparison": comparison_table(forecast, baseline), "violations": violations,
            }

    @operation
    def override_model(self, workflow_id, input_name, spec, *, analyst, rationale,
                       expected_version_id, preview_token=None, reissue=False):
        """Activate a replacement for one forecast input."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            current = self.get_model_config(workflow_id, state["model_config_id"])
            replacement = effective_spec(state, input_name, spec, previous=current["specs"].get(input_name))
            return self._activate_model_config(
                state, current["specs"] | {input_name: replacement}, action="override", input_name=input_name,
                analyst=analyst, rationale=rationale, expected_version_id=expected_version_id,
                reissue=reissue, preview_token=preview_token,
            )

    @operation
    def rollback_model_config(self, workflow_id, version_id, *, analyst, rationale,
                              expected_version_id, input_name=None, reissue=False):
        """Restore an entire version or only one input from it in a new version."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            current = self.get_model_config(workflow_id, state["model_config_id"])
            target = self.get_model_config(workflow_id, version_id)
            if input_name is None:
                specs = target["specs"]
            else:
                if input_name not in target["specs"] or input_name not in current["specs"]:
                    raise ValidationError(f"entrada prevista desconhecida: {input_name}")
                specs = current["specs"] | {input_name: target["specs"][input_name]}
            return self._activate_model_config(
                state, specs, action="rollback", input_name=input_name, restored_from=version_id,
                analyst=analyst, rationale=rationale, expected_version_id=expected_version_id,
                reissue=reissue,
            )

    def _activate_model_config(self, state, specs, *, action, analyst, rationale, expected_version_id,
                               reissue, input_name=None, restored_from=None, preview_token=None):
        if not isinstance(analyst, str) or not analyst.strip() or not isinstance(rationale, str) or not rationale.strip():
            raise ValidationError("informe o analista e a justificativa da alteração")
        if type(reissue) is not bool:
            raise ValidationError("reissue deve ser booleano")
        if expected_version_id != state["model_config_id"]:
            raise RepositoryConflictError("a versão ativa da configuração mudou")
        set_cutoff(state["cutoff"])
        wid = state["workflow_id"]
        current = self.get_model_config(wid, expected_version_id)
        if set(specs) != set(state["series"]):
            raise ValidationError("a configuração é incompatível com as entradas vigentes")
        # Validate changed specifications against current declarations. Unchanged inputs
        # already belong to the active configuration and are still fitted and checked below.
        specs = {name: effective_spec(state, name, spec) if spec != current["specs"][name] else spec
                 for name, spec in specs.items()}
        if restored_from is not None and input_name is None and "factor_variant" in state:
            restored = self.get_model_config(wid, restored_from)
            state["factor_variant"] = restored["factor_variant"]
        if specs == current["specs"] and state.get("factor_variant") == current.get("factor_variant") and not reissue:
            raise ValidationError("a configuração solicitada já está ativa")
        revision = store_version(self.repository, state, specs, action=action, analyst=analyst,
                                 rationale=rationale, restored_from=restored_from, input_name=input_name)
        version_id = revision["version_id"]
        run, fits, forecast, violations, current_token = validate_snapshot(self, state, specs, version_id=version_id)
        if preview_token is not None and preview_token != current_token:
            raise RepositoryConflictError("a prévia ficou obsoleta para os dados ou a política vigentes")
        if violations:
            raise PublicationError(violations)
        for fit in fits.values():
            self.engine._save_fit(fit)
        self.repository.save_composition_run(run)
        state.update(model_config_id=version_id, champion_id=run.composition_run_id)
        forecast_id = None
        if reissue:
            forecast_id = forecast.forecast_id
            self.repository.save_composed_forecast(forecast)
            self.repository._save_publication(wid, state["cutoff"], forecast_id)
            state.update(forecast_id=forecast_id, substitution_streak=0, publication={
                "status": "published", "failure": None, "cutoff": state["cutoff"], "horizon": state.get("issue_horizon", 24),
                "input_revisions": dict(forecast.input_revisions), "hierarchy_id": state["hierarchy_id"],
                "forecast_id": forecast_id, "last_valid_forecast_id": forecast_id,
                "selection_run_id": run.composition_run_id, "model_config_id": version_id,
                "attempts": ({
                    "status": "published", "source": action, "composition_run_id": run.composition_run_id,
                    "effective_combination_id": forecast.metadata["effective_combination_id"],
                },), "substitutions": (), "violations": (), "qualified_alternatives": 0,
                "review_recommended": False, "policy": state.get("publication_policy"),
                "seed": state["seed"], "n_paths": state["n_paths"],
                **({"common_factor": run.common_factor} if run.common_factor is not None else {}),
                **({"factor_variant": state["factor_variant"]} if "factor_variant" in state else {}),
            })
            record_decision(state["publication"])
        receipt = {**revision, "forecast_id": forecast_id, "reissue": reissue}
        self.repository._sql("UPDATE model_config_versions SET payload=? WHERE id=?", pack(receipt), version_id)
        self._update(state)
        last = self._last_batch(wid)
        self.repository._save_source_batch({
            "workflow_id": wid, "batch_id": "__config__:" + version_id, "kind": "model_config",
            "cutoff": state["cutoff"], "available_at": last["available_at"],
            "request_hash": version_id, "forecast_id": forecast_id, "hierarchy_id": state["hierarchy_id"],
            "model_config": receipt,
            **({"publication": state["publication"]} if reissue else {}),
        }, (), ())
        return receipt

    def get_latest_forecast(self, workflow_id: str) -> ComposedForecast | None:
        ref = self._state(workflow_id)["forecast_id"]
        return self.repository.get_composed_forecast(ref) if ref else None

    def get_backtest_metrics(
        self, workflow_id: str, *, output: str, base_date: str | pd.Timestamp | None = None,
        forecast_id: str | None = None,
    ) -> dict[str, Any]:
        """Recupera as métricas da seleção de uma publicação atual ou histórica."""
        forecast = self._published_forecast(self._state(workflow_id), base_date, forecast_id)
        return self.engine.get_backtest_metrics(forecast, output=output)

    def get_backtest_rows(
        self, workflow_id: str, *, output: str, cumulative: bool = False,
        base_date: str | pd.Timestamp | None = None, forecast_id: str | None = None,
    ) -> pd.DataFrame:
        """Return archived point or cumulative backtest cells for a published output."""
        result = self.get_backtest_metrics(workflow_id, output=output, base_date=base_date, forecast_id=forecast_id)
        return self.engine.get_backtest_rows(result["metrics_run_id"], output=output, cumulative=cumulative,
                                             combination_id=result["combination_id"])

    def explain_projection(
        self, workflow_id: str, *, output: str, period: int | str | pd.Timestamp,
        baseline: Mapping[str, float] | None = None, forecast_id: str | None = None,
        base_date: str | pd.Timestamp | None = None,
        n_permutations: int = 128, seed: int | None = None,
    ) -> ProjectionAttribution:
        """Explica um nó da árvore em relação aos realizados disponíveis na publicação."""
        state = self._state(workflow_id)
        forecast = self._published_forecast(state, base_date, forecast_id)
        outputs = self._archived_outputs(state, forecast)
        if output not in outputs:
            raise ValidationError(f"saída ausente no forecast: {output}")
        reference = forecast.metadata["attribution_baseline"] if baseline is None else baseline
        return self.engine.explain_projection(
            forecast, outputs[output], output=output, period=period, baseline=reference,
            n_permutations=n_permutations, seed=seed,
        )

    def analyze_month(
        self, workflow_id: str, *, output: str, period: int | str | pd.Timestamp,
        base_date: str | pd.Timestamp | None = None, forecast_id: str | None = None,
        baseline: Mapping[str, float] | None = None,
        actuals_version: Literal["original", "revised"] = "original",
        available_at: pd.Timestamp | None = None, n_permutations: int = 128, seed: int | None = None,
    ):
        """Explain a published projection and, when available, its realized error."""
        if actuals_version not in ("original", "revised"):
            raise ValidationError("actuals_version deve ser 'original' ou 'revised'")
        if available_at is not None and actuals_version != "revised":
            raise ValidationError("available_at requer actuals_version='revised'")
        as_of = None if available_at is None else _available_at(available_at)
        state = self._state(workflow_id)
        forecast = self._published_forecast(state, base_date, forecast_id)
        target = forecast.targets[_target_position(forecast.targets, period)]
        closing = self.get_closing(workflow_id, target)
        outputs = self._archived_outputs(state, forecast)
        if output not in outputs:
            raise ValidationError(f"saída ausente no forecast: {output}")
        reference = forecast.metadata["attribution_baseline"] if baseline is None else baseline
        projection = self.engine.explain_projection(
            forecast, outputs[output], output=output, period=target, baseline=reference,
            n_permutations=n_permutations, seed=seed,
        )
        actuals, error = None, None
        if closing is not None:
            if actuals_version == "original":
                actuals = closing["actuals"] | closing["known_actuals"]
            else:
                end = None if as_of is None else _timestamp_key(as_of)
                actuals = self._actuals_at(state, end, month=target, missing_ok=True)
        if actuals is not None:
            error = self.engine.explain_projection_error(
                forecast, outputs[output], output=output, period=target, actuals=actuals,
                n_permutations=n_permutations, seed=seed,
            )
        return {"forecast_id": forecast.forecast_id, "base_date": pd.Timestamp(forecast.metadata["cutoff"]),
                "target": target, "projection": projection, "error": error,
                "actuals_version": actuals_version, "available_at": as_of,
                "error_status": "ok" if error is not None else "actual_unavailable"}

    def _published_forecast(self, state, base_date, forecast_id):
        workflow_id = state["workflow_id"]
        if base_date is not None and forecast_id is not None:
            raise ValidationError("informe base_date ou forecast_id")
        if base_date is not None:
            zone = state["cutoff"].tz
            try:
                cutoff = pd.Timestamp(base_date)
                cutoff = (cutoff.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
                          if cutoff.tz is None else cutoff.tz_convert(zone))
            except (TypeError, ValueError) as exc:
                raise ValidationError("base_date deve ser um corte mensal no fuso do workflow") from exc
            if not _is_month_end(cutoff):
                raise ValidationError("base_date deve ser um corte mensal no fuso do workflow")
            row = self.repository._sql(
                "SELECT forecast_id FROM workflow_publications WHERE workflow_id=? AND cutoff=? "
                "ORDER BY sequence DESC LIMIT 1", workflow_id, _timestamp_key(cutoff),
            ).fetchone()
            if row is None:
                raise ValidationError("nenhuma previsão publicada para a data-base informada")
            forecast_id = row[0]
        if not (forecast_id or state["forecast_id"]):
            raise ValidationError("nenhuma previsão válida publicada para este workflow")
        forecast = self.engine.get_composed_forecast(forecast_id or state["forecast_id"])
        if forecast.metadata.get("workflow_id") != workflow_id:
            raise ValidationError("a previsão não pertence ao workflow informado")
        return forecast

    def _archived_outputs(self, state, forecast):
        if not forecast.input_paths:
            raise ValidationError("previsão arquivada sem trajetórias de entrada; publique uma nova previsão para atribuir")
        tree = self.get_hierarchy(state["workflow_id"], forecast.metadata["hierarchy_id"])
        variables = {name: ForecastVariable.leaf(name, mode="forecast", source=sid)
                     for name, sid in state["series"].items()}
        for name in state["known"]:
            source = pd.Series(forecast.input_paths[name][0], index=forecast.targets)
            variables[name] = self.engine.variable(name, source, mode="known")
        return self._build_graph(tree, variables)

    def get_closing(self, workflow_id, month):
        return self.repository._record(
            "SELECT payload FROM monthly_closings WHERE workflow_id=? AND month=?",
            workflow_id, _timestamp_key(month),
        )

    def get_reload(self, workflow_id: str, batch_id: str):
        """Return the recorded result of a source batch, or None if it is unknown."""
        return self.repository._record(
            "SELECT payload FROM source_batches WHERE workflow_id=? AND batch_id=?",
            workflow_id, batch_id,
        )

    def _last_batch(self, workflow_id):
        return self.repository._required(
            "SELECT payload FROM source_batches WHERE workflow_id=? "
            "ORDER BY available_at DESC, sequence DESC LIMIT 1", workflow_id,
        )

    def get_actuals_as_of(
        self, workflow_id: str, available_at: pd.Timestamp | None = None,
    ) -> dict[str, pd.Series]:
        """Reconstruct each input's realized series from data disclosed by available_at."""
        state = self._state(workflow_id)
        end = None if available_at is None else _timestamp_key(_available_at(available_at))
        return self._actuals_at(state, end)

    def _actuals_at(self, state, end, *, month=None, missing_ok=False):
        target = None if month is None else _timestamp_key(month)
        rows = self.repository._sql(
            """WITH ranked AS (
                SELECT v.input_name, v.target, v.value, ROW_NUMBER() OVER (
                    PARTITION BY v.input_name, v.target ORDER BY b.available_at DESC, b.sequence DESC
                ) AS rank
                FROM actual_versions v JOIN source_batches b USING (workflow_id, batch_id)
                WHERE v.workflow_id=? AND (? IS NULL OR b.available_at<=?)
                    AND (? IS NULL OR v.target=?)
            ) SELECT input_name, target, value FROM ranked WHERE rank=1 ORDER BY target""",
            state["workflow_id"], end, end, target, target,
        ).fetchall()
        if not rows:
            if missing_ok:
                return None
            raise ValidationError("histórico versionado indisponível para a data solicitada")
        by_input = {name: {} for name in (*state["series"], *state["known"])}
        for name, target, value in rows:
            by_input[name][pd.Timestamp(target).tz_convert(state["cutoff"].tz)] = value
        if month is not None:
            if any(not values for values in by_input.values()):
                raise ValidationError("realizados incompletos para a competência e disponibilidade solicitadas")
            return {name: values[month] for name, values in by_input.items()}
        return {name: pd.Series(values, dtype=float, name=name) for name, values in by_input.items()}

    def get_review(self, workflow_id, review_id):
        return self.repository._required(
            "SELECT payload FROM model_reviews WHERE id=? AND workflow_id=?",
            review_id, workflow_id,
        )

    def _known_rows(self, state):
        known = {name: {} for name in state["known"]}
        vintages = {name: {} for name in state["known"]}
        repo, wid = self.repository, state["workflow_id"]
        for name, target, value in repo._records(
            "SELECT payload FROM known_actuals WHERE workflow_id=? ORDER BY target", wid
        ):
            known[name][target] = value
        for name, target, as_of, value in repo._records(
            "SELECT payload FROM known_vintages WHERE workflow_id=? ORDER BY as_of", wid
        ):
            vintages[name][(target, as_of)] = value
        return known, vintages

    def _merge_vintages(self, previous, future):
        vintages = {name: dict(values) for name, values in previous.items()}
        for row in future:
            if row.input_name not in vintages:
                raise ValidationError(f"entrada conhecida desconhecida: {row.input_name}")
            self._merge_value(vintages[row.input_name], (row.target, row.as_of), row.value)
        return vintages

    @staticmethod
    def _new_vintages(previous, planned, *, earliest, allow_equal=False):
        additions = {name: {key: value for key, value in values.items() if key not in previous[name]}
                     for name, values in planned.items()}
        if any(as_of < earliest or (as_of == earliest and not allow_equal)
               for rows in additions.values() for _, as_of in rows):
            raise ValidationError("vintage novo tem data anterior ou igual à disponibilidade já registrada")
        return {name: rows for name, rows in additions.items() if rows}

    @staticmethod
    def _merge_value(values, key, value):
        if key in values and values[key] != value:
            raise RepositoryConflictError("realizado ou vintage já registrado com outro valor")
        values[key] = value

    def _persist_known(self, workflow_id, known, vintages, *, revise=False):
        conflict = "DO UPDATE SET payload=excluded.payload" if revise else "DO NOTHING"
        for name, values in known.items():
            for target, value in values.items():
                self.repository._sql(
                    "INSERT INTO known_actuals VALUES (?, ?, ?, ?) ON CONFLICT " + conflict,
                    workflow_id, name, _timestamp_key(target), pack((name, target, value)),
                )
        for name, values in vintages.items():
            for (target, as_of), value in values.items():
                self.repository._sql(
                    "INSERT INTO known_vintages VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    workflow_id, name, _timestamp_key(target), _timestamp_key(as_of),
                    pack((name, target, as_of, value)),
                )

    @staticmethod
    def _calendar(vintages, cutoff, available_at, horizon=24):
        if not vintages:
            return {}
        targets = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=horizon, freq="ME")
        calendar = {}
        for name, versions in vintages.items():
            ordered = sorted(versions.items(), key=lambda item: item[0][1])
            available = {target: value for (target, as_of), value in ordered if as_of <= available_at}
            if any(target not in available for target in targets):
                raise ValidationError(f"calendário de {name} incompleto para os próximos {horizon} meses")
            calendar[name] = {target: available[target] for target in targets}
        return calendar

    @timed("graph")
    def _outputs(self, state, hierarchy, cutoff, known, vintages, *, available_at=None):
        variables = {name: self.engine.variable(name, sid)
                     for name, sid in state["series"].items()}
        calendar = self._calendar(vintages, cutoff, available_at or cutoff, state.get("issue_horizon", 24))
        for name, values in known.items():
            rows = sorted(vintages[name].items(), key=lambda item: item[0][1])
            source = {target: value for target, value in values.items() if target <= cutoff}
            source.update(calendar[name])
            frame = pd.DataFrame(
                [(as_of.tz_convert("UTC"), target, value) for (target, as_of), value in rows],
                columns=["as_of", "target", "value"],
            )
            variables[name] = self.engine.variable(
                name, pd.Series(source, dtype=float).sort_index(), mode="known", vintages=frame,
            )
        outputs = self._build_graph(hierarchy, variables)
        event("graph.validated", hierarchy_id=state["hierarchy_id"], root=hierarchy.root.output_name,
              nodes=[{"id": node.node_id, "parent": node.parent_id, "kind": node.kind,
                      "output": node.output_name, "formula": node.formula_id, "version": node.formula_version,
                      "inputs": sorted(name for name, leaf in collect_leaves(
                          {node.output_name: outputs[node.output_name]}).items()
                          if leaf.mode != "constant") if node.kind == "leaf" else []}
                     for node in hierarchy.nodes])
        return outputs

    def _build_graph(self, hierarchy, variables):
        children = {node.node_id: [] for node in hierarchy.nodes}
        for node in hierarchy.nodes:
            if node.parent_id is not None:
                children[node.parent_id].append(node)
        outputs = {}

        def build(node):
            if node.kind == "leaf":
                try:
                    formula = self.formulas[node.formula_id, node.formula_version]
                except KeyError as exc:
                    raise ValidationError(f"fórmula indisponível: {node.formula_id}/{node.formula_version}") from exc
                expression = formula(dict(variables))
                if not isinstance(expression, ForecastVariable):
                    raise ValidationError("a fórmula deve construir uma ForecastVariable")
                result = self.engine.transform(
                    node.formula_id, identity, expression, version=node.formula_version,
                )
            else:
                result = reduce(add, (build(child) for child in children[node.node_id]))
            outputs[node.output_name] = result
            return result

        build(hierarchy.root)
        leaves = collect_leaves(outputs)
        used = {name for name, leaf in leaves.items() if leaf.mode in ("known", "forecast")}
        if (used != set(variables)
                or any(leaf is not variables[name] for name, leaf in leaves.items() if name in used)
                or any(leaf.mode == "scenario" for leaf in leaves.values())):
            raise ValidationError("as fórmulas devem usar as entradas declaradas e constantes")
        return outputs

    @operation
    def run_monthly_backtest(
        self, workflow_id, *, policies=None, start=None, end=None, output=None,
        cumulative_window=(1, 6), fiscal_year_end_month=None, min_calibration=20,
        evaluation_end=None, calibration_lookback=None, calibration_allow_shrink=False,
        reference=None, budgets=None, data=None, hierarchy=None, seed=None, n_paths=None,
        include_graph=False, calendar_window=None,
    ):
        """Run a monthly backtest, optionally logging errors for an inclusive YYYY-MM window."""
        from .replay import replay
        return replay(self, workflow_id, policies=policies, start=start, end=end, output=output,
                      cumulative_window=cumulative_window, fiscal_year_end_month=fiscal_year_end_month,
                      min_calibration=min_calibration, evaluation_end=evaluation_end,
                      calibration_lookback=calibration_lookback, calibration_allow_shrink=calibration_allow_shrink,
                      reference=reference, budgets=budgets, data=data, hierarchy=hierarchy,
                      seed=seed, n_paths=n_paths, include_graph=include_graph, calendar_window=calendar_window)

    replay = run_monthly_backtest

    @operation
    def evaluate_selected_models(
        self, workflow_id, *, base_date=None, forecast_id=None, start=None, end=None,
        evaluation_end=None, calendar_window=None, n_paths=None, historical="auto", monthly_analysis_id=None,
    ):
        """Explore the saved forecast and fixed-specification historical refits in the same graph."""
        from .retrospective import evaluate_selected_models

        report = evaluate_selected_models(self, workflow_id, base_date=base_date, forecast_id=forecast_id,
                                          start=start, end=end, evaluation_end=evaluation_end,
                                          calendar_window=calendar_window, n_paths=n_paths, historical=historical)
        analysis_id = monthly_analysis_id or self.repository.latest_monthly_analysis_id(workflow_id)
        if analysis_id is None:
            return report
        monthly = self.get_monthly_reselection(workflow_id, analysis_id, calendar_window=calendar_window)
        return replace(report, monthly_view=monthly)

    @operation
    def run_monthly_reselection(
        self, workflow_id, *, start, end, evaluation_end=None, calendar_window=None,
        history_mode="as_of", horizon=48, n_paths=None, backtest=None, candidate_policy=None,
        composition_policy=None, input_policies=None,
    ):
        """Reselect at each cutoff and project the next horizon months (48 by default).

        The operational publication and the backtest used to rank candidates are independent.
        """
        from .monthly_reselection import run_monthly_reselection

        return run_monthly_reselection(
            self, workflow_id, start=start, end=end, evaluation_end=evaluation_end,
            calendar_window=calendar_window, history_mode=history_mode, horizon=horizon, n_paths=n_paths,
            backtest=backtest, candidate_policy=candidate_policy, composition_policy=composition_policy,
            input_policies=input_policies,
        )

    def get_monthly_reselection(self, workflow_id, analysis_id, *, calendar_window=None):
        """Read a saved analysis without accessing the source data or fitting models."""
        from .monthly_reselection import load_monthly_reselection

        return load_monthly_reselection(self.repository, workflow_id, analysis_id, calendar_window)

    @operation
    def sync_and_report(
        self, workflow_id, hierarchy, data, *, monthly_start=None, monthly_end=None,
        monthly_history_mode="as_of", monthly_horizon=48, calendar_window=None, **initial_options,
    ):
        """Return (new closing receipts, graph report) after syncing the input snapshot.

        monthly_start enables incremental reselection with monthly_horizon future months. By default its final
        origin and scoring date follow the last closing. monthly_end caps the origins.
        """
        from .replay import _date
        from .retrospective import evaluate_selected_models

        if monthly_start is not None:
            _validate_issue_horizon(monthly_horizon)
        if monthly_end is not None and monthly_start is None:
            raise ValidationError("monthly_end exige monthly_start")
        if monthly_history_mode not in ("as_of", "revised"):
            raise ValidationError("monthly_history_mode deve ser as_of ou revised")
        if monthly_start is not None:
            from .monthly_data import MonthlyData

            if not isinstance(data, MonthlyData):
                raise ValidationError("sync_and_report exige um MonthlyData")
            start = _date(monthly_start, data.initial_cutoff)
            end = _date(monthly_end, data.initial_cutoff) if monthly_end is not None else None
            if end is not None and end < start:
                raise ValidationError("monthly_end deve ser igual ou posterior a monthly_start")

        receipts = self.sync_workflow(
            workflow_id, hierarchy, data, calendar_window=calendar_window, **initial_options,
        )
        last = self._state(workflow_id)["cutoff"]
        if monthly_start is None or start > last:
            return receipts, self.evaluate_selected_models(
                workflow_id, calendar_window=calendar_window, historical="published",
            )
        monthly = self.run_monthly_reselection(
            workflow_id, start=start, end=min(end, last) if end is not None else last, evaluation_end=last,
            calendar_window=calendar_window, history_mode=monthly_history_mode, horizon=monthly_horizon,
        )
        graph = evaluate_selected_models(
            self, workflow_id, base_date=None, forecast_id=None, start=None, end=None, evaluation_end=last,
            calendar_window=calendar_window, n_paths=None, historical="published",
        )
        return receipts, replace(graph, monthly_view=monthly)

    def inspect_execution(self, workflow_id, *, base_date=None, forecast_id=None, execution_id=None):
        """Inspect one archived publication decision, including a gap. Defaults to the last decision."""
        from .execution_report import ExecutionReport
        return ExecutionReport(self, workflow_id, base_date, forecast_id, execution_id)

    def get_publication(self, workflow_id):
        """Return the latest decision, including a possible gap at the current cutoff."""
        state = self._state(workflow_id)
        return state.get("publication", {"status": "published", "cutoff": state["cutoff"],
                                         "forecast_id": state["forecast_id"],
                                         "last_valid_forecast_id": state["forecast_id"]})

    def set_publication_policy(self, workflow_id, policy: PublicationPolicy | None):
        """Apply the declared contract from the next issue onward."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            if policy is None:
                state.pop("publication_policy", None)
            else:
                tree = self.get_hierarchy(workflow_id)
                policy.validate_names(set(state["series"]) | set(state["known"]),
                                      {node.output_name for node in tree.nodes})
                state["publication_policy"] = asdict(policy)
            self._update(state)

    def set_refit_policy(self, workflow_id: str, policy: RefitPolicy):
        """Apply the reestimation schedule from the next emission onward."""
        if not isinstance(policy, RefitPolicy):
            raise ValidationError("policy exige RefitPolicy")
        with self.repository.transaction():
            state = self._state(workflow_id)
            self._update({**state, "refit_policy": asdict(policy)})

    def _issue(self, state, outputs, cutoff, *, initial=None, previous=None, batch_id=None, scores=(), changes=()):
        set_cutoff(cutoff)
        forecast = self._try_publication(state, outputs, cutoff, initial=initial, previous=previous,
                                         batch_id=batch_id, scores=scores, changes=changes)
        record_decision(state["publication"])
        return forecast

    @timed("publication")
    def _try_publication(self, state, outputs, cutoff, *, initial=None, previous=None, batch_id=None,
                         scores=(), changes=()):
        """Try the approved fit and qualified substitutes inside the ingestion transaction."""
        policy = (PublicationPolicy(**state["publication_policy"])
                  if state.get("publication_policy") is not None else None)
        champion = initial or self.repository.get_composition_run(state["champion_id"])
        if {name: node.expression_id for name, node in outputs.items()} != dict(champion.expression_ids):
            raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
        if policy:
            policy.validate_names(set(state["series"]) | set(state["known"]), outputs)
        event("selection.applied", selection_run_id=champion.composition_run_id, inputs=len(champion.selected_specs),
              selected_models={name: repr(spec) for name, spec in champion.selected_specs.items()})
        attempts = []
        root = self.get_hierarchy(state["workflow_id"], state["hierarchy_id"]).root.output_name
        alternatives = tuple(policy.alternatives(champion, root)) if policy else ()
        leaves = collect_leaves(outputs)
        history = {name: self.engine.get_series(sid) for name, sid in state["series"].items()}
        fits, pit_records = {}, {}
        factor_policy = operational_policy(state).common_factor
        cadence = RefitPolicy(**(state.get("refit_policy") or {}))
        drift = {
            name for score in scores if score["persistent"]
            for name in collect_leaves({score["output_name"]: outputs[score["output_name"]]})
        } if cadence.every_months != 1 and cadence.on_persistent_drift else set()
        revised = cadence.revised_inputs(changes, state["cutoff"]) if changes and cadence.every_months > 1 else set()
        refits = {}
        reference_forecast = (previous if previous is not None and
                              previous.metadata.get("model_config_id") == state["model_config_id"] else None)
        prior_factor = reference_forecast.metadata.get("common_factor") if reference_forecast else None

        def build_fit(name, series, spec):
            prior = None
            if cadence.every_months != 1 and reference_forecast is not None:
                prior = self.repository.get_model_run(reference_forecast.selected_model_runs[name])
            factor_changed = bool(factor and (
                (name in factor[1]["loadings"] and "parameter_cutoff" not in factor[1])
                or (prior and prior.diagnostics.get("common_factor_residual", False)
                    and name not in factor[1]["loadings"])
            ))
            reason = fit_decision(cadence, series, prior, spec, persistent=name in drift,
                                  revised=name in revised, factor=factor_changed)
            if reason is None:
                if (not prior.diagnostics.get("common_factor_residual")
                        and prior.adapter_version == adapter_for(self.engine.models, spec).version
                        and prior.cutoff == series.cutoff and prior.series_revision == series.revision):
                    refits[name, spec] = {**describe_fit(prior, None), "action": "reused"}
                    return prior
                try:
                    updated = update_fitted_state(self.engine, series, prior)
                    if updated is not None:
                        adapter_for(self.engine.models, spec).forecast(
                            updated, state.get("issue_horizon", 24),
                            seed=_origin_seed(state["seed"], series.cutoff, "publication", name),
                        )
                except IneligibleModelError:
                    reason = "state_update_ineligible"
                else:
                    if updated is not None:
                        refits[name, spec] = describe_fit(updated, None)
                        return updated
                    reason = "state_update_unavailable"
            run = self.engine._make_run(series, spec)
            refits[name, spec] = describe_fit(run, reason)
            return run

        factor = None
        failed_specs, dependencies, failed_outputs = {}, [], []
        tried, attempted_effective, resolved = set(), set(), {}
        candidate, base_run = None, None
        forecast, changes = None, ()
        status = "not_published"
        local_candidates = None
        budget = policy.max_candidate_attempts if policy else 1

        local_remaining = policy.max_local_candidates if policy else 0
        recover_levels = set()
        factor_failed = False
        manual_config = not policy and self.get_model_config(
            state["workflow_id"], state["model_config_id"],
        )["action"] in ("override", "rollback")
        for _ in range(budget):
            if candidate and candidate.get("local"):
                local_remaining -= 1
            planned = candidate["specs"] if candidate else champion.selected_specs
            planned_id = content_id("combination", planned)
            tried.add(planned_id)
            attempt = {"combination_id": planned_id, "source": (
                           "local" if candidate and candidate.get("local") else "archived" if candidate else "approved"
                       ), "qualification": ({k: v for k, v in candidate.items() if k != "specs"}
                                         if candidate and not candidate.get("local") else None)}
            attempts.append(attempt)
            event("candidate.started", attempt=len(attempts), source=attempt["source"])
            try:
                if policy or manual_config or factor_policy:
                    if initial is not None and candidate is None:
                        run = initial
                    else:
                        if factor_policy and factor is None:
                            early = set(factor_policy.inputs) & (drift | revised)
                            if (cadence.every_months > 1 and not early and prior_factor
                                    and prior_factor["loadings"] and prior_factor["policy"] == asdict(factor_policy)
                                    and not scheduled_refit(cadence, cutoff, prior_factor.get(
                                        "parameter_cutoff", prior_factor["cutoff"]))):
                                factor = advance_common_factor(self.engine, history, cutoff, prior_factor)
                            if factor is None:
                                factor = self._fit_factor(history, cutoff, factor_policy, engine=self.engine)
                        run = self._resolve_for_issue(
                            state, outputs, champion, planned, history, fits, pit_records, leaves, factor=factor,
                            fit_builder=build_fit,
                        )
                else:
                    run = initial or self._refit(
                        state, outputs, previous=previous if cadence.every_months == 1 else None,
                        fit_builder=build_fit,
                    )
                base_run = base_run or run
                effective_id = content_id("combination", run.selected_specs)
                for name, spec in planned.items():
                    resolved[name, spec] = run.selected_specs[name]
                attempt.update(composition_run_id=run.composition_run_id, rejections=run.rejections,
                               effective_combination_id=effective_id,
                               evidence=run.search_diagnostics.get("publication_evidence", "selection"))
                attempt["refit"] = self._refit_details(run, refits, initial is run)
                duplicate = effective_id in attempted_effective
                attempted_effective.add(effective_id)
                tried.add(effective_id)
                if candidate and (candidate.get("local") or run.selected_specs != planned) and not duplicate:
                    attempt["current_qualification"] = qualify_local(
                        self.engine, outputs, state, run.selected_specs, base_run.selected_specs, root, policy,
                    )
                if duplicate:
                    attempt["status"] = "duplicate_effective_combination"
                elif attempt.get("current_qualification", {}).get("qualified") is False:
                    attempt["status"] = "qualification_failed"
                else:
                    forecast = self._emit(state, outputs, run, cutoff, batch_id=batch_id,
                                          policy=policy, attempt=attempt)
            except IneligibleModelError as exc:
                if policy is None and not manual_config and not factor_policy:
                    raise
                attempt.update(reason=str(exc), status="insufficient_evidence" if "composition_run_id" in attempt
                               else "ineligible")
                if factor_policy and factor is None and initial is None and state.get("factor_variant"):
                    # Repeating the same ineligible factor with a different local family cannot fix it.
                    factor_failed = True
                    break
                if isinstance(exc, OperationalFitError):
                    attempt["rejections"] = exc.rejections
                    for entry in exc.rejections:
                        if not entry["fallback"]:
                            failed_specs.setdefault(entry["input"], set()).add(planned[entry["input"]])
            else:
                if forecast is not None:
                    recovered = {row["input"] for row in run.rejections if row.get("fallback")}
                    attempt["status"] = "published"
                    changes = tuple({
                        "input": name, "approved_model": repr(champion.selected_specs[name]),
                        "effective_model": repr(spec), "temporary": True,
                        "cause": "ineligible_model" if name in recovered else "publication_contract",
                    } for name, spec in run.selected_specs.items() if spec != champion.selected_specs[name])
                    status = "published_with_alternative" if changes else "published"
                    state["forecast_id"] = forecast.forecast_id
                    break
                if "violations" in attempt:
                    attempt["status"] = "contract_violation"
                for violation in attempt.get("violations", ()):
                    if "input" in violation:
                        name = violation["input"]
                        if name in history:
                            if (run is base_run and "factor" in violation and policy.allow_qualified_alternatives
                                    and policy.allow_factor_level_fallback):
                                recover_levels.add(name)
                            failed_specs.setdefault(name, set()).add(run.selected_specs[name])
                        else:
                            failed_outputs.append((frozenset(), {}))  # A model change cannot fix a known input.
                    else:
                        affected = frozenset(collect_leaves(
                            {violation["output"]: outputs[violation["output"]]}
                        )) & history.keys()
                        if affected not in dependencies:
                            dependencies.append(affected)
                        failed_outputs.append((affected, run.selected_specs))
            base = base_run.selected_specs if base_run else champion.selected_specs
            candidate = next_substitute(alternatives, base, tried, failed_specs, dependencies, resolved,
                                        failed_outputs=failed_outputs)
            if (candidate is None and policy and policy.allow_qualified_alternatives
                    and local_remaining and base_run and (failed_specs or dependencies)):
                if local_candidates is None:
                    local_candidates = local_substitutes(
                        self.engine, factor[0] if factor else history, base, state.get("input_policies", {}),
                        CandidatePolicy(**state["candidate_policy"]), alternatives, failed_specs,
                        dependencies, policy.max_local_candidates,
                    )
                candidate = next_substitute(local_candidates, base, tried, failed_specs, dependencies, resolved,
                                            failed_outputs=failed_outputs)
            if candidate is None or (recover_levels and len(attempts) == budget - 1):
                break

        if (factor_failed and policy and policy.allow_qualified_alternatives and len(attempts) < budget):
            # Only an archived, paired and qualified PC1 alternative can replace a failed shared fit.
            from .joint_search import qualified_reference
            reference = qualified_reference(champion, root, policy)
            if reference:
                attempt = {"source": "factor_reference", "combination_id": reference["combination_id"],
                           "qualification": reference, "effective_combination_id": reference["combination_id"]}
                attempts.append(attempt)
                event("candidate.started", attempt=len(attempts), source=attempt["source"])
                fixed = replace(factor_policy, variant=reference["variant"])
                try:
                    factor = self._fit_factor(history, cutoff, fixed, engine=self.engine)
                    run = self._resolve_for_issue(state, outputs, champion, reference["specs"],
                                                  history, {}, {}, leaves, factor=factor,
                                                  fit_builder=build_fit)
                    if run.selected_specs != reference["specs"]:
                        raise IneligibleModelError("a referência exigiu outra substituição")
                    attempt.update(composition_run_id=run.composition_run_id, rejections=run.rejections,
                                   refit=self._refit_details(run, refits, False))
                    forecast = self._emit(state, outputs, run, cutoff, batch_id=batch_id,
                                          policy=policy, attempt=attempt)
                    attempt["status"] = "published" if forecast else "contract_violation"
                except IneligibleModelError as exc:
                    attempt.update(status="ineligible", reason=str(exc))
                if forecast:
                    state["forecast_id"] = forecast.forecast_id
                    status = "published_with_alternative"
                    changes = tuple({
                        "input": n, "cause": "ineligible_factor", "temporary": True,
                        "approved_model": repr(champion.selected_specs[n]), "effective_model": repr(s),
                    } for n, s in run.selected_specs.items()
                        if n in factor_policy.inputs or s != champion.selected_specs[n])

        if forecast is None and recover_levels and len(attempts) < budget:
            names = tuple(sorted(recover_levels))
            attempt = {"source": "factor_level", "level_inputs": names, "qualification": None,
                       "combination_id": content_id("factor_level", (base_run.composition_run_id, names))}
            attempts.append(attempt)
            event("candidate.started", attempt=len(attempts), source=attempt["source"])
            candidate = None
            try:
                run, evidence = qualify_factor_levels(
                    self.engine, outputs, state, base_run.selected_specs, names, root, policy,
                )
                attempt.update(composition_run_id=run.composition_run_id, rejections=run.rejections,
                               effective_combination_id=content_id("combination", run.selected_specs),
                               current_qualification=evidence, evidence="paired_factor_level",
                               refit=self._refit_details(run, {}, False))
                if evidence["qualified"]:
                    forecast = self._emit(state, outputs, run, cutoff, batch_id=batch_id,
                                          policy=policy, attempt=attempt)
                    attempt["status"] = "published" if forecast is not None else "contract_violation"
                else:
                    attempt["status"] = "qualification_failed"
            except IneligibleModelError as exc:
                attempt.update(reason=str(exc), status="insufficient_evidence")
            if forecast is not None:
                status = "published_with_alternative"
                state["forecast_id"] = forecast.forecast_id
                changes = tuple({
                    "input": name, "approved_model": repr(champion.selected_specs[name]),
                    "effective_model": repr(spec), "temporary": True,
                    "cause": "factor_level_fallback" if name in names else "ineligible_model",
                } for name, spec in run.selected_specs.items()
                    if name in names or spec != champion.selected_specs[name])

        if forecast is not None:
            failure = None
        elif factor_failed:
            failure = "ineligible_factor"
        elif candidate is not None or (recover_levels and len(attempts) >= budget
                                       and attempts[-1]["source"] != "factor_level"):
            failure = "attempt_budget_exhausted"
        elif local_candidates and not local_remaining and next_substitute(
                local_candidates, base, tried, failed_specs, dependencies, resolved, failed_outputs=failed_outputs):
            failure = "local_budget_exhausted"
        elif not alternatives and not local_candidates:
            failure = "no_qualified_alternative"
        else:
            failure = "no_applicable_alternative"
        state["input_revisions"] = {
            name: self.engine.get_series(sid).revision for name, sid in state["series"].items()
        }
        if state.get("publication", {}).get("cutoff") != cutoff:
            state["prior_substitution_streak"] = state.get("substitution_streak", 0)
        state["substitution_streak"] = state.get("prior_substitution_streak", 0) + 1 if changes else 0
        state["publication"] = {
            "review_recommended": state["substitution_streak"] >= 2 or forecast is None,
            "status": status, "failure": failure,
            "cutoff": cutoff, "horizon": state.get("issue_horizon", 24), "input_revisions": state["input_revisions"],
            "hierarchy_id": state["hierarchy_id"], "forecast_id": forecast.forecast_id if forecast else None,
            "last_valid_forecast_id": state.get("forecast_id"), "selection_run_id": state["champion_id"],
            "model_config_id": state["model_config_id"],
            "attempts": tuple(attempts), "substitutions": changes,
            "qualified_alternatives": len(alternatives),
            **({"factor_variant": state["factor_variant"]} if "factor_variant" in state else {}),
            **({"common_factor": (forecast.metadata["common_factor"] if forecast else
                                  factor[1] if factor else initial.common_factor if initial else None)}
               if factor_policy else {}),
            "violations": tuple(v for attempt in attempts for v in attempt.get("violations", ())),
            "policy": state.get("publication_policy"), "seed": state["seed"], "n_paths": state["n_paths"],
            "refit_policy": asdict(cadence),
            "refit": attempts[-1].get("refit", {}) if forecast is not None else {},
        }
        event("refit.decided", decisions=state["publication"]["refit"])
        return forecast

    def _refit_details(self, run, decisions, initial):
        return {
            name: decisions.get((name, run.selected_specs[name])) or describe_fit(
                self.repository.get_model_run(run_id), "initial_selection" if initial else "operational_fit",
            )
            for name, run_id in run.selected_model_runs.items()
        }

    @timed("simulation")
    def _emit(self, state, outputs, run, cutoff, *, batch_id=None, policy=None, attempt=None):
        baseline = {}
        for leaf in collect_leaves(outputs).values():
            if leaf.mode == "forecast":
                baseline[leaf.name] = float(self.engine.get_series(leaf.source).values[-1])
            elif leaf.mode == "known":
                baseline[leaf.name] = float(leaf.source.loc[cutoff])
        metadata = {"workflow_id": state["workflow_id"], "hierarchy_id": state["hierarchy_id"],
                    "selection_run_id": state["champion_id"], "cutoff": cutoff.isoformat(),
                    "model_config_id": state["model_config_id"],
                    "attribution_baseline": baseline}
        if batch_id is not None:
            metadata["source_batch_id"] = batch_id
        if policy:
            metadata["effective_combination_id"] = attempt["effective_combination_id"]
            if attempt["source"] == "factor_reference":
                metadata["factor_reference_id"] = attempt["qualification"]["joint_id"]
            comparison = attempt.get("current_qualification")
            if comparison:
                metadata["comparison_run_id"] = comparison["comparison_run_id"]
        horizon = state.get("issue_horizon", 24)
        event("simulation.configured", n_paths=state["n_paths"], seed=state["seed"], horizon=horizon)
        try:
            forecast = self.engine.compose(
                outputs, model_ref=run, horizon=horizon, n_paths=state["n_paths"], seed=state["seed"],
                metadata=metadata, publication_policy=policy,
            )
        except PublicationError as exc:
            if policy is None:
                raise
            event("simulation.rejected", violations=len(exc.violations))
            attempt["violations"] = exc.violations
            return None
        event("simulation.accepted", outputs=len(forecast.distributions))
        self.repository._save_publication(state["workflow_id"], cutoff, forecast.forecast_id)
        return forecast

    @operation
    def start_workflow(
        self, workflow_id: str, hierarchy: HierarchyVersion,
        histories: "Mapping[str, pd.Series | TimeSeries] | MonthlyData",
        *, known_actuals: Mapping[str, pd.Series] | None = None, vintages: tuple[KnownVintage, ...] = (),
        backtest: BacktestConfig | None = None, candidate_policy: CandidatePolicy | None = None,
        composition_policy: CompositionPolicy | None = None, selected_run: CompositionRun | None = None,
        input_policies: Mapping[str, InputCandidatePolicy] | None = None,
        seed: int = 42, n_paths: int = 5000,
        publication_policy: PublicationPolicy | None = None,
        refit_policy: RefitPolicy | None = None,
        calendar_window=None, issue_horizon=24,
    ) -> ComposedForecast | None:
        """Select and publish the initial baseline, optionally logging a fixed calendar window."""
        from .monthly_data import MonthlyData

        _validate_issue_horizon(issue_horizon)
        window = normalize_calendar_window(calendar_window)
        if isinstance(histories, MonthlyData):
            if known_actuals is not None or vintages:
                raise ValidationError("MonthlyData já fornece known_actuals e vintages")
            inputs = histories.initial_inputs()
            histories = inputs["histories"]
            known_actuals = inputs["known_actuals"]
            vintages = inputs["vintages"]
        if refit_policy is not None and not isinstance(refit_policy, RefitPolicy):
            raise ValidationError("refit_policy exige RefitPolicy")
        with self.repository.transaction():
            if not workflow_id.strip() or not histories or n_paths < 2:
                raise ValidationError("workflow exige ID, históricos e pelo menos dois caminhos")
            if self.repository._record("SELECT payload FROM workflows WHERE id=?", workflow_id):
                raise RepositoryConflictError("workflow já existe")
            known_actuals = known_actuals or {}
            vintages = tuple(vintages)
            if input_policies and (set(input_policies) - set(histories) or selected_run is not None):
                raise ValidationError("políticas por entrada exigem nomes forecast e ausência de selected_run")
            if set(histories) & set(known_actuals):
                raise ValidationError("nomes conhecidos e previstos devem ser distintos")
            sources = {}
            for name, source in histories.items():
                sid = source.series_id if isinstance(source, TimeSeries) else f"{workflow_id}/{name}"
                series = source if isinstance(source, TimeSeries) else TimeSeries.from_pandas(
                    sid, source, frequency="ME",
                )
                if (pd.tseries.frequencies.to_offset(series.frequency) != pd.offsets.MonthEnd()
                        or any(not _is_month_end(t) for t in series.timestamps)):
                    raise ValidationError("históricos exigem fechamentos mensais com timezone")
                if sid in sources.values() or self.repository._sql(
                    "SELECT 1 FROM workflow_series WHERE series_id=?", sid
                ).fetchone():
                    raise ValidationError("registre cada série uma vez e reutilize a variável nas fórmulas")
                self.engine.variable(name, series)
                sources[name] = sid
            registered = [self.engine.get_series(sid) for sid in sources.values()]
            cutoff = registered[0].cutoff
            set_cutoff(cutoff)
            event("inputs.registered", inputs=len(registered), known=len(known_actuals))
            zone = str(cutoff.tz)
            vintages = tuple(vintages)
            _validate_vintages(vintages, cutoff)
            if any(s.cutoff != cutoff or str(s.timestamps.tz) != zone for s in registered):
                raise ValidationError("históricos exigem mesmo corte e fuso")
            past = {name: _dated_values(series, zone, cutoff) for name, series in known_actuals.items()}
            for name, values in past.items():
                if not values or any(target not in values for target in pd.date_range(min(values), cutoff, freq="ME")):
                    raise ValidationError(f"histórico realizado de {name} incompleto")

            config = backtest or BacktestConfig(30, horizon=24, seed=seed)
            candidates = candidate_policy or CandidatePolicy()
            policy = composition_policy or CompositionPolicy(coverage_range=None)
            _validate_selection_config(config, policy)
            event("workflow.setup", n_cpus=self.engine.n_cpus, seed=seed, n_paths=n_paths, horizon=issue_horizon,
                  backtest=asdict(config), candidate_policy=asdict(candidates),
                  composition_policy=asdict(policy), refit_policy=asdict(refit_policy or RefitPolicy()),
                  publication_policy=asdict(publication_policy) if isinstance(publication_policy, PublicationPolicy) else None,
                  input_policies={name: asdict(declaration) for name, declaration in (input_policies or {}).items()})
            event("inputs.schema", columns=[
                {"input": name, "mode": "forecast", "n": len(series.values),
                 "start": series.timestamps[0], "end": series.cutoff, "frequency": series.frequency,
                 "revision": series.revision} for name, series in zip(sources, registered, strict=True)
            ] + [
                {"input": name, "mode": "known", "n": len(values), "start": min(values), "end": max(values),
                 "vintages": sum(v.input_name == name for v in vintages)} for name, values in past.items()
            ])
            state = {
                "workflow_id": workflow_id, "series": sources, "known": tuple(past),
                "hierarchy_id": self._store_tree(workflow_id, hierarchy), "cutoff": cutoff,
                "issue_horizon": issue_horizon,
                "seed": seed, "n_paths": n_paths, "pit_clip": self.engine.config.pit_clip,
                "backtest": asdict(config), "candidate_policy": asdict(candidates),
                "composition_policy": asdict(policy),
                "refit_policy": asdict(refit_policy or RefitPolicy()),
            }
            if input_policies:
                state["input_policies"] = dict(input_policies)
            planned = self._merge_vintages({name: {} for name in past}, vintages)
            outputs = self._outputs(state, hierarchy, cutoff, past, planned)
            if selected_run is not None and not isinstance(selected_run, CompositionRun):
                raise ValidationError("selected_run deve ser um CompositionRun")
            with execution_fields(calendar_window=window or execution_field("calendar_window")):
                run = selected_run or self.engine.backtest_expression(
                    outputs, backtest=config, candidate_policy=candidates, policy=policy, input_policies=input_policies,
                    publication_policy=publication_policy, publication_sample=(n_paths, seed),
                )
            if not run.causal:
                raise ValidationError("a seleção inicial precisa ser causal")
            selected_factor = CommonFactorPolicy(**run.common_factor["policy"]) if run.common_factor else None
            if policy.joint_search:
                joint = run.search_diagnostics.get("joint_search")
                if (not joint or joint["policy"] != asdict(policy.joint_search)
                        or joint["factor_policy"] != asdict(policy.common_factor)):
                    raise ValidationError("seleção incompatível com a busca conjunta")
                state["factor_variant"] = joint["selected"]
            if selected_factor != operational_policy(state).common_factor:
                raise ValidationError("a seleção inicial usa outra política de fator comum")
            if set(run.selected_model_runs) != set(sources) or set(run.selected_specs) != set(sources):
                raise ValidationError("a seleção inicial deve conter os modelos de todas as entradas previstas")
            for name, model_id in run.selected_model_runs.items():
                try:
                    model = self.repository.get_model_run(model_id)
                except KeyError as exc:
                    raise ValidationError(f"ajuste de {name} indisponível na base") from exc
                if model.series_id != sources[name] or model.spec != run.selected_specs[name]:
                    raise ValidationError(f"ajuste incompatível com a entrada {name}")
            self.repository.save_composition_run(run)
            state["champion_id"] = run.composition_run_id
            config_version = store_version(self.repository, state, run.selected_specs, action="initial")
            state["model_config_id"] = config_version["version_id"]
            if publication_policy is not None:
                state["publication_policy"] = asdict(publication_policy)
            state["forecast_id"] = None
            forecast = self._issue(state, outputs, cutoff, initial=run)
            self.repository._sql("INSERT INTO workflows VALUES (?, ?, ?, ?, ?)",
                                 workflow_id, state["hierarchy_id"], state["champion_id"],
                                 state["forecast_id"], pack(state))
            for name, sid in sources.items():
                self.repository._sql("INSERT INTO workflow_series VALUES (?, ?, ?)",
                                     workflow_id, name, sid)
            self._persist_known(workflow_id, past, planned)
            self.repository._save_source_batch({
                "workflow_id": workflow_id, "batch_id": "__initial__",
                "available_at": cutoff.tz_convert("UTC"), "cutoff": cutoff, "kind": "initial",
                "request_hash": "initial-snapshot", "forecast_id": state["forecast_id"],
                "publication": state["publication"], "hierarchy_id": state["hierarchy_id"],
                "initial_vintages": tuple(asdict(v) for v in vintages),
                "initial_config": {key: state.get(key) for key in (
                    "backtest", "candidate_policy", "composition_policy", "input_policies",
                    "publication_policy", "refit_policy", "seed", "n_paths",
                )},
            }, (
                (name, target, value)
                for name, values in (
                    past | {name: dict(zip(series.timestamps, series.values))
                            for name, series in zip(sources, registered, strict=True)}
                ).items()
                for target, value in values.items()
            ), ((series.series_id, None, series.revision) for series in registered))
            return forecast

    @staticmethod
    @timed("factor.fit")
    def _fit_factor(*args, **kwargs):
        return fit_common_factor(*args, **kwargs)

    @timed("refit")
    def _resolve_for_issue(self, state, outputs, champion, planned, histories, cache, pit_cache, leaves,
                           *, factor=None, fit_builder=None):
        fits, rejections = {}, []
        declarations = state.get("input_policies", {})
        training, factor_state = factor if factor is not None else (histories, None)
        if factor_state is not None:
            validate_factor_specs(CommonFactorPolicy(**factor_state["policy"]), {k: (v,) for k, v in planned.items()})
        for index, (name, series) in enumerate(training.items(), 1):
            started = perf_counter()
            event("refit.input.started", input=name, index=index, total=len(training), specification=repr(planned[name]))
            fit = resolve_fit(self.engine, series, name, planned[name], state["seed"], cache, rejections,
                              declaration=declarations.get(name), factor=factor_state, fit_builder=fit_builder,
                              horizon=state.get("issue_horizon", 24))
            event("refit.input.completed", input=name, completed=index, total=len(training),
                  duration_ms=round((perf_counter() - started) * 1000, 3),
                  model_run_id=fit.model_run_id if fit else None, specification=repr(fit.spec) if fit else None)
            if fit is not None:
                fits[name] = fit
        if len(fits) != len(histories):
            raise OperationalFitError(rejections)
        models = {name: fit.model_run_id for name, fit in fits.items()}
        specs = {name: fit.spec for name, fit in fits.items()}
        changed = specs != champion.selected_specs
        dependency = champion.dependency
        if changed and factor_state is None:
            dependency = refit_dependency(
                self.engine, leaves, specs, BacktestConfig(**state["backtest"]),
                CompositionPolicy(**state["composition_policy"]), pit_cache,
            )
        evidence = "eligibility_fallback" if rejections else "archived_combination" if changed else "selection"
        ids = {name: node.expression_id for name, node in outputs.items()}
        refit = CompositionRun(
            content_id("operational_refit", (champion.composition_run_id, ids, models, rejections, dependency, factor_state)
                       if factor_state is not None else (champion.composition_run_id, ids, models, rejections, dependency)),
            ids, models, specs, {name: fit.series_revision for name, fit in fits.items()},
            {}, (), dependency, champion.causal, rejections=tuple(rejections),
            search_diagnostics={"publication_evidence": evidence}, common_factor=factor_state,
        )
        self.repository.save_composition_run(refit)
        return refit

    @timed("refit")
    def _refit(self, state, outputs, *, allow_new_tree=False, previous=None, fit_builder=None):
        champion = self.repository.get_composition_run(state["champion_id"])
        ids = {name: node.expression_id for name, node in outputs.items()}
        if not allow_new_tree and ids != dict(champion.expression_ids):
            raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
        fits = {}
        rejections = []
        for index, (name, sid) in enumerate(state["series"].items(), 1):
            series = self.engine.get_series(sid)
            preferred = champion.selected_specs[name]
            spec = preferred if isinstance(preferred, ConfiguredSpec) else operational_spec(self.engine, series, preferred)
            started = perf_counter()
            event("refit.input.started", input=name, index=index, total=len(state["series"]), specification=repr(spec))
            reusable = () if previous is None else (
                previous.selected_model_runs[name], champion.selected_model_runs[name],
            )
            for run_id in reusable:
                run = self.repository.get_model_run(run_id)
                if (run.series_id, run.spec, run.series_revision, run.cutoff) == (
                    sid, spec, series.revision, series.cutoff,
                ):
                    fits[name] = run
                    break
            try:
                candidate = fits.get(name)
                if candidate is None:
                    candidate = (fit_builder(name, series, spec) if fit_builder
                                 else self.engine._make_run(series, spec))
                if spec.family == "ar1" or isinstance(spec, ConfiguredSpec):
                    adapter_for(self.engine.models, spec).forecast(candidate, state.get("issue_horizon", 24), seed=state["seed"])
            except IneligibleModelError as exc:
                fallback = (effective_fallback(self.engine, series, spec) if isinstance(spec, ConfiguredSpec)
                            else operational_spec(self.engine, series, EmpiricalLevelSpec()))
                if fallback == spec or fallback.family not in self.engine.models.families:
                    raise
                rejections.append({"input": name, "series_id": sid, "origin": len(series.values),
                                   "cutoff": series.cutoff, "family": spec.family,
                                   "reason": str(exc), "fallback": fallback.family})
                if isinstance(fallback, ConfiguredSpec):
                    replacement = self.engine._make_run(series, fallback)
                    adapter_for(self.engine.models, fallback).forecast(replacement, state.get("issue_horizon", 24), seed=state["seed"])
                    fits[name] = self.engine._save_fit(replacement)
                else:
                    fits[name] = self.engine.fit(sid, fallback)
            else:
                if name not in fits:
                    fits[name] = self.engine._save_fit(candidate)
            event("refit.input.completed", input=name, completed=index, total=len(state["series"]),
                  duration_ms=round((perf_counter() - started) * 1000, 3),
                  model_run_id=fits[name].model_run_id, specification=repr(fits[name].spec))
        models = {name: run.model_run_id for name, run in fits.items()}
        refit = CompositionRun(
            content_id("refit", (champion.composition_run_id, ids, models, rejections)), ids, models,
            {name: fit.spec for name, fit in fits.items()}, {name: fit.series_revision for name, fit in fits.items()},
            {}, (), champion.dependency, champion.causal,
            rejections=tuple(rejections),
        )
        self.repository.save_composition_run(refit)
        return refit

    def _current_histories(self, state, previous):
        histories = {name: self.engine.get_series(sid) for name, sid in state["series"].items()}
        expected = state.get("input_revisions") or previous.input_revisions
        if any(series.cutoff != state["cutoff"] or series.revision != expected[name]
               for name, series in histories.items()):
            raise RepositoryConflictError("a série mudou fora do fechamento")
        return histories

    @staticmethod
    def _realized_outputs(outputs, published, actuals):
        if published is not None and any(node.expression_id != published.expression_ids.get(name)
                                         for name, node in outputs.items()):
            raise ValidationError("as fórmulas carregadas diferem da previsão publicada")
        values = {leaf.expression_id: np.array([[
            actuals[leaf.name] if leaf.mode in ("forecast", "known") else float(leaf.source)
        ]]) for leaf in collect_leaves(outputs).values()}
        return {name: float(result[0, 0]) for name, result in evaluate_outputs(outputs, values).items()}

    @timed("monitoring")
    def _closing_scores(self, state, tree, outputs, previous, actuals):
        missing = (previous is None or previous.targets[0] != state["cutoff"] + pd.offsets.MonthEnd()
                   or state.get("publication", {}).get("status") == "not_published")
        realized = self._realized_outputs(outputs, None if missing else previous, actuals)
        if missing:
            # No H1 edition: preserve detector statistics but break the consecutive-sign streak.
            for node in tree.nodes:
                checkpoint = self.repository._record(
                    "SELECT payload FROM detector_checkpoints WHERE workflow_id=? AND node_id=?",
                    state["workflow_id"], node.node_id,
                )
                if checkpoint:
                    self.repository._sql(
                        "UPDATE detector_checkpoints SET payload=? WHERE workflow_id=? AND node_id=?",
                        pack({**checkpoint, "signs": ()}), state["workflow_id"], node.node_id,
                    )
            return tuple({"node_id": node.node_id, "output_name": node.output_name,
                          "actual": realized[node.output_name], "innovation": None, "pit": None, "z": None,
                          "signals": (), "persistent": False, "status": "missing_h1",
                          "attribution": {"status": "unavailable"}} for node in tree.nodes)
        scores = []
        for node in tree.nodes:
            output = node.output_name
            actual = realized[output]
            score = self._score(state["workflow_id"], node, previous, actual, state["pit_clip"])
            score["attribution"] = self._closing_attribution(previous, outputs[output], output, actuals, actual)
            scores.append(score)
        return tuple(scores)

    def _closing_attribution(self, forecast, expression, output, actuals, actual):
        if not forecast.input_paths:
            return {"status": "unavailable", "reason": "missing_input_paths"}
        result = {"status": "ok"}
        try:
            report = self.engine.explain_projection(
                forecast, expression, output=output, period=1, baseline=forecast.metadata["attribution_baseline"],
            )
            result["projection"] = {**asdict(report), "delta": report.delta}
        except ValidationError as exc:
            result.update(status="partial", projection_reason=str(exc))
        try:
            report = self.engine.explain_projection_error(
                forecast, expression, output=output, period=1, actuals=actuals, actual=actual,
            )
            result["error"] = {**asdict(report), "error": report.error, "context_gap": report.context_gap}
        except ValidationError as exc:
            result.update(status="partial" if "projection" in result else "unavailable", error_reason=str(exc))
        return result

    def _save_closing(self, state, month, previous, forecast, actuals, known_actuals, vintages, scores):
        workflow_id = state["workflow_id"]
        request_hash = _closing_hash(workflow_id, month, actuals, known_actuals, vintages)
        result = {
            "workflow_id": workflow_id, "month": month, "request_hash": request_hash,
            "hierarchy_id": state["hierarchy_id"],
            "previous_forecast_id": previous.forecast_id if previous and scores[0].get("status") != "missing_h1" else None,
            "forecast_id": forecast.forecast_id if forecast else None, "publication": state["publication"],
            "scores": scores, "idempotent_replay": False,
            "actuals": actuals, "known_actuals": known_actuals,
            "vintages": tuple(asdict(v) for v in vintages),
            "review_recommended": (month.month % 3 == 0 or any(s["persistent"] for s in scores)
                                   or state["publication"]["review_recommended"]),
        }
        key = _timestamp_key(month)
        self.repository._sql("INSERT INTO monthly_closings VALUES (?, ?, ?, ?, ?, ?, ?)",
                             workflow_id, key, result["hierarchy_id"], result["previous_forecast_id"],
                             result["forecast_id"], request_hash, pack(result))
        for score in scores:
            self.repository._sql("INSERT INTO monthly_scores VALUES (?, ?, ?, ?)",
                                 workflow_id, key, score["node_id"], pack(score))
        return result

    @operation
    def close_month(
        self, workflow_id: str, month: pd.Timestamp, actuals: Mapping[str, float],
        known_actuals: Mapping[str, float], *, vintages: tuple[KnownVintage, ...] = (),
    ):
        """Score a published forecast, append realizations, and issue the next forecast atomically."""
        month = pd.Timestamp(month)
        set_cutoff(month)
        if not _is_month_end(month):
            raise ValidationError("informe o fim do mês com timezone")
        actuals, known_actuals = _finite_map(actuals), _finite_map(known_actuals)
        vintages = tuple(vintages)
        request_hash = _closing_hash(workflow_id, month, actuals, known_actuals, vintages)
        with self.repository.transaction():
            stored = self.get_closing(workflow_id, month)
            if stored is not None:
                if stored["request_hash"] != request_hash:
                    raise RepositoryConflictError("fechamento já registrado com valores diferentes")
                return {**stored, "idempotent_replay": True}
            state = self._state(workflow_id)
            previous = self.get_latest_forecast(workflow_id)
            if (month != state["cutoff"] + pd.offsets.MonthEnd() or str(month.tz) != str(state["cutoff"].tz)
                    or set(actuals) != set(state["series"])
                    or set(known_actuals) != set(state["known"])):
                raise ValidationError("informe o próximo mês e todos os realizados das entradas declaradas")
            histories = self._current_histories(state, previous)
            tree = self.get_hierarchy(workflow_id, state["hierarchy_id"])
            journal_at = max(month, self._last_batch(workflow_id)["available_at"])
            previous_calendar_at = state.get("calendar_available_at", state["cutoff"])
            calendar_at = max(month, previous_calendar_at)
            _validate_vintages(vintages, month, available_at=calendar_at)
            known, old_planned = self._known_rows(state)
            past = {name: {month: value} for name, value in known_actuals.items()}
            for name, value in known_actuals.items():
                self._merge_value(known[name], month, value)
            planned = self._merge_vintages(old_planned, vintages)
            new_plans = self._new_vintages(
                old_planned, planned, earliest=previous_calendar_at,
            )
            outputs = self._outputs(state, tree, month, known, planned, available_at=calendar_at)
            scores = self._closing_scores(state, tree, outputs, previous, actuals | known_actuals)
            self._persist_known(workflow_id, past, new_plans)
            revisions = []
            for name, sid in state["series"].items():
                updated = self.engine.append_history(sid, [Observation(
                    month, actuals[name], content_id("observation", (workflow_id, name, month)),
                )])
                revisions.append((sid, histories[name].revision, updated.revision))
            cadence = RefitPolicy(**(state.get("refit_policy") or {}))
            forecast = self._issue(state, outputs, month, scores=scores,
                                   previous=previous if cadence.every_months != 1 else None)
            result = self._save_closing(state, month, previous, forecast, actuals, known_actuals, vintages, scores)
            self.repository._save_source_batch({
                "workflow_id": workflow_id, "batch_id": f"__close__:{_timestamp_key(month)}",
                "available_at": journal_at.tz_convert("UTC"), "cutoff": month, "kind": "close_month",
                "request_hash": request_hash, "forecast_id": result["forecast_id"],
                "hierarchy_id": state["hierarchy_id"], "publication": state["publication"],
                "previous_forecast_id": result["previous_forecast_id"],
            }, ((name, month, value) for name, value in (actuals | known_actuals).items()), revisions)
            self._update({**state, "cutoff": month,
                          "calendar_available_at": calendar_at})
            return result

    def close_months(self, workflow_id: str, data: "MonthlyData") -> list[dict]:
        """Register each closing from the snapshot and return the receipts in order."""
        from .monthly_data import MonthlyData

        if not isinstance(data, MonthlyData):
            raise ValidationError("close_months exige um MonthlyData")
        return [self.close_month(workflow_id, **closing) for closing in data.iter_closings()]

    @operation
    def sync_workflow(
        self, workflow_id: str, hierarchy: HierarchyVersion, data: "MonthlyData",
        *, composition_policy: CompositionPolicy | None = None, source_label: str | None = None,
        calendar_window=None, **initial_options,
    ) -> list[dict]:
        """Create or resume a workflow and return receipts for new closes.

        Initialization options apply on creation. Use reload_history for revisions
        and activate_hierarchy for a new tree.
        """
        from .monthly_data import MonthlyData

        if not isinstance(data, MonthlyData):
            raise ValidationError("sync_workflow exige um MonthlyData")
        if source_label is not None and not isinstance(source_label, str):
            raise ValidationError("source_label deve ser texto")
        if not isinstance(hierarchy, HierarchyVersion):
            raise ValidationError("sync_workflow exige uma HierarchyVersion")
        window = normalize_calendar_window(calendar_window)
        initial = data.initial_inputs()
        manifest = data.manifest()
        event("sync.input", source_label=source_label, hierarchy_nodes=len(hierarchy.nodes),
              n_cpus=self.engine.n_cpus, calendar_window=window, **manifest)
        with self.repository.transaction():
            state = self.repository._record("SELECT payload FROM workflows WHERE id=?", workflow_id)
            if state is None:
                policy = composition_policy or CompositionPolicy(
                    preselect_top_k=1, max_combinations=1, coverage_range=None, store_backtest_paths=True,
                )
                if initial_options.get("candidate_policy") is None:
                    initial_options["candidate_policy"] = CandidatePolicy.full_catalog()
                self.start_workflow(workflow_id, hierarchy, data, composition_policy=policy,
                                    calendar_window=window, **initial_options)
                cutoff = data.initial_cutoff
            else:
                cutoff = state["cutoff"]
                event("sync.resuming", message=f"sync.resuming cutoff={cutoff.date()} model_selection=unchanged",
                      cutoff=cutoff, hierarchy_id=state["hierarchy_id"], model_selection="unchanged",
                      n_paths=state["n_paths"], refit_policy=state.get("refit_policy"),
                      composition_policy=state["composition_policy"], backtest=state["backtest"])
                if hierarchy != self.get_hierarchy(workflow_id):
                    raise RepositoryConflictError("árvore diferente da vigente. Use activate_hierarchy")
                batch = self.get_reload(workflow_id, "__initial__")
                if (batch is None or data.initial_cutoff != batch["cutoff"]
                        or str(data.initial_cutoff.tz) != str(cutoff.tz)
                        or set(initial["histories"]) != set(state["series"])
                        or set(initial["known_actuals"]) != set(state["known"])):
                    raise RepositoryConflictError("corte inicial, fuso ou entradas incompatíveis com o workflow")
                actuals = self.get_actuals_as_of(workflow_id)
                for name, series in (initial["histories"] | initial["known_actuals"]).items():
                    if not series.equals(actuals[name].loc[:data.initial_cutoff]):
                        raise RepositoryConflictError("histórico inicial alterado. Use reload_history")
                _, registered_vintages = self._known_rows(state)
                self._check_sync_vintages(initial["vintages"], registered_vintages)
                for closing in data.iter_closings():
                    month = closing["month"]
                    if month > cutoff:
                        break
                    realized = closing["actuals"] | closing["known_actuals"]
                    if any(actuals[name].get(month) != value for name, value in realized.items()):
                        raise RepositoryConflictError("realizados já registrados foram alterados. Use reload_history")
                    self._check_sync_vintages(closing["vintages"], registered_vintages)

        pending = (closing for closing in data.iter_closings() if closing["month"] > cutoff)
        last = manifest["last_month"]
        total = max(0, 12 * (last.year - cutoff.year) + last.month - cutoff.month)
        receipts = []
        for index, closing in enumerate(pending, 1):
            event("sync.month.started", index=index, total=total, month=closing["month"])
            receipt = self.close_month(workflow_id, **closing)
            receipts.append(receipt)
            event("sync.month.completed", completed=index, total=total, month=closing["month"],
                  status=receipt["publication"]["status"])
        event("sync.completed", months=len(receipts),
              published=sum(bool(receipt["publication"]["forecast_id"]) for receipt in receipts))
        return receipts

    @staticmethod
    def _check_sync_vintages(vintages, registered):
        if any(registered[v.input_name].get((v.target, v.as_of)) != v.value for v in vintages):
            raise RepositoryConflictError("vintage anterior novo ou alterado. Use reload_history")

    @operation
    def reload_history(
        self, workflow_id: str, *, batch_id: str, available_at: pd.Timestamp,
        histories: Mapping[str, pd.Series | TimeSeries], known_actuals: Mapping[str, pd.Series],
        vintages: tuple[KnownVintage, ...] = (),
    ):
        """Load a complete realized snapshot and optionally close exactly one new month."""
        if not isinstance(batch_id, str) or not batch_id.strip() or batch_id.startswith("__"):
            raise ValidationError("informe um ID de lote não vazio e sem prefixo reservado '__'")
        available_at = _available_at(available_at)
        vintages = tuple(vintages)
        with self.repository.transaction():
            state = self._state(workflow_id)
            snapshots = _snapshots(state, histories, known_actuals)
            request_hash = content_id("reload", (
                workflow_id, _timestamp_key(available_at), _vintage_key(vintages),
                {name: tuple((_timestamp_key(t), value) for t, value in values.items())
                 for name, values in snapshots.items()},
            ))
            stored = self.get_reload(workflow_id, batch_id)
            if stored is not None:
                if stored["request_hash"] != request_hash:
                    raise RepositoryConflictError("ID de lote já registrado com outro conteúdo")
                return {**stored, "idempotent_replay": True}
            return self._apply_reload(state, batch_id, available_at, snapshots, vintages, request_hash)

    def _apply_reload(self, state, batch_id, available_at, snapshots, vintages, request_hash):
        workflow_id, old_cutoff = state["workflow_id"], state["cutoff"]
        previous = self.get_latest_forecast(workflow_id)
        histories = self._current_histories(state, previous)
        cutoff = max(snapshots[next(iter(histories))])
        set_cutoff(cutoff)
        if cutoff not in (old_cutoff, old_cutoff + pd.offsets.MonthEnd()) or any(max(rows) != cutoff for rows in snapshots.values()):
            raise ValidationError("a recarga exige corte comum no mês vigente ou exatamente no próximo mês")
        last_batch_at = self._last_batch(workflow_id)["available_at"]
        if available_at < max(last_batch_at, cutoff):
            raise ValidationError("lote disponível antes do corte ou da última carga registrada")
        _validate_vintages(vintages, cutoff, available_at=available_at)
        known, old_planned = self._known_rows(state)
        planned = self._merge_vintages(old_planned, vintages)
        new_plans = self._new_vintages(old_planned, planned, earliest=last_batch_at, allow_equal=True)
        before = known | {name: dict(zip(s.timestamps, s.values)) for name, s in histories.items()}
        changes = _changes(before, snapshots)
        retroactive = any(change["target"] <= old_cutoff for change in changes)
        advances = cutoff != old_cutoff
        horizon = state.get("issue_horizon", 24)
        calendar_before = self._calendar(old_planned, old_cutoff, state.get("calendar_available_at", old_cutoff), horizon)
        calendar_after = self._calendar(planned, cutoff, available_at, horizon)
        calendar_changed = any(calendar_before[name][target] != values[target]
                               for name, values in calendar_after.items()
                               for target in calendar_before[name].keys() & values.keys())
        republish = advances or retroactive or calendar_changed
        tree = self.get_hierarchy(workflow_id, state["hierarchy_id"])
        latest, closing, revisions = previous, None, {}
        if republish:
            outputs = self._outputs(state, tree, cutoff, {name: snapshots[name] for name in known}, planned,
                                    available_at=available_at)

        if advances:
            actuals = {name: snapshots[name][cutoff] for name in histories}
            known_actuals = {name: snapshots[name][cutoff] for name in state["known"]}
            scores = self._closing_scores(state, tree, outputs, previous, actuals | known_actuals)
        changed_names = {change["input_name"] for change in changes}
        for name in sorted(changed_names & histories.keys()):
            series = histories[name]
            if self.repository.list_monitoring_sessions(series.series_id):
                raise ValidationError("a recarga não pode contornar monitoramento univariado ativo")
            rows = snapshots[name]
            updated = replace(series, timestamps=pd.DatetimeIndex(rows), values=list(rows.values()),
                              revision=series.revision + 1)
            self.repository.update_series(updated, expected_revision=series.revision)
            revisions[name] = {"series_id": series.series_id, "previous_revision": series.revision,
                               "new_revision": updated.revision}
        known_updates = {name: {} for name in known}
        for change in changes:
            name = change["input_name"]
            if name in known_updates:
                known_updates[name][change["target"]] = change["new_value"]
        self._persist_known(workflow_id, known_updates, new_plans, revise=True)

        if republish:
            latest = self._issue(state, outputs, cutoff, previous=previous, batch_id=batch_id,
                                 scores=scores if advances else (), changes=changes)
        if advances:
            closing = self._save_closing(state, cutoff, previous, latest, actuals, known_actuals, vintages, scores)

        result = {
            "workflow_id": workflow_id, "batch_id": batch_id, "kind": "reload",
            "available_at": available_at, "previous_cutoff": old_cutoff, "cutoff": cutoff,
            "request_hash": request_hash, "changes": changes, "series_revisions": revisions,
            "hierarchy_id": state["hierarchy_id"],
            "previous_forecast_id": (closing["previous_forecast_id"] if closing is not None
                                     else previous.forecast_id if previous else None),
            "forecast_id": state["publication"]["forecast_id"] if "publication" in state else state["forecast_id"],
            "publication": state.get("publication", self.get_publication(workflow_id)),
            "republished": republish and latest is not None, "calendar_changed": calendar_changed,
            "vintages_added": sum(map(len, new_plans.values())),
            "new_vintages": tuple({"input_name": name, "target": target, "as_of": as_of, "value": value}
                                  for name, rows in new_plans.items()
                                  for (target, as_of), value in rows.items()),
            "retroactive": retroactive,
            "closed_month": cutoff if closing is not None else None,
            "review_recommended": (retroactive or (closing is not None and closing["review_recommended"])
                                   or state.get("publication", {}).get("review_recommended", False)),
            "idempotent_replay": False,
        }
        self.repository._save_source_batch(result, (
            (change["input_name"], change["target"], change["new_value"]) for change in changes
        ), (
            (row["series_id"], row["previous_revision"], row["new_revision"]) for row in revisions.values()
        ))
        if republish or new_plans:
            self._update({
                **state, "cutoff": cutoff,
                "calendar_available_at": available_at if republish else state.get("calendar_available_at", old_cutoff),
                "data_revision": state.get("data_revision", 0) + 1,
                "has_retroactive_data": state.get("has_retroactive_data", False) or retroactive,
            })
        return result

    def score_revised_month(self, workflow_id: str, month: pd.Timestamp, *, available_at=None):
        """Compare revised realizations with the original forecast without advancing detectors."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            month = pd.Timestamp(month)
            if not _is_month_end(month) or str(month.tz) != str(state["cutoff"].tz):
                raise ValidationError("informe a competência no fim do mês e no fuso do workflow")
            closing = self.get_closing(workflow_id, month)
            if closing is None:
                raise ValidationError("não há fechamento operacional para a competência solicitada")
            available_at = None if available_at is None else _available_at(available_at)
            end = None if available_at is None else _timestamp_key(available_at)
            values = self._actuals_at(state, end, month=month)
            if closing["previous_forecast_id"] is None:
                return {"workflow_id": workflow_id, "month": month, "status": "missing_h1",
                        "forecast_id": None, "scores": ()}
            previous = self.repository.get_composed_forecast(closing["previous_forecast_id"])
            tree = self.get_hierarchy(workflow_id, closing["hierarchy_id"])
            variables = {name: self.engine.variable(name, sid) for name, sid in state["series"].items()}
            variables.update({name: self.engine.variable(name, value, mode="known")
                              for name, value in values.items() if name in state["known"]})
            realized = self._realized_outputs(self._build_graph(tree, variables), previous, values)
            horizon_index = previous.targets.get_loc(month)
            scores = []
            for original in closing["scores"]:
                output = original["output_name"]
                revised = realized[output]
                pit, z = _pit_z(previous.distributions[output].paths[:, horizon_index], revised, state["pit_clip"])
                scores.append({"node_id": original["node_id"], "output_name": output,
                               "original_actual": original["actual"], "original_pit": original["pit"],
                               "original_z": original["z"], "revised_actual": revised,
                               "revised_pit": pit, "revised_z": z})
            return {"workflow_id": workflow_id, "month": month, "available_at": available_at,
                    "forecast_id": previous.forecast_id, "hierarchy_id": closing["hierarchy_id"],
                    "scores": tuple(scores)}

    def _score(self, workflow_id, node, previous, actual, clip):
        repo = self.repository
        state = repo._record(
            "SELECT payload FROM detector_checkpoints WHERE workflow_id=? AND node_id=?",
            workflow_id, node.node_id,
        )
        pit, z = _pit_z(previous.distributions[node.output_name].paths[:, 0], actual, clip)
        cusum = CusumDetector(reference=.4, threshold=6)
        ewma = EwmaDetector(smoothing=.15, limit_multiplier=3.6)
        signs = ()
        if state is not None:
            cusum.restore(state["cusum"])
            ewma.restore(state["ewma"])
            signs = state["signs"]
        cstats, creasons = cusum.update(z)
        estats, ereasons = ewma.update(z)
        signs = (*signs[-2:], int(np.sign(z)))
        directions = (["cusum_positive"] if signs == (1, 1, 1) else
                      ["cusum_negative"] if signs == (-1, -1, -1) else [])
        sustained = bool(directions) and (
            directions[0] in creasons or bool(ereasons) and np.sign(estats["statistic"]) == signs[0]
        )
        checkpoint = {"cusum": cusum.snapshot(), "ewma": ewma.snapshot(), "signs": signs}
        repo._sql("INSERT INTO detector_checkpoints VALUES (?, ?, ?) "
                  "ON CONFLICT(workflow_id,node_id) DO UPDATE SET payload=excluded.payload",
                  workflow_id, node.node_id, pack(checkpoint))
        reasons = (("point_anomaly",) if abs(z) >= 3 else ()) + creasons + ereasons
        return {"node_id": node.node_id, "output_name": node.output_name, "actual": actual,
                "innovation": actual - float(previous.distributions[node.output_name].mean[0]),
                "pit": pit, "z": z, "cusum": cstats, "ewma": estats,
                "signals": reasons, "persistent": sustained}

    @operation
    def review_models(
        self, workflow_id, *, backtest=None, candidate_policy=None, composition_policy=None,
        input_policies: Mapping[str, InputCandidatePolicy] | None = None,
        objective: MonthlySelectionObjective | None = None,
        calendar_window=None,
    ):
        """Compare the deployed combination with challengers at the current cutoff."""
        window = normalize_calendar_window(calendar_window)
        with self.repository.transaction():
            state = self._state(workflow_id)
            tree = self.get_hierarchy(workflow_id)
            cutoff = state["cutoff"]
            set_cutoff(cutoff)
            outputs = self._outputs(state, tree, cutoff, *self._known_rows(state),
                                    available_at=state.get("calendar_available_at", cutoff))
            champion = self.repository.get_composition_run(state["champion_id"])
            if {k: v.expression_id for k, v in outputs.items()} != dict(champion.expression_ids):
                raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
            previous = self.get_latest_forecast(workflow_id)
            histories = self._current_histories(state, previous)
            exploratory = state.get("has_retroactive_data", False)
            config = backtest or BacktestConfig(**state["backtest"])
            candidates = candidate_policy or CandidatePolicy(**state["candidate_policy"])
            active_policy = CompositionPolicy(**state["composition_policy"])
            policy = composition_policy or active_policy
            if (policy.common_factor != active_policy.common_factor
                    or policy.joint_search != active_policy.joint_search):
                raise ValidationError("compare mudanças na política de fator via replay")
            _validate_selection_config(config, policy)
            if policy.joint_search is None:
                policy = replace(policy, coverage_range=None)
            declarations = state.get("input_policies", {}) if input_policies is None else dict(input_policies)
        review_series = (fit_common_factor(histories, cutoff, operational_policy(state).common_factor, engine=self.engine)[0]
                         if policy.common_factor is not None else histories)
        incumbent = {
            name: operational_spec(self.engine, series, champion.selected_specs[name])
            for name, series in review_series.items()
        }
        with (
            execution_fields(calendar_window=window or execution_field("calendar_window")),
            SQLiteRepository(":memory:") as scratch,
        ):
            reviewer = ForecastEngine(
                repository=scratch, config=self.engine.config, models=self.engine.models,
                detectors=self.engine.detectors, n_cpus=self.engine.n_cpus,
            )
            for series in histories.values():
                scratch.add_series(series)
            challenger = reviewer.backtest_expression(
                outputs, backtest=config, candidate_policy=candidates, policy=policy,
                incumbent=incumbent, input_policies=declarations, objective=objective,
                incumbent_variant=state.get("factor_variant"),
                publication_sample=(state["n_paths"], state["seed"]),
                publication_policy=(PublicationPolicy(**state["publication_policy"])
                                    if state.get("publication_policy") else None),
            )
            fits = [scratch.get_model_run(ref) for ref in challenger.selected_model_runs.values()]
            backtest_paths = (scratch.get_selection_backtest_paths(challenger.composition_run_id)
                              if policy.store_backtest_paths else None)
        if exploratory:
            challenger = replace(challenger, causal=False, composition_run_id=content_id(
                "exploratory-composition", challenger.composition_run_id,
            ))

        with self.repository.transaction():
            # The publication contains arrays and dated factor scores.
            if content_id("workflow", self._state(workflow_id)) != content_id("workflow", state) or any(
                self.engine.get_series(s.series_id).revision != s.revision for s in histories.values()
            ):
                raise RepositoryConflictError("o workflow mudou durante a revisão")
            for fit in fits:
                self.repository.save_model_run(fit)
            self.repository.save_composition_run(challenger)
            if backtest_paths is not None:
                self.repository.save_selection_backtest_paths(challenger.composition_run_id, backtest_paths)

            def score(specs):
                key = content_id("combination", specs)
                return next((row for row in challenger.scores if row["combination_id"] == key), None)

            baseline, candidate = score(incumbent), score(challenger.selected_specs)
            data_revision = state.get("data_revision", 0)
            review_id = content_id("review", (
                workflow_id, state["hierarchy_id"], state["champion_id"],
                challenger.composition_run_id, config, candidates, policy,
            ) + ((data_revision,) if data_revision else ()))
            result = {
                "review_id": review_id, "cutoff": cutoff, "hierarchy_id": state["hierarchy_id"],
                "champion_id": state["champion_id"], "challenger_id": challenger.composition_run_id,
                "incumbent": baseline, "challenger": candidate, "scores": challenger.scores,
                "root_output": tree.root.output_name, "backtest": asdict(config),
                "candidate_policy": asdict(candidates), "composition_policy": asdict(policy),
                "search_diagnostics": challenger.search_diagnostics,
                "data_revision": data_revision, "exploratory": exploratory,
                "evaluation_basis": "revised_snapshot" if exploratory else "operational_history",
            }
            if policy.joint_search:
                joint = challenger.search_diagnostics["joint_search"]
                result.update(incumbent=joint["incumbent_score"], reference=joint["reference_score"],
                              decision=challenger.search_diagnostics["decision"])
                if result["decision"] == "no_qualified_challenger":
                    result["challenger"] = None
            elif objective is not None:
                result["decision"] = challenger.search_diagnostics["decision"]
                if result["decision"] == "no_qualified_challenger":
                    result["challenger"] = None
                result["reference"] = next(
                    (row for row in challenger.scores
                     if row["combination_id"] == challenger.search_diagnostics["reference_id"]), None,
                )
            self.repository._sql("INSERT INTO model_reviews VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                 review_id, workflow_id, challenger.composition_run_id, pack(result))
            return result

    @staticmethod
    def _qualified_for_promotion(review):
        if review["incumbent"] is None or review["challenger"] is None:
            return False
        baseline = review["incumbent"]["aggregate_normalized_crps"]
        challenger = review["challenger"]
        output = challenger["by_output"].get(review["root_output"])
        return (baseline > 0 and challenger["aggregate_normalized_crps"] <= .95 * baseline
                and output is not None and output["coverage"] >= .80
                and all(output["by_horizon"].get(h, {}).get("n", 0) > 0 for h in range(13, 25)))

    def approve_selection(
        self, workflow_id: str, review_id: str, *, analyst: str, rationale: str, long_horizon_adequate: bool,
    ):
        """Record analyst approval for a qualified challenger without rewriting forecasts."""
        if not analyst.strip() or not rationale.strip() or not isinstance(long_horizon_adequate, bool):
            raise ValidationError("informe o analista e a justificativa da aprovação")
        repo = self.repository
        with repo.transaction():
            review = self.get_review(workflow_id, review_id)
            approval = {"review_id": review_id, "analyst": analyst, "rationale": rationale,
                        "long_horizon_adequate": long_horizon_adequate}
            existing = repo._record("SELECT payload FROM selection_approvals WHERE review_id=?", review_id)
            if existing is not None:
                if any(existing[key] != value for key, value in approval.items()):
                    raise RepositoryConflictError("aprovação já registrada com outro conteúdo")
                return existing
            state = self._state(workflow_id)
            if (any(state[key] != review[key] for key in ("champion_id", "hierarchy_id", "cutoff"))
                    or state.get("data_revision", 0) != review.get("data_revision", 0)):
                raise RepositoryConflictError("a revisão ficou obsoleta para o workflow atual")
            if review.get("exploratory", False) or state.get("has_retroactive_data", False):
                raise ValidationError("a revisão exploratória exige backtest com dados disponíveis por origem para promoção")
            previous = self.get_latest_forecast(workflow_id)
            self._current_histories(state, previous)
            if review.get("decision") == "no_qualified_challenger":
                raise ValidationError("a revisão não encontrou um challenger elegível")
            if not long_horizon_adequate or not self._qualified_for_promotion(review):
                raise ValidationError("challenger não atende aos critérios de promoção")
            approval["approved_at"] = utc_now()
            repo._sql("INSERT INTO selection_approvals VALUES (?, ?)", review_id, pack(approval))
            challenger = self.repository.get_composition_run(review["challenger_id"])
            if "joint_search" in challenger.search_diagnostics:
                state["factor_variant"] = challenger.search_diagnostics["joint_search"]["selected"]
            version = store_version(repo, state, challenger.selected_specs, action="selection",
                                    analyst=analyst, rationale=rationale)
            self._update({**state, "champion_id": review["challenger_id"], "model_config_id": version["version_id"]})
            return approval

    @operation
    def activate_hierarchy(self, workflow_id, hierarchy):
        """Explicitly issue a new forecast at the current cutoff for a new tree."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            latest = self.get_latest_forecast(workflow_id)
            self._current_histories(state, latest)
            new_id = self._store_tree(workflow_id, hierarchy)
            if new_id == state["hierarchy_id"]:
                return latest if self.get_publication(workflow_id)["forecast_id"] else None
            state = {**state, "hierarchy_id": new_id}
            cutoff = state["cutoff"]
            set_cutoff(cutoff)
            outputs = self._outputs(state, hierarchy, cutoff, *self._known_rows(state),
                                    available_at=state.get("calendar_available_at", cutoff))
            # Bind the approved specifications to the new graph without promoting an effective fallback.
            approved = self.repository.get_composition_run(state["champion_id"])
            ids = {name: node.expression_id for name, node in outputs.items()}
            run = replace(approved, composition_run_id=content_id("hierarchy_selection", (approved.composition_run_id, ids)),
                          expression_ids=ids, metrics={}, scores=(), backtest_rows=(), search_diagnostics={})
            self.repository.save_composition_run(run)
            state["champion_id"] = run.composition_run_id
            forecast = self._issue(state, outputs, cutoff, previous=latest)
            last = self._last_batch(workflow_id)
            self.repository._save_source_batch({
                "workflow_id": workflow_id, "kind": "hierarchy", "cutoff": cutoff,
                "available_at": last["available_at"], "hierarchy_id": new_id,
                "batch_id": "__tree__:" + content_id("activation", (last["batch_id"], new_id)),
                "request_hash": new_id, "forecast_id": state["publication"]["forecast_id"],
                "publication": state["publication"],
            }, (), ())
            self.repository._sql("DELETE FROM detector_checkpoints WHERE workflow_id=?", workflow_id)
            self._update(state)
            return forecast


def _validate_issue_horizon(horizon):
    if type(horizon) is not int or not 1 <= horizon <= 48:
        raise ValidationError("horizon deve ser um inteiro entre 1 e 48 meses")


def _validate_selection_config(config, policy):
    if config.horizon != 24 or policy.confidence != .95:
        raise ValidationError("o backtest de seleção exige horizonte de 24 e cobertura nominal de 95%")


def _dated_values(series, zone, cutoff):
    values = {}
    for target, value in series.items():
        target, value = pd.Timestamp(target), float(value)
        if (not _is_month_end(target) or str(target.tz) != zone or target > cutoff
                or not np.isfinite(value) or target in values):
            raise ValidationError("histórico conhecido exige valores finitos, únicos e no calendário do workflow")
        values[target] = value
    return values


def _validate_vintages(vintages, cutoff, *, available_at=None):
    if any(str(v.target.tz) != str(cutoff.tz) for v in vintages):
        raise ValidationError("alvos dos vintages devem utilizar o fuso do workflow")
    if any(v.as_of > (available_at or cutoff) for v in vintages):
        raise ValidationError("vintage divulgado após o corte do fechamento")


def _available_at(value):
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("available_at exige data e fuso explícito") from exc
    if pd.isna(stamp) or stamp.tz is None:
        raise ValidationError("available_at exige data e fuso explícito")
    return stamp.tz_convert("UTC")


def _vintage_key(vintages):
    return sorted({(v.input_name, _timestamp_key(v.target), _timestamp_key(v.as_of), v.value)
                   for v in vintages})


def _closing_hash(workflow_id, month, actuals, known_actuals, vintages):
    return content_id("closing", (workflow_id, _timestamp_key(month), actuals, known_actuals,
                                  _vintage_key(vintages)))


def _pit_z(paths, actual, clip):
    pit = float((np.mean(paths < actual) + np.mean(paths <= actual)) / 2)
    return pit, float(norm.ppf(np.clip(pit, clip, 1 - clip)))


def _snapshots(state, histories, known_actuals):
    if set(histories) != set(state["series"]) or set(known_actuals) != set(state["known"]):
        raise ValidationError("a recarga exige todas as entradas declaradas, sem entradas extras")
    zone = str(state["cutoff"].tz)
    snapshots = {}
    for name, source in (dict(histories) | dict(known_actuals)).items():
        if isinstance(source, TimeSeries) and name in histories:
            if (source.series_id != state["series"][name]
                    or pd.tseries.frequencies.to_offset(source.frequency) != pd.offsets.MonthEnd()):
                raise ValidationError(f"identidade ou frequência diferente para {name}")
            source = pd.Series(source.values, index=source.timestamps)
        if not isinstance(source, pd.Series) or not isinstance(source.index, pd.DatetimeIndex):
            raise ValidationError(f"{name}: informe uma série com DatetimeIndex mensal")
        index = source.index
        if (str(index.tz) != zone or index.empty or not index.is_unique or not index.is_monotonic_increasing
                or not _is_month_end(index[0])
                or not index.equals(pd.date_range(index[0], periods=len(index), freq="ME"))):
            raise ValidationError(f"{name}: informe datas mensais crescentes e únicas, sem lacunas, no fuso do workflow")
        try:
            values = source.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name}: informe realizados numéricos finitos") from exc
        if not np.isfinite(values).all():
            raise ValidationError(f"{name}: informe realizados numéricos finitos")
        snapshots[name] = dict(zip(index, map(float, values)))
    return snapshots


def _changes(before, after):
    changes = []
    for name, current in sorted(after.items()):
        previous = before[name]
        if previous.keys() - current.keys():
            raise ValidationError(f"{name}: a recarga não pode remover competências registradas")
        for target, value in current.items():
            old = previous.get(target)
            if old != value:
                changes.append({"input_name": name, "target": target,
                                "previous_value": None if old is None else float(old), "new_value": value})
    return tuple(changes)
