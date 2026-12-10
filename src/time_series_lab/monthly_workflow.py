"""Persistent monthly closing for a versioned hierarchy of composed forecasts."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import reduce
from operator import add
from typing import Callable, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._sqlite_codec import pack
from .candidate_policy import CandidatePolicy
from .composition import (
    ComposedForecast, CompositionPolicy, CompositionRun, ForecastVariable,
    collect_leaves, evaluate_outputs,
)
from .contracts import BacktestConfig, Observation, RepositoryConflictError, TimeSeries, ValidationError, content_id, utc_now
from .detectors import CusumDetector, EwmaDetector
from .engine import ForecastEngine
from .sqlite_repository import SQLiteRepository, _timestamp_key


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
        formulas: Mapping[tuple[str, str], Callable[[Mapping[str, ForecastVariable]], ForecastVariable]],
    ):
        if not isinstance(engine.repository, SQLiteRepository):
            raise ValidationError("o fechamento mensal requer SQLiteRepository")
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

    def get_latest_forecast(self, workflow_id: str) -> ComposedForecast:
        return self.repository.get_composed_forecast(self._state(workflow_id)["forecast_id"])

    def get_closing(self, workflow_id, month):
        return self.repository._record(
            "SELECT payload FROM monthly_closings WHERE workflow_id=? AND month=?",
            workflow_id, _timestamp_key(month),
        )

    def get_review(self, workflow_id, review_id):
        return self.repository._required(
            "SELECT payload FROM model_reviews WHERE id=? AND workflow_id=?",
            review_id, workflow_id,
        )

    def _known_rows(self, state, *, past=None, future=(), previous_cutoff=None):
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
        for name, values in (past or {}).items():
            for target, value in values.items():
                self._merge_value(known[name], target, float(value))
        for row in future:
            if row.input_name not in vintages:
                raise ValidationError(f"entrada conhecida desconhecida: {row.input_name}")
            if (previous_cutoff is not None and row.as_of <= previous_cutoff
                    and (row.target, row.as_of) not in vintages[row.input_name]):
                raise ValidationError("vintage novo tem data anterior ao último fechamento")
            self._merge_value(vintages[row.input_name], (row.target, row.as_of), row.value)
        return known, vintages

    @staticmethod
    def _merge_value(values, key, value):
        if key in values and values[key] != value:
            raise RepositoryConflictError("realizado ou vintage já registrado com outro valor")
        values[key] = value

    def _persist_known(self, workflow_id, known, vintages):
        for name, values in known.items():
            for target, value in values.items():
                self.repository._sql(
                    "INSERT INTO known_actuals VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    workflow_id, name, _timestamp_key(target), pack((name, target, value)),
                )
        for name, values in vintages.items():
            for (target, as_of), value in values.items():
                self.repository._sql(
                    "INSERT INTO known_vintages VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    workflow_id, name, _timestamp_key(target), _timestamp_key(as_of),
                    pack((name, target, as_of, value)),
                )

    def _outputs(self, state, hierarchy, cutoff, known, vintages):
        variables = {name: self.engine.variable(name, sid)
                     for name, sid in state["series"].items()}
        calendar = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=24, freq="ME")
        for name, values in known.items():
            rows = sorted(vintages[name].items(), key=lambda item: item[0][1])
            available = {target: value for (target, as_of), value in rows if as_of <= cutoff}
            if any(target not in available for target in calendar):
                raise ValidationError(f"calendário de {name} incompleto para os próximos 24 meses")
            source = {target: value for target, value in values.items() if target <= cutoff}
            source.update({target: available[target] for target in calendar})
            frame = pd.DataFrame(
                [(as_of.tz_convert("UTC"), target, value) for (target, as_of), value in rows],
                columns=["as_of", "target", "value"],
            )
            variables[name] = self.engine.variable(
                name, pd.Series(source, dtype=float).sort_index(), mode="known", vintages=frame,
            )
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
                    node.formula_id, _identity, expression, version=node.formula_version,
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

    def _emit(self, state, outputs, run, cutoff):
        return self.engine.compose(
            outputs, model_ref=run, horizon=24, n_paths=state["n_paths"], seed=state["seed"],
            metadata={"workflow_id": state["workflow_id"], "hierarchy_id": state["hierarchy_id"],
                      "selection_run_id": state["champion_id"], "cutoff": cutoff.isoformat()},
        )

    def start_workflow(
        self, workflow_id: str, hierarchy: HierarchyVersion, histories: Mapping[str, pd.Series | TimeSeries],
        *, known_actuals: Mapping[str, pd.Series] | None = None, vintages: tuple[KnownVintage, ...] = (),
        backtest: BacktestConfig | None = None, candidate_policy: CandidatePolicy | None = None,
        composition_policy: CompositionPolicy | None = None, selected_run: CompositionRun | None = None,
        seed: int = 42, n_paths: int = 5000,
    ) -> ComposedForecast:
        """Select and publish the initial baseline, or attach a compatible approved run."""
        with self.repository.transaction():
            if not workflow_id.strip() or not histories or n_paths < 2:
                raise ValidationError("workflow exige ID, históricos e pelo menos dois caminhos")
            if self.repository._record("SELECT payload FROM workflows WHERE id=?", workflow_id):
                raise RepositoryConflictError("workflow já existe")
            known_actuals = known_actuals or {}
            vintages = tuple(vintages)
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
            zone = str(cutoff.tz)
            _validate_vintages(vintages, cutoff)
            if any(s.cutoff != cutoff or str(s.timestamps.tz) != zone for s in registered):
                raise ValidationError("históricos exigem mesmo corte e fuso")
            past = {name: _dated_values(series, zone, cutoff) for name, series in known_actuals.items()}
            common_start = max(series.timestamps[0] for series in registered)
            common_history = pd.date_range(common_start, cutoff, freq="ME")
            for name, values in past.items():
                if any(target not in values for target in common_history):
                    raise ValidationError(f"histórico realizado de {name} incompleto")

            config = backtest or BacktestConfig(30, horizon=24, seed=seed)
            candidates = candidate_policy or CandidatePolicy()
            policy = composition_policy or CompositionPolicy(coverage_range=None)
            _validate_selection_config(config, policy)
            state = {
                "workflow_id": workflow_id, "series": sources, "known": tuple(past),
                "hierarchy_id": self._store_tree(workflow_id, hierarchy), "cutoff": cutoff,
                "seed": seed, "n_paths": n_paths, "pit_clip": self.engine.config.pit_clip,
                "backtest": asdict(config), "candidate_policy": asdict(candidates),
                "composition_policy": asdict(policy),
            }
            known, planned = self._known_rows(state, past=past, future=vintages)
            outputs = self._outputs(state, hierarchy, cutoff, known, planned)
            if selected_run is not None and not isinstance(selected_run, CompositionRun):
                raise ValidationError("selected_run deve ser um CompositionRun")
            run = selected_run or self.engine.backtest_expression(
                outputs, backtest=config, candidate_policy=candidates, policy=policy,
            )
            if not run.causal:
                raise ValidationError("a seleção inicial precisa ser causal")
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
            forecast = self._emit(state, outputs, run, cutoff)
            state["forecast_id"] = forecast.forecast_id
            self.repository._sql("INSERT INTO workflows VALUES (?, ?, ?, ?, ?)",
                                 workflow_id, state["hierarchy_id"], state["champion_id"],
                                 forecast.forecast_id, pack(state))
            for name, sid in sources.items():
                self.repository._sql("INSERT INTO workflow_series VALUES (?, ?, ?)",
                                     workflow_id, name, sid)
            self._persist_known(workflow_id, past, planned)
            return forecast

    def _refit(self, state, outputs, *, allow_new_tree=False):
        champion = self.repository.get_composition_run(state["champion_id"])
        ids = {name: node.expression_id for name, node in outputs.items()}
        if not allow_new_tree and ids != dict(champion.expression_ids):
            raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
        fits = {name: self.engine.fit(sid, champion.selected_specs[name])
                for name, sid in state["series"].items()}
        models = {name: run.model_run_id for name, run in fits.items()}
        refit = CompositionRun(
            content_id("refit", (champion.composition_run_id, ids, models)), ids, models,
            champion.selected_specs, {name: fit.series_revision for name, fit in fits.items()},
            {}, (), champion.dependency, champion.causal,
        )
        self.repository.save_composition_run(refit)
        return refit

    def close_month(
        self, workflow_id: str, month: pd.Timestamp, actuals: Mapping[str, float],
        known_actuals: Mapping[str, float], *, vintages: tuple[KnownVintage, ...] = (),
    ):
        """Score a published forecast, append realizations, and issue the next forecast atomically."""
        month = pd.Timestamp(month)
        if not _is_month_end(month):
            raise ValidationError("informe o fim do mês com timezone")
        actuals, known_actuals = _finite_map(actuals), _finite_map(known_actuals)
        vintages = tuple(vintages)
        request_hash = content_id("closing", (
            workflow_id, _timestamp_key(month), actuals, known_actuals,
            sorted({(x.input_name, _timestamp_key(x.target), _timestamp_key(x.as_of), x.value)
                    for x in vintages}),
        ))
        with self.repository.transaction():
            stored = self.get_closing(workflow_id, month)
            if stored is not None:
                if stored["request_hash"] != request_hash:
                    raise RepositoryConflictError("fechamento já registrado com valores diferentes")
                return {**stored, "idempotent_replay": True}
            state = self._state(workflow_id)
            previous = self.repository.get_composed_forecast(state["forecast_id"])
            if (month != previous.targets[0] or str(month.tz) != str(state["cutoff"].tz)
                    or set(actuals) != set(state["series"])
                    or set(known_actuals) != set(state["known"])):
                raise ValidationError("informe o próximo mês e todos os realizados das entradas declaradas")
            for name, sid in state["series"].items():
                series = self.engine.get_series(sid)
                if series.cutoff != state["cutoff"] or series.revision != previous.input_revisions[name]:
                    raise RepositoryConflictError("a série mudou fora do fechamento")
            tree = self.get_hierarchy(workflow_id, previous.metadata["hierarchy_id"])
            past = {name: {month: value} for name, value in known_actuals.items()}
            _validate_vintages(vintages, month)
            known, planned = self._known_rows(
                state, past=past, future=vintages, previous_cutoff=state["cutoff"],
            )
            outputs = self._outputs(state, tree, month, known, planned)
            if {k: v.expression_id for k, v in outputs.items()} != dict(previous.expression_ids):
                raise ValidationError("as fórmulas carregadas diferem da previsão publicada")
            values = {leaf.expression_id: np.array([[
                (actuals | known_actuals)[leaf.name] if leaf.mode in ("forecast", "known")
                else float(leaf.source)
            ]]) for leaf in collect_leaves(outputs).values()}
            realized = evaluate_outputs(outputs, values)
            scores = tuple(self._score(workflow_id, node, previous,
                                       float(realized[node.output_name][0, 0]), state["pit_clip"])
                           for node in tree.nodes)
            self._persist_known(workflow_id, past, _group_vintages(vintages))
            for name, sid in state["series"].items():
                self.engine.append_history(sid, [Observation(
                    month, actuals[name], content_id("observation", (workflow_id, name, month)),
                )])
            refit = self._refit(state, outputs)
            forecast = self._emit(state, outputs, refit, month)
            result = {
                "workflow_id": workflow_id, "month": month, "request_hash": request_hash,
                "hierarchy_id": state["hierarchy_id"], "previous_forecast_id": previous.forecast_id,
                "forecast_id": forecast.forecast_id, "scores": scores, "idempotent_replay": False,
                "actuals": actuals, "known_actuals": known_actuals,
                "vintages": tuple(asdict(v) for v in vintages),
                "review_recommended": month.month % 3 == 0 or any(s["persistent"] for s in scores),
            }
            key = _timestamp_key(month)
            self.repository._sql("INSERT INTO monthly_closings VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 workflow_id, key, state["hierarchy_id"], previous.forecast_id,
                                 forecast.forecast_id, request_hash, pack(result))
            for score in scores:
                self.repository._sql("INSERT INTO monthly_scores VALUES (?, ?, ?, ?)",
                                     workflow_id, key, score["node_id"], pack(score))
            self._update({**state, "cutoff": month, "forecast_id": forecast.forecast_id})
            return result

    def _score(self, workflow_id, node, previous, actual, clip):
        repo = self.repository
        state = repo._record(
            "SELECT payload FROM detector_checkpoints WHERE workflow_id=? AND node_id=?",
            workflow_id, node.node_id,
        )
        paths = previous.distributions[node.output_name].paths[:, 0]
        pit = float(np.mean(paths <= actual))
        z = float(norm.ppf(np.clip(pit, clip, 1 - clip)))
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
                "pit": pit, "z": z, "cusum": cstats, "ewma": estats,
                "signals": reasons, "persistent": sustained}

    def review_models(self, workflow_id, *, backtest=None, candidate_policy=None, composition_policy=None):
        with self.repository.transaction():
            state = self._state(workflow_id)
            tree = self.get_hierarchy(workflow_id)
            cutoff = state["cutoff"]
            outputs = self._outputs(state, tree, cutoff, *self._known_rows(state))
            champion = self.repository.get_composition_run(state["champion_id"])
            if {k: v.expression_id for k, v in outputs.items()} != dict(champion.expression_ids):
                raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
            previous = self.repository.get_composed_forecast(state["forecast_id"])
            histories = {name: self.engine.get_series(sid) for name, sid in state["series"].items()}
            for name, series in histories.items():
                if series.cutoff != cutoff or series.revision != previous.input_revisions[name]:
                    raise RepositoryConflictError("a série mudou fora do fechamento")
            config = backtest or BacktestConfig(**state["backtest"])
            candidates = candidate_policy or CandidatePolicy(**state["candidate_policy"])
            policy = composition_policy or CompositionPolicy(**state["composition_policy"])
            _validate_selection_config(config, policy)
            policy = replace(policy, coverage_range=None)
        with SQLiteRepository(":memory:") as scratch:
            reviewer = ForecastEngine(
                repository=scratch, config=self.engine.config, models=self.engine.models,
                detectors=self.engine.detectors,
            )
            for series in histories.values():
                scratch.add_series(series)
            challenger = reviewer.backtest_expression(
                outputs, backtest=config, candidate_policy=candidates, policy=policy,
                incumbent=champion.selected_specs,
            )
            fits = [scratch.get_model_run(ref) for ref in challenger.selected_model_runs.values()]

        with self.repository.transaction():
            if self._state(workflow_id) != state or any(
                self.engine.get_series(s.series_id).revision != s.revision for s in histories.values()
            ):
                raise RepositoryConflictError("o workflow mudou durante a revisão")
            for fit in fits:
                self.repository.save_model_run(fit)
            self.repository.save_composition_run(challenger)

            def score(specs):
                key = content_id("combination", specs)
                return next(row for row in challenger.scores if row["combination_id"] == key)

            baseline, candidate = score(champion.selected_specs), score(challenger.selected_specs)
            review_id = content_id("review", (
                workflow_id, state["hierarchy_id"], state["champion_id"],
                challenger.composition_run_id, config, candidates, policy,
            ))
            result = {
                "review_id": review_id, "cutoff": cutoff, "hierarchy_id": state["hierarchy_id"],
                "champion_id": state["champion_id"], "challenger_id": challenger.composition_run_id,
                "incumbent": baseline, "challenger": candidate, "scores": challenger.scores,
                "root_output": tree.root.output_name, "backtest": asdict(config),
                "candidate_policy": asdict(candidates), "composition_policy": asdict(policy),
            }
            self.repository._sql("INSERT INTO model_reviews VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                 review_id, workflow_id, challenger.composition_run_id, pack(result))
            return result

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
            if any(state[key] != review[key] for key in ("champion_id", "hierarchy_id", "cutoff")):
                raise RepositoryConflictError("a revisão ficou obsoleta para o workflow atual")
            previous = self.get_latest_forecast(workflow_id)
            if any(self.engine.get_series(sid).revision != previous.input_revisions[name]
                   for name, sid in state["series"].items()):
                raise RepositoryConflictError("a série mudou fora do fechamento")
            baseline = review["incumbent"]["aggregate_normalized_crps"]
            challenger = review["challenger"]
            output = challenger["by_output"][review["root_output"]]
            if (not long_horizon_adequate or baseline <= 0
                    or challenger["aggregate_normalized_crps"] > .95 * baseline
                    or output["coverage"] < .80
                    or any(output["by_horizon"].get(h, {}).get("n", 0) <= 0 for h in range(13, 25))):
                raise ValidationError("challenger não atende aos critérios de promoção")
            approval["approved_at"] = utc_now()
            repo._sql("INSERT INTO selection_approvals VALUES (?, ?)", review_id, pack(approval))
            self._update({**state, "champion_id": review["challenger_id"]})
            return approval

    def activate_hierarchy(self, workflow_id, hierarchy):
        """Explicitly issue a new forecast at the current cutoff for a new tree."""
        with self.repository.transaction():
            state = self._state(workflow_id)
            latest = self.get_latest_forecast(workflow_id)
            if any(self.engine.get_series(sid).revision != latest.input_revisions[name]
                   for name, sid in state["series"].items()):
                raise RepositoryConflictError("a série mudou fora do fechamento")
            new_id = self._store_tree(workflow_id, hierarchy)
            if new_id == state["hierarchy_id"]:
                return latest
            state = {**state, "hierarchy_id": new_id}
            cutoff = state["cutoff"]
            outputs = self._outputs(state, hierarchy, cutoff, *self._known_rows(state))
            run = self._refit(state, outputs, allow_new_tree=True)
            state["champion_id"] = run.composition_run_id
            forecast = self._emit(state, outputs, run, cutoff)
            self.repository._sql("DELETE FROM detector_checkpoints WHERE workflow_id=?", workflow_id)
            self._update({**state, "forecast_id": forecast.forecast_id})
            return forecast


def _identity(values):
    return values


def _validate_selection_config(config, policy):
    if config.horizon != 24 or policy.confidence != .95:
        raise ValidationError("a seleção mensal exige horizonte de 24 e cobertura nominal de 95%")


def _dated_values(series, zone, cutoff):
    values = {}
    for target, value in series.items():
        target, value = pd.Timestamp(target), float(value)
        if (not _is_month_end(target) or str(target.tz) != zone or target > cutoff
                or not np.isfinite(value) or target in values):
            raise ValidationError("histórico conhecido exige valores finitos, únicos e no calendário do workflow")
        values[target] = value
    return values


def _validate_vintages(vintages, cutoff):
    if any(str(v.target.tz) != str(cutoff.tz) for v in vintages):
        raise ValidationError("alvos dos vintages devem utilizar o fuso do workflow")
    if any(v.as_of > cutoff for v in vintages):
        raise ValidationError("vintage divulgado após o corte do fechamento")


def _group_vintages(vintages):
    grouped = {}
    for item in vintages:
        grouped.setdefault(item.input_name, {})[item.target, item.as_of] = item.value
    return grouped
