"""Versioned model specifications and validation against the current monthly snapshot."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from ._sqlite_codec import pack
from .common_factor import fit_common_factor, mark_factor_fit, validate_factor_specs
from .composition import CompositionRun, collect_leaves, compose_outputs, operational_policy
from .contracts import BacktestConfig, EmpiricalDistribution, IneligibleModelError, ValidationError, content_id, utc_now
from .operational import refit_dependency
from .publication import PublicationPolicy
from .selection_config import ConfiguredSpec


def store_version(repo, state, specs, *, action, analyst=None, rationale=None,
                  restored_from=None, input_name=None):
    previous = state.get("model_config_id")
    revision = {
        "workflow_id": state["workflow_id"], "parent_id": previous, "action": action,
        "analyst": analyst, "rationale": rationale, "restored_from": restored_from,
        "input_name": input_name, "specs": dict(specs), "cutoff": state["cutoff"],
        "hierarchy_id": state["hierarchy_id"],
    }
    if "factor_variant" in state:
        revision["factor_variant"] = state["factor_variant"]
    revision["version_id"] = content_id("model_config", revision)
    revision["created_at"] = utc_now()
    repo._sql("INSERT INTO model_config_versions (id,workflow_id,parent_id,payload) VALUES (?,?,?,?)",
              revision["version_id"], state["workflow_id"], previous, pack(revision))
    return revision


def effective_spec(state, name, spec, *, previous=None):
    """Apply the input contract, keeping preprocessing for a bare replacement model."""
    if name not in state["series"]:
        raise ValidationError(f"entrada prevista desconhecida: {name}")
    if not isinstance(getattr(spec, "family", None), str):
        raise ValidationError("forneça uma especificação de modelo do Lab")
    declaration = state.get("input_policies", {}).get(name)
    if declaration is None:
        return spec
    if isinstance(spec, ConfiguredSpec):
        if (spec.support, spec.scale) != (declaration.support, declaration.scale):
            raise ValidationError(f"especificação incompatível com escala ou suporte de {name}")
        return spec
    window = previous.window if isinstance(previous, ConfiguredSpec) else None
    return ConfiguredSpec(spec, window=window, outlier_mad=declaration.outlier_mad,
                          support=declaration.support, scale=declaration.scale)


def validate_snapshot(app, state, specs, *, version_id=None):
    """Fit exact specifications and simulate the full tree without persisting artifacts."""
    engine = app.engine
    wid = state["workflow_id"]
    previous = app.get_latest_forecast(wid)
    histories = app._current_histories(state, previous)
    tree = app.get_hierarchy(wid, state["hierarchy_id"])
    cutoff = state["cutoff"]
    outputs = app._outputs(state, tree, cutoff, *app._known_rows(state),
                           available_at=state.get("calendar_available_at", cutoff))
    if set(specs) != set(histories):
        raise ValidationError("a configuração é incompatível com as entradas vigentes")
    ids = {name: output.expression_id for name, output in outputs.items()}
    approved = app.repository.get_composition_run(state["champion_id"])
    if ids != dict(approved.expression_ids):
        raise ValidationError("as fórmulas carregadas diferem da seleção aprovada")
    composition = operational_policy(state)
    training, factor = histories, None
    if composition.common_factor is not None:
        validate_factor_specs(composition.common_factor, {name: (spec,) for name, spec in specs.items()})
        training, factor = fit_common_factor(histories, cutoff, composition.common_factor, engine=engine)
    fits = {}
    for name, series in training.items():
        try:
            fits[name] = mark_factor_fit(engine._make_run(series, specs[name]), series, factor or {}, name)
        except IneligibleModelError as error:
            raise IneligibleModelError(f"{name} ({specs[name].family}): {error}") from error
    models = {name: fit.model_run_id for name, fit in fits.items()}
    dependency = (approved.dependency if factor is not None else
                  refit_dependency(engine, collect_leaves(outputs), specs, BacktestConfig(**state["backtest"]),
                                   composition, {}))
    run = CompositionRun(content_id("model_config_run", (version_id, ids, models, dependency)),
                         ids, models, specs, {name: fit.series_revision for name, fit in fits.items()},
                         {}, (), dependency, True, common_factor=factor)
    policy = PublicationPolicy(**state["publication_policy"]) if state.get("publication_policy") else None
    means = {} if policy else None
    metadata = {
        "workflow_id": wid, "cutoff": cutoff.isoformat(), "hierarchy_id": state["hierarchy_id"],
        "model_config_id": version_id, "selection_run_id": run.composition_run_id,
        "effective_combination_id": content_id("combination", specs),
        "attribution_baseline": {name: float(series.values[-1]) for name, series in histories.items()}
        | {name: float(node.source.loc[cutoff]) for name, node in collect_leaves(outputs).items()
           if node.mode == "known"},
    }
    if policy:
        metadata["publication_policy"] = asdict(policy)
    forecast = compose_outputs(engine, outputs, model_ref=run, horizon=state.get("issue_horizon", 24), n_paths=state["n_paths"],
                               seed=state["seed"], scenario=None, metadata=metadata,
                               persist=False, balanced=bool(policy and policy.balanced), marginal_means=means,
                               fitted_runs=fits)
    violations = policy.check(forecast, means) if policy else ()
    token = content_id("preview", (state["model_config_id"], state["hierarchy_id"], cutoff,
                                    state["forecast_id"], run.input_revisions, specs,
                                    state.get("calendar_available_at"), state.get("data_revision"),
                                    state.get("publication_policy"), state["seed"], state["n_paths"],
                                    app._last_batch(wid)["batch_id"]))
    return run, fits, forecast, violations, token


def comparison_table(forecast, previous):
    frames = []
    for scope, distributions in (
        ("input", {name: EmpiricalDistribution(paths) for name, paths in forecast.input_paths.items()}),
        ("output", forecast.distributions),
    ):
        for name, distribution in distributions.items():
            lo, hi = distribution.quantile([.025, .975])
            comparison = None
            if previous is not None:
                if scope == "input" and name in previous.input_paths:
                    comparison = EmpiricalDistribution(previous.input_paths[name])
                elif scope == "output":
                    comparison = previous.distributions.get(name)
            old_lo, old_hi = comparison.quantile([.025, .975]) if comparison else (np.nan, np.nan)
            frames.append(pd.DataFrame({
                "scope": scope, "name": name, "target": forecast.targets, "horizon": np.arange(1, len(forecast.targets) + 1),
                "mean": distribution.mean, "lower_95": lo, "upper_95": hi, "width_95": hi - lo,
                "published_mean": comparison.mean if comparison else np.nan,
                "published_lower_95": old_lo, "published_upper_95": old_hi, "published_width_95": old_hi - old_lo,
            }))
    return pd.concat(frames, ignore_index=True)
