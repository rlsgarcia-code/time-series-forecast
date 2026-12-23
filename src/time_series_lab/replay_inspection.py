"""Historical fits and read-only, single-input model previews for the replay HTML."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .adapters import adapter_for, balanced_sample
from .common_factor import factor_distribution, factor_paths, reconstruct_levels
from .composition import _origin_seed, _spec_id, collect_leaves, evaluate_outputs
from .configured_models import prepare_history
from .contracts import IneligibleModelError, ValidationError
from .diagnostics import _acf_tuple, _pacf_tuple, _residual_components, _safe_lag
from .replay_parameters import _format_state, _with_parameter
from .selection_config import ConfiguredSpec


def compact_inspection(scopes):
    """Round charts to ten significant digits and store month-resolution dates."""
    def trace(entry):
        for rows in (entry.get("future", ()), entry.get("history", ())):
            for row in rows:
                for i, value in enumerate(row):
                    if isinstance(value, pd.Timestamp):
                        row[i] = value.strftime("%Y-%m")
                    elif not isinstance(value, str) and np.isfinite(value):
                        row[i] = float(f"{value:.10g}")

    for scope in scopes.values():
        for item in scope.values():
            trace(item)
            for model in item["models"]:
                trace(model)
                for cases in model.get("sliders", {}).values():
                    for case in cases:
                        trace(case)
    return scopes


def _fit_curves(series, training, run, name, factor):
    try:
        dates, _, fitted, _, _ = _residual_components(training, run)
    except (ValidationError, np.linalg.LinAlgError):
        dates, fitted = [], []
    prepared = prepare_history(training, run.spec)[0] if isinstance(run.spec, ConfiguredSpec) else training
    spec = run.spec.model if isinstance(run.spec, ConfiguredSpec) else run.spec
    index = prepared.timestamps[-spec.lookback:] if spec.family == "median" else prepared.timestamps
    raw = pd.Series(series.values, index=series.timestamps)
    adjusted = np.asarray(fitted)
    log_scale = getattr(run.spec, "scale", "identity") == "log"
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if log_scale:
            adjusted = np.exp(adjusted)
        if name in factor.get("loadings", {}) and len(dates):
            common = pd.Series(factor["factor_values"], index=factor["factor_index"]).reindex(dates)
            change = adjusted + factor["loadings"][name] * common.to_numpy()
            previous = raw.shift().reindex(dates).to_numpy()
            adjusted = previous * np.exp(change) if name in factor["policy"].get("log_inputs", ()) else previous + change
    return raw.reindex(index), pd.Series(adjusted, index=dates, dtype=float)


def _columns(observed, fitted):
    return [[stamp, value, fit] for stamp, value, fit in
            zip(observed.index, observed, fitted.reindex(observed.index), strict=True)]


def _quantiles(paths, actual=None):
    ordered = np.sort(paths, axis=0)
    lower, upper = np.quantile(ordered, [.025, .975], axis=0)
    if actual is None:
        return np.column_stack([paths.mean(axis=0), lower, upper]).tolist()
    n = len(paths)
    correction = (2 * np.arange(n) + 1 - n) @ ordered / n**2
    crps = np.abs(paths - actual).mean(axis=0) - correction
    return np.column_stack([paths.mean(axis=0), lower, upper, np.maximum(crps, 0.)]).tolist()


def _preview_paths(engine, published, name, run, series, factor, *, seed, balanced):
    targets, base = published.targets, published.input_paths[name]
    horizon, count = len(targets), len(base)
    stream = _origin_seed(seed, run.cutoff, "publication", name)
    distribution = adapter_for(engine.models, run.spec).forecast(run, horizon, seed=stream)
    paths = (balanced_sample(distribution, count, stream + 1) if balanced
             else distribution.sample(count, seed=stream + 1))
    if name in factor.get("loadings", {}):
        shocks = published.metadata.get("factor_paths")
        if shocks is None:
            shocks = factor_paths(factor, targets, count, seed, name, balanced=balanced,
                                  distribution=factor_distribution(engine, factor, horizon))
        return reconstruct_levels(paths, shocks, factor["loadings"][name], series.values[-1],
                                  logarithmic=name in factor["policy"].get("log_inputs", ()))
    # Pair complete trajectories by severity with the archived input, keeping
    # every other input on its original joint path.
    def order(values):
        sigma = values.std(axis=0)
        z = (values - values.mean(axis=0)) / np.where(sigma > 1e-12, sigma, 1.)
        return np.argsort(z.mean(axis=1), kind="stable")

    aligned = np.empty_like(paths)
    aligned[order(base)] = paths[order(paths)]
    return aligned


def _evaluate_leaf(expression, inputs, fallback_shape):
    leaves = collect_leaves({"output": expression})
    paths = {leaf.expression_id: inputs[name] if leaf.mode != "constant"
             else np.full(fallback_shape, leaf.source) for name, leaf in leaves.items()}
    return evaluate_outputs({"output": expression}, paths)["output"]


def _output_curve(expression, curves, index_kind):
    required = [name for name, leaf in collect_leaves({"output": expression}).items() if leaf.mode != "constant"]
    index = None
    for name in required:
        dates = curves[name][index_kind].dropna().index
        index = dates if index is None else index.intersection(dates)
    if index is None or index.empty:
        return pd.Series(dtype=float)
    values = {name: curves[name][index_kind].loc[index].to_numpy()[None, :] for name in required}
    try:
        return pd.Series(_evaluate_leaf(expression, values, (1, len(index)))[0], index=index)
    except (ValidationError, FloatingPointError):
        return pd.Series(dtype=float)


def _model_cards(engine, run, series, training, name, factor, forecast, observations, event):
    detail, prepared, grids = _format_state(run, training, name in factor.get("loadings", {}))
    detail["fit_criteria"] = {key: run.diagnostics[key] for key in ("aic", "aicc", "bic", "nobs")
                              if key in run.diagnostics}
    sliders = {}
    balanced = bool((forecast.metadata.get("publication_policy") or {}).get("balanced"))
    actual = np.array([observations.get(t, (None, {}))[1].get(name, np.nan) for t in forecast.targets])
    for parameter in detail["parameters"]:
        key = parameter["key"]
        choices = []
        for value in grids[key]:
            if value == parameter["value"]:
                choices.append({"value": value, "reference": True})
                continue
            try:
                hypothetical = _with_parameter(run, prepared, key, value)
                paths = _preview_paths(engine, forecast, name, hypothetical, series, factor,
                                       seed=event["seed"], balanced=balanced)
                own = _fit_curves(series, training, hypothetical, name, factor)
                choices.append({"value": value, "future": _quantiles(paths, actual),
                                "history": _columns(*own), "_paths": paths, "_curves": own})
            except (ValidationError, np.linalg.LinAlgError, FloatingPointError):
                continue
        if len(choices) > 1:
            sliders[key] = choices
    return detail, sliders


def inspect_models(engine, tree, graph, history, forecast, selection, event, observations, actuals,
                   *, model_previews=True):
    if forecast is None:
        return {}
    factor = forecast.metadata.get("common_factor") or {}
    balanced = bool((forecast.metadata.get("publication_policy") or {}).get("balanced"))
    curves, inputs, alternatives, parameter_paths = {}, {}, {}, {}
    for name, leaf in collect_leaves(graph).items():
        if leaf.mode == "known":
            observed = pd.Series(history[name], dtype=float).sort_index()
            curves[name] = (observed, observed)
        if name not in forecast.selected_model_runs:
            continue
        run = engine.get_model_run(forecast.selected_model_runs[name])
        series = engine.repository.get_series_revision(run.series_id, run.series_revision)
        training = series
        if run.diagnostics.get("common_factor_residual"):
            training = replace(series, timestamps=run.diagnostics["training_index"],
                               values=run.diagnostics["training_values"])
        curves[name] = _fit_curves(series, training, run, name, factor)
        published_id = _spec_id(run.spec)
        ranking = selection.search_diagnostics.get("marginal_candidates", {}).get(name, ())
        specs = selection.search_diagnostics.get("marginal_candidate_specs", {}).get(name, {})
        models = [{**row, "published": row["candidate_id"] == published_id} for row in ranking]
        if not any(row["published"] for row in models):
            models.insert(0, {"candidate_id": published_id, "family": run.spec.family,
                              "specification": repr(run.spec), "published": True})
        inputs[name] = {"history": _columns(*curves[name]), "models": models}
        try:
            _, _, _, residuals, variance = _residual_components(training, run)
        except (ValidationError, np.linalg.LinAlgError, FloatingPointError):
            residuals, variance = np.array([]), None
        if variance is not None:
            valid = np.isfinite(variance) & (variance >= 0)
            residuals = residuals[valid] / np.maximum(np.sqrt(variance[valid]), 1e-12)
        residuals = residuals[np.isfinite(residuals)]
        if len(residuals) >= 12:
            lag = _safe_lag(len(residuals), 24)
            inputs[name]["residuals"] = {
                "n": len(residuals), "acf": _acf_tuple(residuals, lag), "pacf": _pacf_tuple(residuals, lag),
                "threshold": 1.959963984540054 / np.sqrt(len(residuals)),
                "standardized": variance is not None, "model": repr(run.spec),
            }
        for row in models:
            model_id = row["candidate_id"]
            if not model_previews:
                if row["published"]:
                    try:
                        detail, _, _ = _format_state(run, training, name in factor.get("loadings", {}))
                    except (ValidationError, np.linalg.LinAlgError, FloatingPointError):
                        continue
                    detail["fit_criteria"] = {key: run.diagnostics[key] for key in ("aic", "aicc", "bic", "nobs")
                                              if key in run.diagnostics}
                    row["detail"] = detail
                continue
            if row["published"]:
                fit = run
            elif model_id not in specs:
                row["reason"] = "Especificação indisponível na seleção arquivada."
                continue
            else:
                try:
                    fit = engine._make_run(training, specs[model_id])
                    paths = _preview_paths(engine, forecast, name, fit, series, factor,
                                           seed=event["seed"], balanced=balanced)
                    candidate_curves = _fit_curves(series, training, fit, name, factor)
                    actual = np.array([observations.get(t, (None, {}))[1].get(name, np.nan) for t in forecast.targets])
                    row.update(future=_quantiles(paths, actual), history=_columns(*candidate_curves))
                    alternatives.setdefault(name, []).append((row, paths, candidate_curves))
                except IneligibleModelError as error:
                    row["reason"] = str(error)
                    continue
            try:
                detail, sliders = _model_cards(engine, fit, series, training, name, factor, forecast, observations, event)
            except (ValidationError, np.linalg.LinAlgError, FloatingPointError):
                continue
            row["detail"] = detail
            if sliders:
                parameter_paths[(name, model_id)] = sliders
                row["sliders"] = {key: [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
                                  for key, items in sliders.items()}
    outputs = {}
    for node in tree.nodes:
        if node.kind != "leaf":
            continue
        expression = graph[node.output_name]
        actual = np.array([actuals.get(t, {}).get(node.output_name, np.nan) for t in forecast.targets])
        observed = _output_curve(expression, curves, 0)
        fitted = _output_curve(expression, curves, 1)
        result = outputs[node.output_name] = {"history": _columns(observed, fitted), "models": []}
        for name, leaf in collect_leaves({"output": expression}).items():
            if leaf.mode != "forecast":
                continue
            previews = {row["candidate_id"]: (paths, own) for row, paths, own in alternatives.get(name, ())}
            for row in inputs[name]["models"]:
                model = {key: value for key, value in row.items() if key not in ("future", "history", "sliders")}
                model["input"] = name
                result["models"].append(model)
                def compose(paths, own):
                    future = _quantiles(_evaluate_leaf(expression, forecast.input_paths | {name: paths}, paths.shape),
                                        actual)
                    changed = curves | {name: own}
                    return {"future": future, "history": _columns(_output_curve(expression, changed, 0),
                                                                  _output_curve(expression, changed, 1))}
                model_id = row["candidate_id"]
                if model_id in previews:
                    try:
                        model.update(compose(*previews[model_id]))
                    except (ValidationError, FloatingPointError) as error:
                        model["reason"] = str(error)
                variations = {}
                for key, cases in parameter_paths.get((name, model_id), {}).items():
                    selected = []
                    for case in cases:
                        if case.get("reference"):
                            selected.append(case)
                            continue
                        try:
                            selected.append({"value": case["value"], **compose(case["_paths"], case["_curves"])})
                        except (ValidationError, FloatingPointError):
                            continue
                    if len(selected) > 1:
                        variations[key] = selected
                if variations:
                    model["sliders"] = variations
    return compact_inspection({"Entrada": inputs, "Saída": outputs})
