"""Export only the data necessary to inspect the formula graph at a replay cutoff."""

from statistics import NormalDist

import numpy as np
import pandas as pd

from .composition import collect_leaves, evaluate_outputs
from .contracts import TimeSeries, ValidationError
from .diagnostics import characterize_series, correlation_views


_OPERATORS = {"add": "+", "sub": "−", "mul": "×", "div": "÷", "neg": "−", "pow": "^"}


def graph_snapshot(tree, graph, realized):
    nodes, edges, expressions = {}, [], {}
    leaves = collect_leaves(graph)
    values = {
        node.expression_id: np.array([[node.source if node.mode == "constant" else realized[name]]], dtype=float)
        for name, node in leaves.items() if node.mode == "constant" or name in realized
    }

    def connection(target, expression):
        operation = _OPERATORS.get(expression.operator, "ƒ")
        for i, operand in enumerate(expression.operands, 1):
            label = f"{operation} · {i}" if expression.operator in {"sub", "div", "pow"} else operation
            edges.append({"source": visit(operand), "target": target, "label": label})

    def visit(expression):
        key = expression.expression_id
        if key not in nodes:
            mode = expression.mode
            direct = expression.kind == "leaf"
            name = (str(expression.source) if mode == "constant" else expression.name) if direct else (
                _OPERATORS.get(expression.operator, "Transformação")
            )
            nodes[key] = {"id": key, "name": name, "kind": mode if direct else "operation",
                          "series": expression.name if mode in ("forecast", "known") else None}
            expressions[key] = expression
            if not direct:
                connection(key, expression)
        return key

    by_id = {node.node_id: node for node in tree.nodes}
    for node in tree.nodes:
        key = "output:" + node.output_name
        expr = graph[node.output_name]
        depth, ancestor = 0, node
        while ancestor.parent_id is not None:
            depth += 1
            ancestor = by_id[ancestor.parent_id]
        nodes[key] = {"id": key, "name": node.output_name, "kind": node.kind,
                      "series": node.output_name, "depth": depth}
        expressions[key] = expr
        if node.kind == "leaf":
            body, = expr.operands  # The workflow wraps the private builder in an identity transform.
            if body.kind == "leaf":
                edges.append({"source": visit(body), "target": key, "label": "="})
            else:
                connection(key, body)
        if node.parent_id is not None:
            parent = by_id[node.parent_id]
            edges.append({"source": key, "target": "output:" + parent.output_name, "label": "+"})

    def evaluate(items):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return evaluate_outputs(items, values)

    try:
        evaluated = evaluate(expressions)
    except (ValidationError, KeyError, FloatingPointError):
        # An undefined formula at the cutoff must not erase available input values.
        evaluated = {}
        for key, expr in expressions.items():
            if any(leaf.expression_id not in values for leaf in collect_leaves({key: expr}).values()):
                continue
            try:
                evaluated.update(evaluate({key: expr}))
            except (ValidationError, FloatingPointError):
                continue
    return {"nodes": [{**node, "value": float(evaluated[key][0, 0]) if key in evaluated else None}
                      for key, node in nodes.items()], "edges": edges}


def missing_calendar(available, cutoff, horizon):
    """Only targets whose known value was unavailable at this origin."""
    targets = pd.date_range(cutoff + pd.offsets.MonthEnd(), periods=horizon, freq="ME")
    gaps = {}
    for name, dates in available.items():
        missing = [date for date in targets if date not in dates]
        if missing:
            gaps[name] = missing
    return gaps


def history_and_windows(expression, history, forecast, output):
    """Values available at the cutoff and quantiles of forecast sums for any window."""
    leaves = collect_leaves({output: expression})
    realized_names = [name for name, node in leaves.items() if node.mode != "constant"]
    dates = sorted(set.intersection(*(set(history[name]) for name in realized_names))) if realized_names else []
    observed = []
    if dates:
        values = {node.expression_id: np.array([[
            node.source if node.mode == "constant" else history[name][date] for date in dates
        ]], dtype=float) for name, node in leaves.items()}
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                totals = evaluate_outputs({output: expression}, values)[output][0]
        except (ValidationError, FloatingPointError):
            # A single undefined ratio must not erase the valid months of the same leaf.
            for i, date in enumerate(dates):
                try:
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        point = {key: data[:, i:i + 1] for key, data in values.items()}
                        totals = evaluate_outputs({output: expression}, point)
                except (ValidationError, FloatingPointError):
                    continue
                observed.append([date, float(totals[output][0, 0])])
        else:
            observed = [[date, float(total)] for date, total in zip(dates, totals, strict=True)]
    paths = forecast.paths.get(output) if forecast is not None else None
    return {"output": output, **_accumulation(observed, paths)}


def _accumulation(observed, paths):
    windows = []
    if paths is not None:
        prefix = np.pad(np.cumsum(paths, axis=1), ((0, 0), (1, 0)))
        for start in range(paths.shape[1]):
            sums = prefix[:, start + 1:] - prefix[:, [start]]
            lower, upper = np.quantile(sums, [.025, .975], axis=0)
            windows.append(np.column_stack([sums.mean(axis=0), lower, upper]).tolist())
    return {"observed": observed, "windows": windows}


def series_accumulations(graph, history, forecast, root):
    """Retain window summaries for the same named inputs and outputs as the replay."""
    inputs = {
        name: _accumulation(sorted(history[name].items()), forecast.input_paths.get(name) if forecast else None)
        for name, leaf in collect_leaves(graph).items()
        if leaf.mode in ("forecast", "known")
    }
    outputs = {
        name: history_and_windows(expression, history, forecast, name)
        for name, expression in graph.items() if name != root
    }
    return {"Entrada": inputs, "Saída": outputs}


def selection_metrics(run):
    """Retain comparable MAE rows. No formulas, paths, or model states."""
    candidates = run.search_diagnostics.get("marginal_candidates", {})
    rejected = {(row["input"], row["candidate_id"]): row["reason"]
                for row in run.rejections if "input" in row and "candidate_id" in row}
    marginal = [
        {**{key: row.get(key) for key in ("candidate_id", "family", "specification", "mae", "origins",
                                        "fallback_origins", "by_horizon", "screening_comparison",
                                        "preselected")},
         "reason": rejected.get((name, row["candidate_id"])) if not row.get("origins") else None,
         "input": name}
        for name, rows in candidates.items()
        for row in rows
    ]
    composed = [{
        "id": row["combination_id"],
        "models": row.get("specifications", {}),
        "outputs": {name: {"mae": metrics.get("mae"),
                          "n": sum(item["n"] for item in metrics.get("by_horizon", {}).values())}
                    for name, metrics in row.get("by_output", {}).items()},
    } for row in run.scores]
    return {"inputs": marginal, "combinations": composed,
            "decisions": run.search_diagnostics.get("candidate_decisions", {}),
            "screening": run.search_diagnostics.get("candidate_screening", {})}


def screening_snapshot(graph, history, cutoff, alpha):
    inputs = {}
    for name, leaf in collect_leaves(graph).items():
        if leaf.mode != "forecast":
            continue
        series = pd.Series(history[name], dtype=float).sort_index().loc[:cutoff]
        if series.empty:
            continue
        profile = characterize_series(TimeSeries.from_pandas(name, series, frequency="ME"))
        views = correlation_views(profile)
        for view in views.values():
            view["threshold"] = NormalDist().inv_cdf(1 - alpha / 2) / np.sqrt(view["n"]) if view["n"] else None
        inputs[name] = {"cutoff": cutoff, "views": views, "alpha": alpha,
                        "adf": profile.adf_pvalue, "kpss": profile.kpss_pvalue,
                        "ljung_box": profile.ljung_box_pvalue,
                        "evidence": [item.interpretation for item in profile.evidence]}
    return {
        "inputs": inputs,
        "outputs": {name: [key for key, leaf in collect_leaves({name: expr}).items() if leaf.mode == "forecast"]
                    for name, expr in graph.items()},
    }
