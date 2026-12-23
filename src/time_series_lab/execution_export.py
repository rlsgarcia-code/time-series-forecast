"""Portable, offline views. Never serialize formula builders, model states or raw paths."""
from dataclasses import asdict, is_dataclass
from datetime import datetime
from html import escape
import json
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import UnsupportedCapabilityError, ValidationError


def _collect(tables, key, frame, **tags):
    if not frame.empty:
        tables.setdefault(key, []).append(frame.assign(**tags))


def frames(report, detail, horizon):
    if detail not in ("summary", "full"):
        raise ValidationError("detail deve ser summary ou full")
    opt, factor = report.optimization(), report.factor()
    result = {
        "summary": pd.DataFrame([report.summary()]), "hierarchy": report.hierarchy(), "warnings": report.warnings(),
        "timeline": report.timeline(), "attempts": report.attempts(),
        "models": pd.DataFrame([report.variable(n).selection() for n in report.inputs]),
        "winner": pd.DataFrame([opt.winner()]), "objective": opt.objective_history(),
        "loadings": factor.loadings(), "selection_rejections": pd.DataFrame(report.selection.rejections),
    }
    if opt.joint:
        result["winner"]["objective"] = [opt.joint["policy"]["objective"]]
    if factor.state:
        result["factor"] = pd.DataFrame([dict(**factor.temporal(), explained_variance=factor.explained_variance())])
    if report.forecast:
        sim = report.simulation()
        dep = report.forecast.dependency
        result.update(outputs=sim.distributions(), inputs=sim.distributions(scope="input"),
                      coherence=sim.coherence_checks(),
                      dependency=pd.DataFrame([dict(paired_errors=dep.paired_errors, reason=dep.reason,
                                                    fallback=dep.fallback, shrinkage=dep.shrinkage)]),
                      factor_forecast=factor.forecast())
    if detail == "summary":
        return result
    result.update(combinations=report.combinations(), iterations=opt.iterations(),
                  optimization_rejections=opt.rejections(),
                  factor_history=factor.history().rename_axis("date").reset_index())
    own = factor.own_history()
    if not own.empty:
        result["own_history"] = pd.concat([
            pd.DataFrame(dict(date=own.index, input=name, own=own[name].to_numpy())) for name in own
        ], ignore_index=True)
        corr = own.corr(min_periods=3)
        result["residual_correlations"] = pd.DataFrame([
            dict(left=a, right=b, correlation=corr.loc[a, b])
            for i, a in enumerate(corr.columns) for b in corr.columns[i+1:]
        ])
    tables = {}
    for name in report.inputs:
        v = report.variable(name)
        _collect(tables, "candidates", v.candidates(), input=name)
        _collect(tables, "decisions", v.decisions(), input=name)
        _collect(tables, "history", v.history().rename("value").rename_axis("date").reset_index(), input=name)
        p = v.characterization()
        _collect(tables, "profiles", pd.DataFrame([{**p.summary, "n": p.nobs, "adf_pvalue": p.adf_pvalue,
                 "ljung_box_pvalue": p.ljung_box_pvalue, "acf": p.acf, "pacf": p.pacf}]), input=name)
        if report.forecast:
            _collect(tables, "decomposition", v.decomposition(), input=name)
            if name in report.forecast.selected_model_runs:
                try:
                    residuals = v.residuals()
                except (ValidationError, UnsupportedCapabilityError) as exc:
                    _collect(tables, "residual_tests", pd.DataFrame([dict(unavailable=str(exc))]), input=name)
                else:
                    _collect(tables, "residual_tests", pd.DataFrame([residuals.tests]), input=name)
                    _collect(tables, "residuals", pd.DataFrame(dict(date=residuals.timestamps,
                             observed=residuals.observed, fitted=residuals.fitted_values,
                             residual=residuals.residuals, standardized=residuals.standardized_residuals)), input=name)
    if report.forecast:
        result["correlations"] = sim.compare_correlations(horizon=horizon)
        root = report.tree.root.output_name
        metrics = report.metrics(root)
        run = report.workflow.engine.get_composition_run(metrics["metrics_run_id"])
        result["backtest_source"] = pd.DataFrame([{key: metrics[key] for key in
            ("selection_run_id", "metrics_run_id", "combination_id", "approved_combination_id", "reason")}])
        result["backtest"] = pd.DataFrame([row for row in run.backtest_rows
                                          if row["combination_id"] == metrics["combination_id"]])
        score = next((s for s in run.scores if s["combination_id"] == metrics["combination_id"]), None)
        if "factor_reference_id" in report.forecast.metadata:
            score = opt.joint["reference_score"]
        result["backtest_metrics"] = pd.DataFrame([
            dict(output=n, **m) for n, m in (score or {}).get("by_output", {}).items()
        ])
    return result | {key: pd.concat(parts, ignore_index=True) for key, parts in tables.items()}


def _clean(value):
    if isinstance(value, np.generic):
        return _clean(value.item())
    if (isinstance(value, float) and not isfinite(value)) or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return {"type": type(value).__name__, **_clean(asdict(value))}
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
        return [_clean(v) for v in value]
    return value


_TITLES = {
    "summary": "Identificação da execução", "hierarchy": "Árvore de saídas", "warnings": "Alertas",
    "timeline": "Etapas e duração", "attempts": "Tentativas de publicação", "models": "Modelos por entrada",
    "winner": "Decisão da busca", "objective": "Evolução do custo", "loadings": "Sensibilidades ao fator",
    "selection_rejections": "Rejeições da seleção", "factor": "Extração e dinâmica do fator",
    "outputs": "Previsões por saída", "coherence": "Coerência por trajetória", "dependency": "Dependência",
    "factor_forecast": "Previsão do fator", "combinations": "Combinações", "iterations": "Propostas avaliadas",
    "optimization_rejections": "Propostas rejeitadas", "factor_history": "Histórico do fator",
    "own_history": "Partes próprias", "residual_correlations": "Correlação entre partes próprias",
    "inputs": "Previsões por entrada", "correlations": "Variações históricas e simuladas",
    "backtest_source": "Origem das métricas", "backtest": "Backtest por origem e alvo",
    "backtest_metrics": "Métricas internas", "candidates": "Ranking marginal", "decisions": "Regras aplicadas",
    "history": "Dados no corte", "profiles": "Caracterização", "decomposition": "Decomposição em nível",
    "residual_tests": "Testes residuais", "residuals": "Resíduos", "realized": "Realizados posteriores",
    "input_realized": "Realizados posteriores por entrada",
}


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, (list, dict)):
        raw = json.dumps(value, indent=2, ensure_ascii=False)
        if len(raw) > 90:
            return f"<details><summary>Ver detalhes ({len(value)})</summary><pre>{escape(raw)}</pre></details>"
        return escape(json.dumps(value, ensure_ascii=False))
    if isinstance(value, float):
        return f'<span title="{value}">{value:.7g}</span>'
    return escape(str(value))


def _html(data):
    from .execution_html import render
    sections, links = [], []
    for key, rows in data.items():
        if not rows:
            continue
        if key in ("summary", "winner", "factor", "backtest_source"):
            rows = [dict(campo=k, valor=v) for k, v in rows[0].items()]
        if key == "timeline":
            primary = ("elapsed_ms", "event", "duration_ms", "at")
            skip = (*primary, "workflow_id", "operation", "execution_id", "cutoff")
            rows = [{**{k: r.get(k) for k in primary},
                     "contexto": {k: v for k, v in r.items() if k not in skip and v is not None}} for r in rows]
        label = _TITLES[key]
        links.append(f'<a href="#{key}">{label}</a>')
        headers = "".join(f"<th>{escape(str(k))}</th>" for k in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row.values()) + "</tr>"
                       for row in rows)
        table = f"<table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>"
        sections.append(f'<details class="raw" id="{key}"><summary>{label} · {len(rows)}</summary>'
                        f'<div class="scroll">{table}</div></details>')
    return render(data, "".join(sections), "".join(links))


def export(report, fmt, path, options):
    data = {k: _clean(frame.to_dict("records")) for k, frame in report.to_frames(**options).items()}
    result = json.dumps(data, ensure_ascii=False, allow_nan=False) if fmt == "json" else _html(data)
    if path is not None:
        Path(path).write_text(result, encoding="utf-8")
    return result
