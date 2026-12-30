"""Offline explorer for forecasts produced in the monthly backtest."""

from base64 import b64encode
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .execution_export import _clean


def _view(report):
    columns = ["cutoff", "target", "horizon", "actual", "mean", "lower", "upper"]
    inputs = report.input_levels
    outputs = report.graph_points if report.graph_points is not None else report.cells
    groups = []
    for frame, field, label in (
        (inputs, "input", "Entrada"),
        (outputs[outputs["kind"] == "point"], "output", "Saída"),
    ):
        if frame is None or frame.empty:
            continue
        for (policy, name), series in frame.groupby(["policy", field], sort=False):
            mode = series["mode"].iloc[0] if "mode" in series else None
            groups.append({
                "policy": policy, "name": name, "label": label, "mode": mode,
                "rows": _clean(series[columns + (["depth"] if "depth" in series else [])]
                               .sort_values(["cutoff", "horizon"]).to_numpy().tolist()),
                "crps": _clean(series.sort_values(["cutoff", "horizon"])["crps"].tolist()) if "crps" in series else [],
            })
    horizon = int(outputs["horizon"].max()) if not outputs.empty else 24
    return {"horizon": horizon, "series": groups, "graphs": _clean(report.graphs),
            "selections": _clean(report.graph_selections or {}),
            "reference_cutoff": _clean(report.reference_cutoff), "historical_source": report.historical_source,
            "closing_cutoff": _clean(report.closing_cutoff),
            "closing_failure": report.closing_failure,
            "calendar_window": report.calendar_window,
            "forecast_only_window": report.reference_cutoff is not None or report.analysis_id is not None,
            "mode": "fixed" if report.reference_cutoff is not None else
                    "reselection" if report.analysis_id is not None else "replay",
            "history_mode": report.history_mode, "policy_updates": _clean(report.policy_updates or {})}


def export_replay_html(report, path):
    # Prevent dataset strings from closing the inert JSON script element.
    payload = json.dumps(_view(report) | {
        "monthly_view": _view(report.monthly_view) if report.monthly_view is not None else None,
    },
                         ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    assets = files(__package__)
    css = assets.joinpath("execution_report.css").read_text(encoding="utf-8")
    js = "\n".join(assets.joinpath(name).read_text(encoding="utf-8") for name in (
        "replay_graph.js", "replay_windows.js", "replay_metrics.js", "replay_screening.js", "replay_report.js",
    ))
    digest = b64encode(sha256(js.encode()).digest()).decode()
    with_graph = bool(report.graphs)
    filters = """<label>Política<select id="policy"></select></label>
<label>Série<select id="replay-series"></select></label>
<label>Data de corte<select id="replay-cutoff"></select></label>"""
    timeline = """<div class="cutoff-control">
<label for="cutoff-slider">Corte</label>
<input id="cutoff-slider" type="range" min="0" max="0" step="1" value="0">
<output id="cutoff-date" for="cutoff-slider"></output>
<small id="graph-view-note" aria-live="polite"></small>
<div id="annual-plan" hidden>
<label for="aggregate-year">Acumulado de</label><select id="aggregate-year"></select>
<button type="button" id="compare-year" aria-controls="aggregate-chart-window">Comparar cortes</button></div></div>"""
    mode_note = ('<p>Retrospectiva do modelo atual. Cada ajuste usa o histórico até o corte. '
                 'A escolha das especificações usa a data de referência.</p>'
                 if report.reference_cutoff is not None else "")
    if report.historical_source == "archived":
        mode_note = ("<p>Os cortes históricos usam as trajetórias e os realizados da seleção arquivada. "
                     "Cada corte inclui os horizontes observados naquela seleção.</p>")
    if report.historical_source == "published":
        mode_note = ("<p>O slider reúne as emissões salvas e, quando compatíveis, os cortes do "
                     "backtest da seleção.</p>")
    if report.analysis_id is not None:
        history_note = ("Os ajustes usam a base revisada, inclusive correções divulgadas depois do corte."
                        if report.history_mode == "revised" else
                        "Os ajustes usam o prefixo inicial e as atualizações disponíveis até o corte.")
        mode_note = f"<p>Os modelos foram selecionados antes de cada emissão mensal simulada. {history_note}</p>"
    view_options = ""
    if report.reference_cutoff is not None:
        monthly = ("<option value='monthly'>Seleção mês a mês</option>" if report.monthly_view is not None
                   else "<option value='monthly' disabled>Seleção mês a mês indisponível</option>")
        primary = "Emissões e backtest" if report.historical_source == "published" else "Modelos da data-base"
        primary_option = f'<option value="primary">{primary}</option>'
        choices = monthly + primary_option if report.monthly_view is not None else primary_option + monthly
        view_options = f'<label>Visão<select id="graph-view">{choices}</select></label>'
    board = f"""<div id="graph-viewport" tabindex="0"
aria-label="Grafo de cálculo. Use as setas para navegar e mais ou menos para ajustar o zoom.">
<div id="graph-stage"><canvas id="graph-edges" aria-hidden="true"></canvas></div></div>
<div class="board-top">
<details id="board-menu" class="board-menu board-surface">
<summary title="Opções do backtest"><span class="menu-icon" aria-hidden="true"></span>Backtest</summary>
<div class="board-menu-content board-surface">
{view_options}
{filters}
<div class="board-menu-actions">
<button type="button" id="open-series" aria-controls="series-window" aria-expanded="false">Abrir projeção</button>
<button type="button" id="graph-collapse" aria-pressed="false">Recolher grupos</button></div>
<div class="graph-legend" aria-label="Tipos de nó">
<span class="graph-key forecast">Prevista</span><span class="graph-key known">Dada</span>
<span class="graph-key output">Resultado</span><span class="graph-key constant">Constante</span></div>
<p>Arraste o fundo para navegar. Arraste um nó para movê-lo ou clique para inspecionar.</p>
<p>Σ indica a projeção acumulada e R o realizado. Δ mostra o desvio completo e Δ* o dos meses já comparáveis.</p>
<div id="graph-mode-note">{mode_note}</div>
<p id="graph-update-detail"></p>
</div></details>
{timeline}
<div class="board-actions board-surface" role="group" aria-label="Indicadores">
<div class="board-totals">
<button type="button" id="open-aggregate" aria-controls="aggregate-window" aria-expanded="false">
<span id="aggregate-preview-label">Acumulado</span><span id="aggregate-preview-name"></span><strong id="aggregate-preview"></strong></button>
<button type="button" id="open-mae" aria-controls="mae-window" aria-expanded="false">MAE</button></div>
<div id="aggregate-gaps" hidden>
<strong id="aggregate-reason" role="status"></strong>
<div id="aggregate-missing" tabindex="0" aria-label="Séries e meses sem cobertura"></div>
<label id="aggregate-option" hidden><input type="checkbox" id="aggregate-exclude">
<span id="aggregate-option-label"></span></label>
<p id="aggregate-coverage"></p></div>
</div></div>
<div class="graph-tools board-surface" role="group" aria-label="Controles do grafo">
<button type="button" id="arrange-windows" aria-label="Organizar janelas" title="Organizar janelas" hidden>▦</button>
<button type="button" id="graph-minus" aria-label="Diminuir zoom" title="Diminuir zoom">−</button>
<button type="button" id="graph-plus" aria-label="Aumentar zoom" title="Aumentar zoom">+</button>
<button type="button" id="graph-fit" aria-label="Enquadrar grafo" title="Enquadrar grafo">⛶</button>
</div>
<nav id="window-switcher" class="board-surface" aria-label="Janelas abertas" hidden></nav>"""
    masthead = f"""<header><div class="shell"><b class="brand">Time Series Lab</b><nav>
<a href="#origem">Backtest mensal</a></nav></div></header>
<main class="shell"><section id="origem"><div class="bar"><h1>Backtest mensal</h1>
<div class="controls">{filters}</div></div>{timeline}"""
    workspace = f'<main id="origem" class="graph-workspace">{board}' if with_graph else masthead
    dashboard = """<section class="floating-window aggregate-window" id="aggregate-window"
aria-label="Acumulado no corte" hidden>
<div class="window-titlebar"><h2>Acumulado no corte</h2>
<div class="window-actions">
<button type="button" id="open-aggregate-chart" aria-controls="aggregate-chart-window" aria-expanded="false"
aria-label="Comparar acumulado por corte" title="Comparar acumulado por corte">
<span class="bars-icon" aria-hidden="true"><i></i><i></i><i></i></span></button>
<button type="button" data-window-close aria-label="Fechar acumulado">×</button></div>
</div>
<div class="window-content">
<p id="aggregate-target"></p>
<div class="aggregate-controls"><label for="aggregate-start">De<input type="month" id="aggregate-start"></label>
<label for="aggregate-end">Até<input type="month" id="aggregate-end"></label></div>
<strong id="aggregate-mean">—</strong>
<p id="aggregate-revision"></p><p id="aggregate-range"></p><p id="aggregate-split"></p><p id="aggregate-result" aria-live="polite"></p>
<button type="button" id="aggregate-monthly" hidden>Ver este corte na seleção mês a mês</button></div></section>
<section class="floating-window aggregate-chart-window" id="aggregate-chart-window"
aria-label="Acumulado por corte" hidden>
<div class="window-titlebar"><h2>Acumulado por corte</h2>
<button type="button" data-window-close aria-label="Fechar gráfico do acumulado">×</button></div>
<div class="window-content">
<p id="aggregate-chart-context"></p>
<div class="legend cumulative-legend">
<span class="cumulative-projection">Projeção acumulada</span><span class="cumulative-actual">Realizado</span>
<span class="cumulative-error">Erro · realizado − projeção</span></div>
<div id="aggregate-chart" class="cumulative-chart" role="group" aria-label="Escolher um corte"></div>
<p id="aggregate-chart-note" aria-live="polite"></p>
<details class="help"><summary>Valores por corte</summary><div class="scroll">
<table><thead><tr><th>Corte</th><th>Projeção</th><th>Variação mensal</th><th>Realizado</th><th>Erro</th><th>Erro absoluto %</th></tr></thead>
<tbody id="aggregate-chart-rows"></tbody></table></div></details>
</div></section>
<section class="floating-window mae-window" id="mae-window" aria-label="MAE do backtest" hidden>
<div class="window-titlebar"><h2>MAE do backtest</h2><button type="button" data-window-close aria-label="Fechar MAE">×</button></div>
<div class="window-content"><h3>Por nível · H1</h3><p id="mae-preview"></p>
<h3>Replay por nível e saída</h3>
<label for="mae-horizon">Horizonte<select id="mae-horizon"></select></label>
<p>Média dos erros absolutos nos pares com previsão e realizado. O nível 1 é a raiz.</p>
<div class="scroll"><table><thead><tr><th>Nível</th><th>Saída</th><th>MAE</th><th>Pares</th></tr></thead>
<tbody id="mae-replay"></tbody></table></div>
<h3>Modelos testados na seleção</h3>
<p id="model-basis"></p>
<label for="model-view">Ver<select id="model-view">
<option value="inputs">Modelos por entrada</option><option value="combinations">Combinações por nível</option>
</select></label>
<div class="scroll"><table><thead id="model-head"></thead><tbody id="model-rows"></tbody></table></div>
</div></section>""" if with_graph else ""
    inspector = """<section class="floating-window replay-inspector" id="series-window"
aria-label="Inspeção da série" hidden><div class="window-titlebar">
<h2 id="replay-title">Projeção e realizado</h2>
<div class="window-actions">
<button type="button" id="open-screening" class="window-icon" aria-controls="screening-window"
aria-label="Ver screening da série" aria-expanded="false" title="Ver screening da série" hidden>Screening</button>
<button type="button" id="replay-expand" class="window-icon" aria-label="Ampliar gráfico e mostrar treino"
title="Ampliar gráfico e mostrar treino" aria-pressed="false" hidden>⛶</button>
<button type="button" id="replay-models" class="window-icon" aria-label="Comparar modelos" title="Comparar modelos"
aria-controls="models-window" aria-expanded="false" hidden>≡</button>
<button type="button" data-window-close aria-label="Fechar projeção">×</button></div></div>
<div class="window-content">""" if with_graph else (
        '<div class="replay-inspector"><h2 id="replay-title">Projeção e realizado</h2>'
    )
    inspector_end = "</div></section>" if with_graph else "</div>"
    model_window = """<section class="floating-window screening-window" id="screening-window"
aria-label="Screening da série" hidden>
<div class="window-titlebar"><h2>Screening da série</h2>
<button type="button" data-window-close aria-label="Fechar screening">×</button></div>
<div class="window-content">
<div class="screening-controls">
<label>Entrada<select id="screening-input"></select></label>
<label>Amostra<select id="screening-source"></select></label>
<label>Transformação<select id="screening-view"></select></label>
</div>
<p id="screening-context"></p><p id="screening-criteria"></p>
<div class="screening-charts"><div><h3>ACF</h3><canvas id="screening-acf" role="img"></canvas></div>
<div><h3>PACF</h3><canvas id="screening-pacf" role="img"></canvas></div></div>
<p id="screening-suggestion"></p>
<details class="help"><summary>Valores por lag</summary><div class="scroll">
<table><thead><tr><th>Lag</th><th>ACF</th><th>PACF</th></tr></thead><tbody id="screening-lags"></tbody></table>
</div></details>
<h3>Decisões da seleção</h3><p id="screening-policy"></p>
<div class="scroll"><table><thead><tr><th>Modelo</th><th>Status</th><th>Motivo</th><th>Evidência</th>
</tr></thead><tbody id="screening-decisions"></tbody></table></div>
</div></section>
<section class="floating-window models-window" id="models-window"
aria-label="Seleção de modelo" hidden>
<div class="window-titlebar"><h2>Seleção de modelo</h2>
<button type="button" data-window-close aria-label="Fechar seleção de modelo">×</button></div>
<div class="window-content"><p id="model-preview-context"></p>
<label id="model-preview-input-label">Entrada<select id="model-preview-input"></select></label>
<label>Horizonte<select id="model-preview-horizon">
<option value="all">Todos os horizontes observados</option><option value="long">H13–H24</option>
</select></label>
<p id="model-preview-status" role="status"></p>
<div class="scroll"><table><thead><tr><th>Modelo</th><th>MAE</th><th>CRPS</th><th>Viés</th><th>Cobertura</th>
<th>Pares</th></tr></thead><tbody id="model-preview-rows"></tbody></table></div>
<button type="button" id="model-preview-reset" class="window-icon">Voltar à emissão</button>
</div></section>
<section class="floating-window model-detail-window" id="model-detail-window" aria-label="Ficha do modelo" hidden>
<div class="window-titlebar"><h2 id="model-detail-title">Ficha do modelo</h2>
<button type="button" data-window-close aria-label="Fechar ficha do modelo">×</button></div>
<div class="window-content">
<p id="model-detail-context"></p><p id="model-detail-explanation"></p>
<div id="model-detail-equations"></div>
<h3>Parâmetros e estado no corte</h3><dl id="model-detail-values"></dl>
<p id="model-fit-criteria" hidden></p>
<button type="button" id="model-adjust" class="window-icon" aria-controls="model-adjust-window" aria-expanded="false">
Ajustar parâmetros</button></div></section>
<section class="floating-window model-adjust-window" id="model-adjust-window" aria-label="Ajuste temporário de parâmetros" hidden>
<div class="window-titlebar"><h2>Ajuste temporário</h2>
<button type="button" data-window-close aria-label="Fechar ajuste de parâmetros">×</button></div>
<div class="window-content">
<p id="model-adjust-context"></p>
<p>Selecione um parâmetro por vez. As posições do slider correspondem a previsões calculadas pelo motor.</p>
<label>Parâmetro<select id="parameter-choice"></select></label>
<label>Valor <input type="range" id="parameter-slider" min="0" max="0" step="1"><output id="parameter-value"></output></label>
<p id="parameter-metrics" role="status"></p>
<button type="button" id="parameter-reset" class="window-icon">Restaurar valor do corte</button>
</div></section>""" if with_graph else ""
    result = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Backtest mensal | Time Series Lab</title><style>{css}</style></head>
<body{' class="graph-page"' if with_graph else ''}>{workspace}
<noscript>Ative JavaScript para selecionar a série e o corte.</noscript>
{dashboard}
{inspector}
<p id="replay-context">Os pontos mostram os primeiros realizados registrados depois do corte.</p>
<p id="replay-preview-note" hidden role="status"></p>
<div id="replay-detail">
<p class="coverage-note" id="cutoff-coverage" aria-live="polite"></p>
<div class="legend"><span class="line">Média prevista</span><span class="wide">Faixa de 95%</span>
<span class="training-key" data-training hidden>Realizado no treino</span><span class="fit-key" data-training hidden>Ajuste no treino</span>
<span class="dot">Realizado dentro</span><span class="dot-outside">Realizado fora</span>
<span class="only-actual">Realizado sem previsão</span></div>
<canvas id="replay-chart" role="img" aria-label="Projeção e realizado por mês"></canvas>
<p id="cutoff-note"></p>
<details class="help"><summary>Valores de cada mês</summary><div class="scroll">
<table><thead><tr><th>Mês</th><th>Horizonte</th><th>Média</th><th>Limite inferior</th>
<th>Limite superior</th><th>Realizado</th><th>Faixa</th></tr></thead><tbody id="replay-values"></tbody></table>
</div></details>
<div id="horizontes"><h3>Cobertura por horizonte</h3>
<p>Para H1, o cálculo usa as previsões de um mês à frente de todos os cortes desta
política. H2 usa as de dois meses à frente. Cada célula conta apenas os pares com
previsão e realizado. Veja o número de pares antes de comparar percentuais.</p>
<div class="coverage" id="replay-coverage" aria-live="polite"></div></div>
</div>{inspector_end}{model_window}{'' if with_graph else '</section>'}
</main><script type="application/json" id="replay-data">{payload}</script>
<script type="text/javascript">{js}</script></body></html>"""
    if path is not None:
        Path(path).write_text(result, encoding="utf-8")
    return result
