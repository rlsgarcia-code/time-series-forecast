"""Guided, self-contained report. All chart coordinates come from the archived sample."""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
from html import escape
from importlib.resources import files
from math import ceil, isfinite, log10
import re


_MONTHS = "jan fev mar abr mai jun jul ago set out nov dez".split()
_STATUS = {"published": "Publicada", "published_with_alternative": "Publicada com alternativa",
           "not_published": "Sem publicação"}
_FAMILY = {"empirical_level": "Nível empírico", "seasonal_ar1": "Sazonal com reversão",
           "median": "Mediana", "local_level": "Nível local", "constant": "Constante",
           "ar1": "AR(1)", "arima": "ARIMA", "local_linear_trend": "Tendência linear local",
           "damped_trend": "Tendência amortecida"}
_FAILURE = {"attempt_budget_exhausted": "Limite de tentativas atingido",
            "ineligible_factor": "Fator inelegível", "local_budget_exhausted": "Limite de trocas locais atingido",
            "no_qualified_alternative": "Nenhuma alternativa qualificada",
            "no_applicable_alternative": "Nenhuma alternativa aplicável"}


def _num(value, places=2):
    if value is None or not isfinite(value):
        return "—"
    if 0 < abs(value) < 10**-places:
        return f"{value:.3g}".replace(".", ",")
    return f"{value:,.{places}f}".translate(str.maketrans(".,", ",."))


def _pct(value):
    return "—" if value is None else _num(value * 100, 1) + "%"


def _month(iso):
    return f"{_MONTHS[int(iso[5:7])-1]}/{iso[:4]}"


def _model(spec):
    if not spec:
        return "Sem ajuste publicado"
    family = re.search("family='([^']+)'", spec)
    name = family.group(1) if family else spec
    return escape(_FAMILY.get(name, name))


def _range(row):
    return _num(row["lower"]) + " a " + _num(row["upper"])


def _band(rows, actual, *, compact=False, cutoff=None, anchor=None):
    """One x position per month. Never interpolate or impute missing outcomes."""
    width, height, left, right, top, bottom = 840, 220 if compact else 330, 108, 47, 16, 40
    values = [r[k] for r in rows for k in ("lower", "upper", "mean")]
    values.extend(r["actual"] for r in actual.values())
    if anchor is not None:
        values.append(anchor)
    low, high = min(values), max(values)
    pad = (high - low) * .08 or max(abs(low) * .02, 1.)
    low, high = low - pad, high + pad
    places = max(0, ceil(-log10((high-low) / 4)))
    def tick(v):
        label = _num(v, places)
        return label if len(label) <= 8 else f"{v:.2g}".replace(".", ",")
    n = len(rows)
    offset = int(cutoff is not None)
    dx = (width - left - right) / max(1, n-1 + offset)
    x = lambda i: left + dx * (i + offset)
    y = lambda v: top + (high-v) / (high-low) * (height-bottom-top)
    def points(key):
        return [f'{x(i):.2f},{y(r[key]):.2f}' for i, r in enumerate(rows)]
    graph = [f'<svg class="fan" role="img" aria-label="Média e faixas preditivas por mês" '
             f'viewBox="0 0 {width} {height}">']
    for i in range(5):
        v = low + (high-low) * i / 4
        graph.append(f'<path class="grid" d="M{left} {y(v)}H{width-right}"/>'
                     f'<text x="{left-12}" y="{y(v)+5}" text-anchor="end">{tick(v)}</text>')
    if low < 0 < high:
        graph.append(f'<path class="zero" d="M{left} {y(0)}H{width-right}"/>')
    if cutoff:
        graph.append(f'<path class="cutoff" d="M{left} {top}V{height-bottom}"/>'
                     f'<text class="cutoff-label" x="{left}" y="{height-9}">Corte · {_month(cutoff)}</text>')
    if anchor is not None:
        graph.append(f'<circle class="anchor" cx="{left}" cy="{y(anchor)}" r="5">'
                     f'<title>Último realizado no corte · {_num(anchor)}</title></circle>')
    for lower, upper, style in [("lower", "upper", "outer"), ("q25", "q75", "inner")]:
        if lower in rows[0]:
            polygon = " ".join(points(lower) + points(upper)[::-1])
            graph.append(f'<polygon class="{style}" points="{polygon}"/>')
    graph.append(f'<polyline class="mean" points="{" ".join(points("mean"))}"/>')
    labels = {round(j*(n-1)/5) for j in range(6)}
    if cutoff and n > 4:
        labels.discard(0)
    for label_index, i in enumerate(sorted(labels)):
        graph.append(f'<text class="date-tick tick-{label_index}" x="{x(i)}" y="{height-9}" '
                     f'text-anchor="middle">{_month(rows[i]["target"])}</text>')
    if not compact:
        graph.append(f'<g class="cursor" transform="translate({x(0)},0)">'
                     f'<path d="M0 {top}V{height-bottom}"/><circle cy="{y(rows[0]["mean"])}" r="5"/></g>')
    for i, r in enumerate(rows):
        obs = actual.get(r["horizon"])
        if obs:
            cls = "observed" if obs["covered"] else "outside"
            description = "Dentro da faixa" if obs["covered"] else "Fora da faixa"
            graph.append(f'<circle class="{cls}" cx="{x(i)}" cy="{y(obs["actual"])}" r="6">'
                         f'<title>{_month(r["target"])} · {_num(obs["actual"])} · {description}</title></circle>')
        if not compact:
            graph.append(f'<rect class="hit" x="{x(i)-dx/2}" width="{dx}" y="{top}" height="{height-top-bottom}" '
                         f'data-x="{x(i)}" data-y="{y(r["mean"])}" data-index="{i}"/>')
    return "".join(graph) + "</svg>"


def _reading(r, obs, metric, part, *, hidden):
    label = f'H{r["horizon"]} · {_month(r["target"])}'
    detail = f'<small>{label}</small><strong>{_num(r["mean"])}</strong> Média prevista'
    pairs = [("Faixa de 50%", _num(r["q25"]) + " a " + _num(r["q75"]))] if "q25" in r else []
    pairs += [("Faixa de 95%", _range(r)), ("Mediana", _num(r["median"]))]
    if obs:
        pairs += [("Realizado", _num(obs["actual"])), ("Erro", _num(obs["error"]))]
        note = ("Dentro" if obs["covered"] else "Fora") + " da faixa de 95%."
        if obs.get("z") is not None:
            note += f' Surpresa z = {_num(obs["z"])}.'
    else:
        note = "Sem realizado nesta consulta."
    if part:
        pairs += [("Último nível", _num(part["last"])), ("Efeito comum", _num(part["factor"], 3)),
                  ("Parte própria", _num(part["own"], 3))]
    if r["negative_probability"] > 0:
        note += f' {_pct(r["negative_probability"])} das simulações ficaram abaixo de zero.'
    if metric is not None:
        if metric.get("n"):
            sample = "1 par" if metric["n"] == 1 else f'{metric["n"]} pares'
            note += f' Backtest de H{r["horizon"]} com {sample} e cobertura de {_pct(metric["coverage"])}.'
        else:
            note += " Sem pares de backtest neste horizonte."
    detail += "<dl>" + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in pairs) + "</dl>"
    return f'<div class="reading"{" hidden" if hidden else ""}>{detail}<p>{note}</p></div>'


def _explorer(data):
    if not data.get("outputs"):
        return ""
    root = next(n["output"] for n in data["hierarchy"] if n["parent_id"] is None)
    groups, actuals, parts = defaultdict(list), defaultdict(dict), defaultdict(dict)
    for key in ("outputs", "inputs"):
        for r in data.get(key, []):
            groups[key, r["name"]].append(r)
    for key, name_field, group in (("realized", "output", "outputs"), ("input_realized", "input", "inputs")):
        for r in data.get(key, []):
            actuals[group, r[name_field]][r["horizon"]] = r
    cutoff = data["summary"][0]["cutoff"]
    anchors = {r["input"]: r["value"] for r in data.get("history", []) if r["date"] == cutoff}
    for r in data.get("decomposition", []):
        parts[r["input"]][r["target"]] = r
    metrics = {r["output"]: r["by_horizon"] for r in data.get("backtest_metrics", [])}
    choices, panels = [], []
    ordered = sorted(groups, key=lambda g: (g[0] == "inputs", g[1] != root))
    for index, (key, name) in enumerate(ordered):
        output = key == "outputs"
        rows = groups[key, name]
        actual = actuals[key, name]
        by_h = metrics.get(name, {}) if output else {}
        label = ("Saída" if output else "Entrada") + " · " + escape(name)
        choices.append(f'<option value="{index}">{label}</option>')
        readings = []
        for i, row in enumerate(rows):
            readings.append(_reading(row, actual.get(row["horizon"]), by_h.get(str(row["horizon"])),
                                     None if output else parts[name].get(row["target"]), hidden=i != 0))
        legend = '<span class="line">Média</span>'
        if "q25" in rows[0]:
            legend += '<span class="half">50% central</span>'
        legend += '<span class="wide">95% central</span>'
        if actual:
            legend += '<span class="dot">Realizado dentro</span><span class="dot-outside">Realizado fora</span>'
        note = f'A largura da faixa de 95% passa de <b>{_num(rows[0]["width"])}</b> em H1 para ' \
               f'<b>{_num(rows[-1]["width"])}</b> em H{len(rows)}.'
        if all(r["std"] == 0 for r in rows):
            note = "Todos os caminhos coincidem em cada mês. A previsão é determinística nesta emissão."
        coverage = ("Sem realizados disponíveis para este corte." if
                    ("realized" if output else "input_realized") in data else "Realizados não incluídos nesta exportação.")
        if actual:
            count = sum(o["covered"] for o in actual.values())
            coverage = f'<b>{count} de {len(actual)}</b> dentro da faixa de 95% · <b>{_pct(count / len(actual))}</b>'
            if len(actual) == 1:
                position = "dentro" if count else "fora"
                note += f" O único realizado disponível ficou <b>{position}</b> da faixa de 95%."
            else:
                note += f" Os realizados ficaram dentro da faixa de 95% em <b>{count} de {len(actual)}</b> meses."
        panels.append(f"""<div class="panel" {'' if not index else 'hidden'}>
<div class="plot"><p class="coverage-note"><small>Cobertura deste corte</small> {coverage}</p>
<div class="legend">{legend}</div>{_band(rows, actual, cutoff=cutoff, anchor=anchors.get(name) if not output else None)}
<p>{note}</p></div>
<aside aria-live="polite">{''.join(readings)}</aside></div>""")
    dates = "".join(f'<option value="{i}">H{i+1} · {_month(r["target"])}</option>'
                    for i, r in enumerate(groups[ordered[0]]))
    return f"""<section id="projecao"><div class="bar"><h2>Previsão mensal</h2>
<div class="controls"><label>Série<select id="series">{''.join(choices)}</select></label>
<label>Mês-alvo<select id="period">{dates}</select></label></div></div>{''.join(panels)}
<details class="help"><summary>Como interpretar as faixas e o erro?</summary>
<p>Selecione o mês no gráfico ou no menu. A faixa escura vai do percentil 25 ao 75 e delimita
a metade central dos valores simulados. A clara vai de 2,5 a 97,5. São intervalos preditivos separados por mês. A probabilidade de todos os
meses ficarem juntos dentro da faixa pode ser diferente de 95%.</p>
<p>O erro é o realizado menos a média. Um erro positivo indica subestimação.
O indicador z transforma a posição do realizado na distribuição em um escore normal.
Perto de zero, o realizado está próximo da mediana. Valores em torno de +2 ou −2 ficam nas caudas.
Um valor extremo pede investigação, mas sozinho não comprova uma mudança estrutural.</p></details></section>"""


def _attention(data):
    summary = data["summary"][0]
    warnings = data["warnings"]
    issues = []
    if summary["failure"]:
        code = summary["failure"]
        issues.append(("Emissão bloqueada", escape(_FAILURE.get(code, code)) +
                       ". Confira as tentativas antes de usar uma projeção anterior.", "attempts"))
    for row in data.get("attempts", []):
        violations = row.get("violations") or []
        if violations:
            v = violations[0]
            subject = escape(v.get("input") or v.get("output"))
            rule = {"mean_min": "mínimo", "mean_max": "máximo"}.get(v["rule"], "limite")
            requirement = "média finita" if v["rule"] == "finite" else f'{rule} de {_num(v["limit"])}'
            extra = f' Houve {len(violations)} violações nesta tentativa.' if len(violations) > 1 else ""
            issues.append((f'Tentativa {row["attempt"]} · {subject} em H{v["horizon"]}',
                           f'Média de {_num(v["mean"])} em {_month(v["target"])}. O contrato exige {requirement}.{extra}',
                           "attempts"))
    if summary["substitutions"]:
        changed = [escape(w["input"]) for w in warnings if w["kind"] == "substitution"]
        issues.append(("Substituição temporária", f'O motor alterou o modelo de {", ".join(changed)} nesta emissão. '
                       'Confira a especificação efetiva e a aprovada.', "models"))
    for w in warnings:
        if w["kind"] in ("dependency_fallback", "search_fallback", "temporal_fallback", "factor_fallback"):
            issues.append(("Ajuste alternativo", escape(str(w.get("input") or "")) + " " +
                           escape(str(w["reason"])), "warnings"))
        if w["kind"] == "review_recommended":
            issues.append(("Revisão recomendada pelo motor", "Confira a causa da lacuna ou a sequência de trocas.", "warnings"))
    checks = data.get("coherence", [])
    if any(not row["exact"] for row in checks):
        issues.append(("Diferença na soma da árvore", "Confira o erro máximo de cada agregado.", "coherence"))
    outcomes = data.get("realized", [])
    outside = [r for r in outcomes if not r["covered"]]
    if outside:
        worst = max(outside, key=lambda r: abs(r["error"]))
        issues.append(("Realizados fora da faixa de 95%", f'{len(outside)} de {len(outcomes)} pares de saída e mês. '
                       f'Exemplo em {escape(worst["output"])} · H{worst["horizon"]}, com erro de {_num(worst["error"])}.',
                       "realized"))
    signals = [r for r in outcomes if r.get("signals")]
    if signals:
        r = signals[0]
        issues.append(("Sinal de monitoramento", f'{escape(r["output"])} · H{r["horizon"]} · '
                       + escape(", ".join(r["signals"])), "realized"))
    if not issues:
        issues.append(("Publicação", "O recibo não indica bloqueio ou substituição nesta emissão.", "summary"))
    root = next(n["output"] for n in data["hierarchy"] if n["parent_id"] is None)
    root_rows = [r for r in outcomes if r["output"] == root]
    if data.get("outputs"):
        sample = "apenas um mês observado" if len(root_rows) == 1 else f"{len(root_rows)} meses observados"
        text = (f'Há {sample} para {escape(root)}. '
                "Para avaliar calibração, compare várias emissões no mesmo horizonte.") if root_rows else (
                    "Nenhum mês realizado para a raiz nesta consulta. Inclua os realizados disponíveis para avaliar o erro."
                    if "realized" in data else "Os realizados posteriores não foram incluídos nesta consulta.")
        issues.append(("Evidência após a emissão", text, "realized" if root_rows else "outputs"))
    metrics = next((r for r in data.get("backtest_metrics", []) if r["output"] == root), None)
    if metrics:
        missing = [h for h, m in metrics["by_horizon"].items() if not m["n"]]
        if missing:
            horizons = ", ".join("H"+h for h in missing)
            if len(missing) > 2 and int(missing[-1])-int(missing[0])+1 == len(missing):
                horizons = "H" + missing[0] + " a H" + missing[-1]
            issues.append(("Horizontes sem validação interna",
                           f'{escape(root)} · {horizons} sem pares observados. A faixa nesses meses depende da simulação.',
                           "backtest_metrics"))
    elif data.get("outputs"):
        issues.append(("Backtest", "Não há métricas internas da raiz nesta visualização. Confira o relatório completo.",
                       "backtest_source" if data.get("backtest_source") else "summary"))
    items = "".join(f'<li><b>{title}</b><span>{message}</span><a href="#{key}">Ver dados ↗</a></li>'
                    for title, message, key in issues)
    return f'<section id="atencao"><h2>Pontos de atenção</h2><ul>{items}</ul></section>'


def _validation(data):
    root = next(n["output"] for n in data["hierarchy"] if n["parent_id"] is None)
    stats = next((r for r in data.get("backtest_metrics", ()) if r["output"] == root), None)
    if not stats:
        return ""
    marks = []
    for h, m in sorted(stats["by_horizon"].items(), key=lambda item: int(item[0])):
        n = m["n"]
        value = _pct(m.get("coverage"))
        color = "sample" if n else "empty"
        marks.append(f'<div class="{color}"><b>H{h}</b><strong>{value}</strong><span>n={n}</span></div>')
    return f"""<section id="qualidade"><small>Backtest interno · {escape(root)}</small>
<h2>Quantos realizados ficaram dentro da faixa?</h2>
<p>Em cada data passada, o motor projetou os meses seguintes usando o histórico disponível no corte.
Cada célula mostra a cobertura da faixa de 95% em um horizonte e o número de pares avaliados.
Um traço com n=0 significa que ainda não há exemplo para avaliar aquele horizonte.</p>
<div class="coverage">{''.join(marks)}</div>
<p>Com poucos casos, uma única observação pode mudar bastante o percentual.
Compare a cobertura com a largura das faixas. Uma faixa muito ampla pode cobrir tudo e ainda ser pouco útil.</p>
<a href="#backtest_metrics">Consultar métricas por saída ↗</a></section>"""


def _search(data):
    opt = data.get("objective", [])
    if not opt:
        return ""
    joint = data["winner"][0].get("selected_id")
    chosen = next((r for r in opt if r["selected"]), None)
    eligible = sum(r["eligible"] for r in opt)
    explanation = ("O motor comparou combinações do fator e dos modelos locais pelo erro no próximo mês, "
                   "pelo erro acumulado e pelo CRPS, conforme os pesos configurados. O CRPS avalia a distribuição "
                   "inteira. A busca também penaliza ajustes de direção e sensibilidade." if joint else
                   "O piloto comparou direções do PCA e ajustes de sensibilidade pelo custo dos erros individuais "
                   "com penalização.")
    trials = data.get("iterations", [])
    base = next((r for r in trials if r.get("reference")), None)
    selected = next((r for r in trials if r.get("selected")), None)
    text = f'{eligible} de {len(opt)} propostas pontuadas foram elegíveis.'
    objective = data["winner"][0].get("objective")
    if objective:
        first, last = objective["cumulative_window"]
        text += (f' A saída avaliada foi <b>{escape(objective["output"])}</b>. '
                 f'O acumulado inclui os horizontes de H{first} a H{last}.')
    if chosen:
        text += f' A decisão reteve a proposta {chosen["iteration"]}.'
        if not chosen["eligible"]:
            text += " A referência ou a configuração vigente foi mantida por falta de alternativa qualificada."
    if data["winner"][0].get("stop") == "budget":
        text += " A busca atingiu o limite configurado de avaliações."
    comparison = ""
    if base and selected and base["pairs_id"] == selected["pairs_id"]:
        lines = []
        for name, key in [("MAE do próximo mês", "mae_h1"), ("MAE acumulado", "mae_cumulative"),
                          ("CRPS normalizado", "crps"), ("Custo final", "loss")]:
            lines.append(f'<tr><td>{name}</td><td>{_num(base[key], 3)}</td><td>{_num(selected[key], 3)}</td></tr>')
        comparison = f"""<div class="scroll"><table class="compact"><thead><tr><th>Mesmo conjunto de pares</th>
<th>Referência</th><th>Seleção</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>"""
    return f"""<h3>Como o motor escolheu a configuração?</h3><p>{explanation}</p>
<p>{text}</p>{comparison}<p>O MAE mede o tamanho médio do erro absoluto. Para o acumulado, os erros
mensais são somados antes do valor absoluto. Valores menores são preferíveis em pares comparáveis.
Esses resultados de seleção precisam ser confirmados em novos cortes.</p>
<a href="#objective">Ver o custo de cada proposta ↗</a>"""


def _method(data):
    factor = data.get("factor", [])
    names = {"pca": "PCA", "median": "mediana", "factor_analysis": "análise fatorial"}
    models = data["models"]
    forecasted = sum(m["mode"] == "forecast" for m in models)
    known = len(models) - forecasted
    explanation = "O motor prevê uma entrada." if forecasted == 1 else f"O motor prevê {forecasted} entradas."
    if known:
        explanation += " Uma entrada tem valores conhecidos." if known == 1 else f" Outras {known} entradas têm valores conhecidos."
    if factor and any(r.get("loading") is not None for r in data["loadings"]):
        f = factor[0]
        method = names.get(f["extractor"], escape(f["extractor"]))
        temporal = escape(_FAMILY.get(f["model"], f["model"] or "modelo não identificado"))
        explanation += (f' O motor extraiu o fator por {method} a partir das variações mensais e usou '
                        f'<b>{temporal}</b> para projetá-lo. Cada entrada participante recebe uma parcela '
                        'comum proporcional à sua sensibilidade e uma previsão da parte própria.')
        if f["explained_variance"] is not None:
            explanation += (f' O fator explica <b>{_pct(f["explained_variance"])}</b> da variância histórica '
                            'do painel padronizado. Essa fração mede movimento conjunto, não precisão futura.')
        if f["shared"]:
            explanation += " Em cada trajetória, as entradas participantes recebem o mesmo sorteio do fator."
        else:
            explanation += " Nesta configuração, o motor faz sorteios separados do fator por entrada."
    if data.get("outputs"):
        explanation += (" O motor aplica as fórmulas das folhas em cada caminho e soma os filhos para "
                        "obter os agregados. Só então calcula as faixas de cada saída.")
    else:
        explanation += " A seleção aprovada permanece disponível mesmo quando o corte fica sem emissão."
    checks = data.get("coherence", [])
    if checks and all(r["exact"] for r in checks):
        cells = sum(r["cells"] for r in checks)
        explanation += f' As <b>{_num(cells, 0)}</b> somas verificadas coincidiram exatamente com seus agregados.'
    loadings = {r["input"]: r for r in data["loadings"]}
    def line(m):
        component = {"level": "Nível", "own": "Parte própria"}.get(m["component"], "—")
        effective = "Curva conhecida" if m["mode"] == "known" else _model(m["effective"])
        loading = loadings.get(m["input"], {})
        scale = {"log": "Δ log", "identity": "Δ nível"}.get(loading.get("scale"), "—")
        return (f'<tr><td>{escape(m["input"])}</td><td>{effective}</td><td>{component}</td>'
                f'<td>{scale}</td><td>{_num(loading.get("loading"), 4)}</td></tr>')
    rows = "".join(line(m) for m in models)
    detail = ""
    if data.get("factor_forecast"):
        detail = f"""<details class="help"><summary>Ver a projeção do fator comum</summary>
<p>O eixo vertical usa a escala do fator padronizado. A linha representa a média e as áreas mostram
as faixas centrais de 50% e 95%. Cada sensibilidade traduz o movimento do fator para a escala da entrada.</p>
{_band(data["factor_forecast"], {}, compact=True)}</details>"""
    correlations = [r for r in data.get("correlations", ()) if r["difference"] is not None]
    if correlations:
        pair = max(correlations, key=lambda r: abs(r["difference"]))
        detail += f"""<h3>As variáveis continuam se movendo juntas?</h3>
<p>A maior diferença de correlação de Spearman em H{pair["horizon"]} ocorre entre
<b>{escape(pair["left"])} e {escape(pair["right"])}</b>. A correlação foi
<b>{_num(pair["historical"])}</b> em {pair["n_historical"]} variações históricas e
<b>{_num(pair["simulated"])}</b> em {pair["n_simulated"]} caminhos simulados. A primeira compara meses.
A segunda compara caminhos futuros no mesmo mês, já condicionados ao corte.
Investigue diferenças persistentes em vários horizontes antes de alterar o modelo.</p>
<a href="#correlations">Comparar todos os pares ↗</a>"""
    return f"""<section id="metodo"><small>Do histórico à simulação</small><h2>Como a previsão é construída?</h2>
<p>{explanation}</p><div class="scroll"><table class="compact"><thead><tr><th>Entrada</th>
<th>Modelo efetivo</th><th>Ajuste</th><th>Variação</th><th>Sensibilidade</th></tr></thead><tbody>{rows}</tbody></table></div>
{detail}{_search(data)}</section>"""


def render(data, tables, links):
    summary = data["summary"][0]
    title = escape(str(summary["workflow_id"]))
    status = _STATUS[summary["status"]]
    cutoff = summary["cutoff"][:10].split("-")
    label = "/".join(reversed(cutoff))
    validation = _validation(data)
    published = bool(data.get("outputs"))
    anchors = [('projecao', 'Previsão')] if published else []
    anchors += [('atencao', 'Atenção'), ('metodo', 'Método')]
    if validation:
        anchors.append(('qualidade', 'Validação'))
    anchors.append(('tabelas', 'Dados técnicos'))
    nav = "".join(f'<a href="#{key}">{v}</a>' for key, v in anchors)
    css = files(__package__).joinpath("execution_report.css").read_text(encoding="utf-8")
    js = files(__package__).joinpath("execution_report.js").read_text(encoding="utf-8")
    digest = b64encode(sha256(js.encode()).digest()).decode()
    subtitle = (f'{summary["horizon"]} meses · {_num(summary["n_paths"], 0)} trajetórias'
                if published else "Nenhuma nova previsão disponível para este corte")
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {label} | Time Series Lab</title><style>{css}</style></head>
<body id="top"><header><div class="shell"><a class="brand" href="#top">
<svg width="32" height="26" viewBox="0 0 32 26" aria-hidden="true">
<path d="M1 21L10 11L17 16L30 3M1 13L10 3L17 8L23 2" fill="none" stroke="currentColor" stroke-width="3"/></svg>
Time Series Lab</a><nav>{nav}</nav></div></header>
<main class="shell"><div class="intro"><div><small>Relatório de previsão · {title}</small>
<h1>Data-base de {label}</h1></div><div class="stamp"><b class="{summary["status"]}">{status}</b>
<span>{subtitle}</span></div></div>
<noscript>Ative JavaScript para trocar a série e o mês. A visão inicial e as tabelas continuam disponíveis.</noscript>
{_explorer(data)}{_attention(data)}{_method(data)}{validation}
<section id="tabelas"><small>Auditoria</small><h2>Dados técnicos</h2>
<p>As tabelas preservam os nomes da API. Um traço indica dado ausente. Abra uma seção para consultar os valores.</p>
<div class="index">{links}</div>{tables}</section>
<footer>Time Series Lab · {title} · {label}<a href="#top">Voltar ao início ↑</a></footer></main>
<script type="text/javascript">{js}</script></body></html>"""
