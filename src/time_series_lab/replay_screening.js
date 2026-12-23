function createScreeningPanel(selections) {
  const panel = document.getElementById('screening-window');
  if (!panel) return () => {};
  const button = document.getElementById('open-screening');
  const input = document.getElementById('screening-input');
  const source = document.getElementById('screening-source');
  const transform = document.getElementById('screening-view');
  const acf = document.getElementById('screening-acf');
  const pacf = document.getElementById('screening-pacf');
  const el = id => document.getElementById(id);
  const fmt = new Intl.NumberFormat('pt-BR', {maximumSignificantDigits: 3});
  const number = value => Number.isFinite(value) ? fmt.format(value) : '—';
  const date = stamp => stamp.slice(0, 10).split('-').reverse().join('/');
  const names = {level: 'Nível', difference: 'Primeira diferença', detrended: 'Sem tendência linear',
    residuals: 'Resíduos do modelo emitido'};
  let snapshot, scope = [], view;

  function options(select, choices) {
    const current = select.value;
    select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
    if (choices.some(([key]) => key === current)) select.value = current;
  }

  function tableRow(values) {
    const row = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }

  function drawChart(canvas, values, threshold, label) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const scale = devicePixelRatio * canvas.getBoundingClientRect().width / width;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    ctx.font = '11px system-ui';
    canvas.setAttribute('aria-label', label + ' por lag. Consulte Valores por lag para os números.');
    if (!values.slice(1).some(Number.isFinite)) {
      ctx.fillStyle = '#486368';
      ctx.fillText('Sem correlação estimável', 8, height / 2);
      return;
    }
    const left = 25, top = 8, bottom = height - 23;
    const extent = Math.max(.25, threshold || 0, ...values.slice(1).filter(Number.isFinite).map(Math.abs));
    const y = value => (top + bottom) / 2 - value / extent * (bottom - top) / 2;
    const slot = (width - left - 8) / (values.length - 1);
    const x = lag => left + (lag - .5) * slot;
    function horizontal(value, color) {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(width - 8, y(value));
      ctx.stroke();
    }
    horizontal(0, '#829895');
    if (Number.isFinite(threshold)) {
      ctx.setLineDash([4, 3]);
      horizontal(threshold, '#829895');
      horizontal(-threshold, '#829895');
      ctx.setLineDash([]);
    }
    ctx.fillStyle = '#486368';
    ctx.textAlign = 'left';
    ctx.fillText('0', 9, y(0) + 4);
    ctx.fillText('+', 9, top + 7);
    ctx.fillText('−', 9, bottom);
    ctx.textAlign = 'center';
    for (let lag = 1; lag < values.length; lag++) {
      const value = values[lag];
      const wide = Math.min(8, slot * .55);
      if (Number.isFinite(value)) {
        ctx.fillStyle = Math.abs(value) > threshold ? '#006b60' : '#72918d';
        ctx.fillRect(x(lag) - wide / 2, Math.min(y(value), y(0)), wide, Math.abs(y(value) - y(0)));
      }
      if (lag === 1 || lag % Math.max(1, Math.ceil(22 / slot)) === 0) {
        ctx.fillStyle = '#486368';
        ctx.fillText(lag, x(lag), height - 7);
      }
    }
  }

  function charts() {
    drawChart(acf, view?.acf || [], view?.threshold, 'ACF');
    drawChart(pacf, view?.pacf || [], view?.threshold, 'PACF');
  }

  function draw() {
    if (panel.hidden) return;
    options(input, scope.map(name => [name, name]));
    const name = input.value;
    const current = snapshot?.screening?.inputs?.[name];
    const selection = selections[snapshot?.selection_id];
    const archived = selection?.screening?.[name];
    const residuals = snapshot?.inspection?.Entrada?.[name]?.residuals;
    const decisions = selection?.decisions?.[name] || [];
    const candidates = selection?.inputs?.filter(row => row.input === name) || [];
    options(source, [
      ...(current ? [['current', 'Histórico no corte global']] : []),
      ...(archived ? [['archived', 'Amostra usada pelo screening']] : []),
    ]);
    const data = source.value === 'archived' ? archived : current;
    const views = {...data?.views};
    if (residuals && source.value === 'current') views.residuals = residuals;
    options(transform, Object.keys(views).map(key => [key, names[key]]));
    view = views[transform.value];
    const plannedThreshold = source.value === 'archived' && ['level', 'difference'].includes(transform.value)
      ? data.summary?.correlation_threshold : null;
    const planOrders = source.value === 'archived' ? data.summary : null;
    const orderLabel = planOrders?.stationarity_assessment ? 'ADF/KPSS · ' +
      ({stationary: 'compatível com estacionariedade', nonstationary: 'evidência de não estacionariedade',
        ambiguous: 'evidência inconclusiva'}[planOrders.stationarity_assessment]) : '';
    if (view) {
      const threshold = view.threshold ?? plannedThreshold ??
        (view.n && data.alpha === .05 ? 1.959963984540054 / Math.sqrt(view.n) : null);
      view = {...view, threshold};
    }
    el('screening-context').textContent = data ? [
      name, date(data.cutoff), view?.n + ' observações',
      data.component === 'own' ? 'Parte própria após retirar o fator comum' : null,
    ].filter(Boolean).join(' · ') : 'Selecione uma entrada prevista para examinar o screening.';
    const residualView = transform.value === 'residuals';
    el('screening-criteria').textContent = data ? [
      view?.threshold == null ? null : (plannedThreshold ? 'Limiar da política' : 'Faixa indicativa por lag') +
        ' ±' + number(view.threshold),
      residualView ? 'Resíduos ' + (residuals.standardized ? 'padronizados · ' : '· ') + residuals.model :
        'Valores-p no nível · ADF ' + number(data.adf) + ' · KPSS ' + number(data.kpss),
      residualView ? null : 'Ljung–Box sem tendência ' + number(data.ljung_box), orderLabel,
    ].filter(Boolean).join(' · ') : '';
    const signals = key => (view?.[key] || []).flatMap((value, lag) =>
      lag && Number.isFinite(value) && view.threshold != null && Math.abs(value) > view.threshold ? [lag] : []);
    const list = values => values.join(', ') || 'nenhum';
    const ar = signals('pacf'), ma = signals('acf');
    const periods = view && transform.value === 'detrended'
      ? ma.filter(lag => lag >= 2 && view.acf[lag] > 0 &&
          ma.includes(2 * lag) && view.acf[2 * lag] > 0)
      : [];
    el('screening-suggestion').textContent = view ? [
      'Lags em destaque · ACF ' + list(ma) + ' · PACF ' + list(ar) + '.',
      residualView ? 'Examine a memória que permaneceu no ajuste do modelo emitido.' :
        'Em uma série aproximadamente estacionária, ACF pode sugerir termos MA e PACF pode sugerir termos AR.',
      periods.length ? 'Hipótese de repetição no gráfico · períodos de ' + list(periods) +
        ' meses com picos positivos no período e no dobro.' : null,
      transform.value === 'detrended' && !periods.length ?
        'Sem par de picos positivos acima da faixa em um lag e no seu dobro.' : null,
      ...((!residualView && source.value === 'current') ? data.evidence || [] : []),
    ].filter(Boolean).join(' ') : '';
    el('screening-lags').replaceChildren(...Array.from({length: Math.max(view?.acf.length || 0, view?.pacf.length || 0)},
      (_, lag) => tableRow([lag, number(view.acf[lag]), number(view.pacf[lag])])).slice(1));
    const catalog = decisions.some(row => row.rule === 'full_catalog');
    el('screening-policy').textContent = !data ? '' : catalog
      ? (decisions.some(row => row.cutoff)
        ? 'Catálogo completo com adições do screening. A adição precisa baixar o CRPS do candidato fixo de referência em ao menos três origens comuns.'
        : 'Catálogo completo. Esta seleção não registrou adições pelo screening.')
      : archived
        ? 'Política guiada pelo perfil · amostra de ' + date(archived.cutoff) + (archived.summary?.candidate_budget
          ? ' · limite de ' + archived.summary.candidate_budget + ' candidatos' : '') + '.'
        : decisions.length ? 'Decisões arquivadas. A amostra exata da regra está indisponível.'
          : candidates.length ? 'Especificações declaradas ou fixadas para esta entrada.' : 'Sem decisões arquivadas.';
    const bySpec = new Map(candidates.map(candidate => [candidate.specification, candidate]));
    const decisionOrder = [...decisions].sort((a, b) => Number(Boolean(b.cutoff)) - Number(Boolean(a.cutoff)));
    const rows = decisionOrder.map(row => {
      const candidate = bySpec.get(row.specification);
      bySpec.delete(row.specification);
      const paired = candidate?.screening_comparison;
      const evidence = [row.cutoff ? 'Primeiro corte ' + date(row.cutoff) : null, row.evidence,
        candidate?.origins ? candidate.origins + ' origens pontuadas' : null,
        paired ? 'CRPS pareado · ' + number(paired.candidate_crps) + ' vs. ' +
          number(paired.reference_crps) + ' em ' + paired.paired_origins + ' origens · ' + paired.reference : null,
        paired && !paired.improves ? (paired.paired_origins < 3 ? 'Amostra pareada insuficiente' :
          'CRPS pareado igual ou maior que o de referência') : null]
        .filter(Boolean).join(' · ');
      return [row.specification === '—' ? row.family : row.specification,
        row.status === 'excluded' ? 'Excluído' : candidate?.preselected ? 'Pré-selecionado' : candidate?.origins ? 'Pontuado' :
          candidate?.reason ? 'Inelegível' : 'Proposto',
        [row.reason, candidate?.reason].filter(Boolean).join(' · '), evidence || '—'];
    });
    for (const candidate of bySpec.values()) {
      rows.push([candidate.specification, candidate.origins ? 'Pontuado' : 'Sem origens pontuadas',
        candidate.reason || 'Especificação avaliada na seleção', candidate.origins + ' origens']);
    }
    el('screening-decisions').replaceChildren(...rows.map(tableRow));
    charts();
  }

  replayWindow('screening-window', draw);
  [input, source, transform].forEach(select => select.addEventListener('change', draw));
  new ResizeObserver(charts).observe(acf);
  document.addEventListener('replay:zoom', charts);
  const update = (next, series) => {
    snapshot = next;
    const data = snapshot?.screening;
    scope = series?.label === 'Entrada' ? (data?.inputs?.[series.name] ? [series.name] : []) :
      series ? data?.outputs?.[series.name] || [] : [];
    button.hidden = !scope.length;
    draw();
  };
  update.setSelections = next => { selections = next; };
  return update;
}
