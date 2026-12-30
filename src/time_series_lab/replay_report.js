(() => {
  const payload = JSON.parse(document.getElementById('replay-data').textContent);
  // The monthly analysis reselects independently at each origin. Keep archived issues available for audit.
  const initialView = payload.monthly_view || payload;
  let {series: groups, graphs, selections, reference_cutoff, historical_source, closing_cutoff,
    mode, history_mode, policy_updates} = initialView;
  const policy = document.getElementById('policy');
  const series = document.getElementById('replay-series');
  const cutoff = document.getElementById('replay-cutoff');
  const slider = document.getElementById('cutoff-slider');
  const cutoffDate = document.getElementById('cutoff-date');
  const canvas = document.getElementById('replay-chart');
  const inspector = document.getElementById('series-window');
  const expand = document.getElementById('replay-expand');
  const modelsButton = document.getElementById('replay-models');
  const modelsWindow = document.getElementById('models-window');
  const modelInput = document.getElementById('model-preview-input');
  const modelHorizon = document.getElementById('model-preview-horizon');
  const modelReset = document.getElementById('model-preview-reset');
  const previewNote = document.getElementById('replay-preview-note');
  const detailWindow = document.getElementById('model-detail-window');
  const adjustWindow = document.getElementById('model-adjust-window');
  const adjustButton = document.getElementById('model-adjust');
  const parameterChoice = document.getElementById('parameter-choice');
  const parameterSlider = document.getElementById('parameter-slider');
  const parameterValue = document.getElementById('parameter-value');
  const number = new Intl.NumberFormat('pt-BR', {maximumFractionDigits: 2});
  const percent = new Intl.NumberFormat('pt-BR', {style: 'percent', maximumFractionDigits: 1});
  const months = 'jan fev mar abr mai jun jul ago set out nov dez'.split(' ');
  const date = stamp => months[Number(stamp.slice(5, 7)) - 1] + '/' + stamp.slice(2, 4);
  const fmt = value => value === null ? '—' : number.format(value);
  let snapshotByCut, graphSeries;
  const nodeLabel = node => ['forecast', 'known'].includes(node.kind) ? 'Entrada' : 'Saída';
  function indexView() {
    snapshotByCut = new Map(graphs.map(graph => [JSON.stringify([graph.policy, graph.cutoff]), graph]));
    graphSeries = new Set(graphs.flatMap(graph => graph.nodes.filter(node => node.series !== null)
      .map(node => JSON.stringify([graph.policy, nodeLabel(node), node.series]))));
  }
  indexView();
  let inspectedOperation = null;
  let inspection, preview, previewModel, inspectionKey;
  const menu = document.getElementById('board-menu');
  const graphView = document.getElementById('graph-view');
  if (graphView) graphView.value = payload.monthly_view ? 'monthly' : 'primary';
  const openSeries = replayWindow('series-window', () => drawing(currentRows));
  replayWindow('models-window', drawModelPicker);
  const openModelDetail = replayWindow('model-detail-window', showModelDetail);
  replayWindow('model-adjust-window', loadParameterChoices);
  const showScreening = createScreeningPanel(selections);
  adjustWindow?.querySelector('[data-window-close]').addEventListener('click', () => drawing(currentRows));
  adjustWindow?.addEventListener('keydown', event => {
    if (event.key === 'Escape') drawing(currentRows);
  });
  const updateMetrics = createReplayMetrics(groups, selections, fmt, graphs, errors => graph?.setErrors(errors),
    {forecastOnly: initialView.forecast_only_window, calendarWindow: initialView.calendar_window,
     monthsAhead: initialView.horizon, monthly: initialView.mode === 'reselection',
     monthlyGraphs: payload.monthly_view?.graphs});
  const graph = createReplayGraph(node => {
    const index = groups.findIndex(item => item.policy === policy.value && item.name === node.series && item.label === nodeLabel(node));
    inspectedOperation = index < 0 ? node.id : null;
    if (index >= 0) series.value = index;
    loadCuts();
    openSeries();
  });

  function classify(rows, crps = []) {
    return rows.map(([cut, target, horizon, actual, mean, lower, upper], index) => ({
      cut, target, horizon, actual, mean, lower, upper, crps: crps[index] ?? null,
      covered: actual === null || mean === null ? null : lower <= actual && actual <= upper,
    }));
  }

  function count(rows) {
    return rows.reduce((result, row) => {
      if (row.covered !== null) result.n += 1;
      if (row.covered) result.inside += 1;
      return result;
    }, {n: 0, inside: 0});
  }

  function drawing(rows) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = (window.devicePixelRatio || 1) * canvas.getBoundingClientRect().width / width;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    const history = expand?.getAttribute('aria-pressed') === 'true' ? (preview || inspection)?.history || [] : [];
    const values = rows.flatMap(row => [row.lower, row.upper, row.actual])
      .concat(history.flatMap(row => row.slice(1))).filter(Number.isFinite);
    ctx.font = '12px system-ui, sans-serif';
    if (!values.length) {
      ctx.fillStyle = '#486368';
      ctx.fillText('Sem previsão ou realizado neste corte.', 16, height / 2);
      return;
    }
    let min = Math.min(...values), max = Math.max(...values);
    const pad = (max - min) * .09 || Math.max(Math.abs(max) * .02, 1);
    min -= pad;
    max += pad;
    const top = 16, bottom = height - 42;
    const ticks = Array.from({length: 5}, (_, i) => min + (max - min) * i / 4);
    const left = Math.min(width / 3, Math.max(...ticks.map(v => ctx.measureText(fmt(v)).width)) + 18);
    const plotWidth = width - left - 17;
    const temporal = stamp => Number(stamp.slice(0, 4)) * 12 + Number(stamp.slice(5, 7));
    const cutoffMonth = temporal(cutoff.value);
    const start = history.length ? Math.min(cutoffMonth, temporal(history[0][0])) : cutoffMonth;
    const end = rows.length ? temporal(rows.at(-1).target) : cutoffMonth + 1;
    const x = stamp => left + plotWidth * (temporal(stamp) - start) / Math.max(1, end - start);
    const y = value => bottom - (value - min) / (max - min) * (bottom - top);
    const path = (points, color, fill = false) => {
      if (points.length === 0) return;
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      points.slice(1).forEach(point => ctx.lineTo(...point));
      if (fill) {
        ctx.fillStyle = color;
        ctx.fill();
      } else {
        ctx.strokeStyle = color;
        ctx.stroke();
      }
    };
    ctx.textAlign = 'right';
    for (const value of ticks) {
      path([[left, y(value)], [width - 17, y(value)]], '#dce6e5');
      ctx.fillStyle = '#486368';
      ctx.fillText(fmt(value), left - 8, y(value) + 4);
    }
    ctx.setLineDash([3, 4]);
    const split = x(cutoff.value);
    path([[split, top], [split, bottom]], '#486368');
    ctx.setLineDash([]);
    const forecast = rows.filter(row => row.mean !== null);
    path([
      ...forecast.map(row => [x(row.target), y(row.lower)]),
      ...forecast.slice().reverse().map(row => [x(row.target), y(row.upper)]),
    ], '#d5efea', true);
    ctx.lineWidth = 2.5;
    path(forecast.map(row => [x(row.target), y(row.mean)]), '#006b60');
    function historicalLine(column, color) {
      let segment = [], previous = null;
      for (const row of history) {
        const month = temporal(row[0]);
        if (!Number.isFinite(row[column]) || (previous !== null && month !== previous + 1)) {
          path(segment, color);
          segment = [];
        }
        if (Number.isFinite(row[column])) segment.push([x(row[0]), y(row[column])]);
        previous = month;
      }
      if (segment.length === 1) {
        const [[left, top]] = segment;
        ctx.fillStyle = color;
        ctx.fillRect(left - 2, top - 2, 4, 4);
      }
      path(segment, color);
    }
    historicalLine(1, '#547185');
    ctx.setLineDash([5, 4]);
    historicalLine(2, '#86518c');
    ctx.setLineDash([]);
    ctx.lineWidth = 1.5;
    for (const row of rows) {
      if (row.actual === null) continue;
      const cx = x(row.target), cy = y(row.actual);
      ctx.beginPath();
      if (row.covered === null) {
        ctx.rect(cx - 3, cy - 3, 6, 6);
        ctx.fillStyle = '#486368';
        ctx.fill();
      } else {
        ctx.arc(cx, cy, 4.3, 0, 2 * Math.PI);
        ctx.fillStyle = row.covered ? '#ba5217' : '#fff';
        ctx.strokeStyle = row.covered ? '#fff' : '#7e1906';
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.fillStyle = '#486368';
    ctx.textAlign = 'left';
    ctx.fillText('Corte · ' + date(cutoff.value), Math.min(split, width - 98), bottom + 18);
    if (history.length && start < cutoffMonth) ctx.fillText(date(history[0][0]), left, bottom + 34);
    const stride = Math.max(1, Math.ceil(rows.length / (width < 520 ? 3 : 6)));
    ctx.textAlign = 'right';
    rows.forEach((row, index) => {
      if ((row.horizon % stride === 0 && row.horizon < rows.length - stride / 2)
          || index === rows.length - 1) {
        ctx.fillText(date(row.target), x(row.target), bottom + 34);
      }
    });
  }

  let currentRows = [];
  let selectionCutoff = null;
  const fullNumber = new Intl.NumberFormat('pt-BR', {maximumSignificantDigits: 7});
  const parameterFormat = value => typeof value === 'number' ? (
    value && Math.abs(value) < .0001 ? value.toExponential(4) : fullNumber.format(value)
  ) : Array.isArray(value) ? value.map(parameterFormat).join(' · ') : String(value);

  function showModelDetail() {
    if (!previewModel) return;
    const detail = previewModel.detail;
    document.getElementById('model-detail-title').textContent = detail.title;
    document.getElementById('model-detail-context').textContent =
      [previewModel.input, cutoffDate.textContent, detail.scale, detail.log ? 'escala log' : null].filter(Boolean).join(' · ');
    document.getElementById('model-detail-explanation').textContent = detail.explanation;
    const fitCriteria = document.getElementById('model-fit-criteria');
    const criteria = detail.fit_criteria || {};
    fitCriteria.hidden = criteria.aic == null && criteria.bic == null;
    fitCriteria.textContent = 'Ajuste no corte · AIC ' + fmt(criteria.aic ?? null) + ' · AICc ' +
      fmt(criteria.aicc ?? null) + ' · BIC ' +
      fmt(criteria.bic ?? null) + ' · n ' + (criteria.nobs ?? '—') +
      '. Compare ajustes na mesma amostra, escala e diferenciação.';
    const equations = document.getElementById('model-detail-equations');
    const codeLine = equation => {
      const code = document.createElement('code');
      code.textContent = equation;
      return code;
    };
    equations.replaceChildren(...detail.equations.map(codeLine));
    for (const component of detail.components || []) {
      const title = document.createElement('h3'), explanation = document.createElement('p');
      title.textContent = component.title;
      explanation.textContent = component.explanation;
      equations.append(title, explanation, ...component.equations.map(codeLine));
      const parameters = document.createElement('p');
      parameters.textContent = component.parameters.map(item => item.label + ' = ' + parameterFormat(item.value)).join(' · ');
      if (parameters.textContent) equations.append(parameters);
    }
    const values = document.getElementById('model-detail-values');
    values.replaceChildren();
    for (const [name, value] of [...detail.parameters.map(p => [p.label, p.value]), ...Object.entries(detail.states)]) {
      const label = document.createElement('dt'), result = document.createElement('dd');
      label.textContent = name;
      result.textContent = parameterFormat(value);
      values.append(label, result);
    }
    adjustButton.hidden = !Object.keys(previewModel.sliders || {}).length;
  }

  function loadParameterChoices() {
    const detail = previewModel?.detail;
    const cases = previewModel?.sliders;
    const parameters = detail?.parameters.filter(parameter => Object.hasOwn(cases || {}, parameter.key)) || [];
    parameterChoice.replaceChildren(...parameters.map(parameter => new Option(parameter.label, parameter.key)));
    document.getElementById('model-adjust-context').textContent =
      [detail?.title, previewModel?.input, cutoffDate.textContent].filter(Boolean).join(' · ');
    selectParameter();
  }

  function selectParameter() {
    const cases = previewModel?.sliders?.[parameterChoice.value] || [];
    parameterSlider.max = Math.max(0, cases.length - 1);
    parameterSlider.value = Math.max(0, cases.findIndex(item => item.reference));
    applyParameter();
  }

  function applyParameter() {
    const choice = previewModel?.sliders?.[parameterChoice.value]?.[Number(parameterSlider.value)];
    if (!choice) return;
    const name = parameterChoice.selectedOptions[0].textContent;
    parameterValue.textContent = parameterFormat(choice.value);
    parameterSlider.setAttribute('aria-valuetext', parameterValue.textContent);
    preview = choice.reference ? (previewModel.published ? null : previewModel) :
      {...previewModel, ...choice, adjustment: name + ' = ' + parameterValue.textContent};
    drawCutoff();
    const pairs = currentRows.filter(row => row.actual !== null && row.mean !== null);
    const scores = pairs.filter(row => Number.isFinite(row.crps));
    const average = (data, metric) => data.length ? data.reduce((sum, row) => sum + metric(row), 0) / data.length : null;
    const mae = average(pairs, row => Math.abs(row.actual - row.mean));
    const coverage = average(pairs, row => Number(row.covered));
    const crps = average(scores, row => row.crps);
    document.getElementById('parameter-metrics').textContent = pairs.length
      ? ['MAE ' + fmt(mae), 'CRPS ' + fmt(crps), 'Cobertura ' + percent.format(coverage),
        pairs.length + ' pares neste corte'].join(' · ')
      : 'Sem realizados comparáveis neste corte.';
    drawing(currentRows);
  }

  function resetInspectionWindows() {
    for (const windowElement of [detailWindow, adjustWindow]) {
      if (windowElement && !windowElement.hidden) windowElement.dispatchEvent(new Event('replay:close'));
    }
  }
  function setExpanded(value) {
    if (!expand) return;
    inspector.classList.toggle('expanded', value);
    expand.setAttribute('aria-pressed', String(value));
    const label = value ? 'Recolher gráfico e ocultar treino' : 'Ampliar gráfico e mostrar treino';
    expand.setAttribute('aria-label', label);
    expand.title = label;
    document.querySelectorAll('[data-training]').forEach(item => { item.hidden = !value; });
  }

  function modelHorizonScores(model) {
    const choice = modelHorizon.value;
    const horizons = model.by_horizon || [];
    const scores = (choice === 'all' ? horizons : choice === 'long' ? horizons.slice(12, 24)
      : horizons.slice(Number(choice) - 1, Number(choice))).filter(score => score.n);
    const n = replaySum(scores.map(score => score.n));
    const mean = key => n ? replaySum(scores.map(score => score.n * score[key])) / n : null;
    return {n, mae: mean('mae'), crps: mean('crps'), bias: mean('bias'), coverage: mean('coverage')};
  }

  function drawModelPicker() {
    if (!modelsWindow || modelsWindow.hidden) return;
    const models = inspection?.models || [];
    const names = [...new Set(models.map(model => model.input).filter(Boolean))];
    const old = modelInput.value;
    if (!names.includes(old) || modelInput.options.length !== names.length ||
        names.some((name, index) => modelInput.options[index].value !== name)) {
      modelInput.replaceChildren(...names.map(name => new Option(name, name)));
      if (names.includes(old)) modelInput.value = old;
    }
    document.getElementById('model-preview-input-label').hidden = names.length < 2;
    const context = document.getElementById('model-preview-context');
    context.textContent = document.getElementById('replay-title').textContent + ' · ' + cutoffDate.textContent;
    const status = document.getElementById('model-preview-status');
    status.textContent = models.length && !models.some(model => model.by_horizon)
      ? 'Seleção arquivada sem métricas por horizonte.'
      : models.length
      ? (selectionCutoff ? 'Seleção de ' + date(selectionCutoff) + '. ' :
        reference_cutoff && historical_source !== 'published' ? 'Seleção arquivada no corte de ' + date(reference_cutoff) + '. ' : '')
        + 'Backtest da entrada, em ordem de CRPS. Pares = previsões com realizado. Viés = realizado − previsão. Substituições ficam fora.'
      : 'Sem modelos disponíveis para esta série neste corte.';
    modelReset.disabled = !preview && !previewModel;
    const body = document.getElementById('model-preview-rows');
    body.replaceChildren();
    const candidates = models.filter(model => !names.length || model.input === modelInput.value)
      .map(model => ({model, score: modelHorizonScores(model)}))
      .sort((a, b) => (a.score.crps ?? Infinity) - (b.score.crps ?? Infinity));
    for (const {model, score} of candidates) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'window-icon';
      button.textContent = (model.detail?.title || model.family)
        + (model.published ? (reference_cutoff ? ' · Modelo fixo' : ' · Emitido') : '');
      button.title = model.specification;
      button.disabled = !model.future && !model.published;
      button.setAttribute('aria-pressed', String(previewModel === model || (!previewModel && model.published)));
      button.addEventListener('click', () => {
        previewModel = model;
        preview = model.published ? null : model;
        resetInspectionWindows();
        drawCutoff();
        if (inspector.hidden) openSeries();
        drawing(currentRows);
        [...body.querySelectorAll('button')].find(item => item.title === model.specification)?.focus({preventScroll: true});
        if (model.detail) openModelDetail();
      });
      td.append(button);
      const spec = document.createElement('span');
      spec.className = 'model-spec';
      spec.textContent = model.specification;
      td.append(spec);
      if (model.reason) {
        const reason = document.createElement('p');
        reason.textContent = model.reason;
        td.append(reason);
      }
      tr.append(td);
      for (const value of [fmt(score.mae), fmt(score.crps), fmt(score.bias),
        score.n ? percent.format(score.coverage) : '—', model.by_horizon ? score.n : '—']) {
        const cell = document.createElement('td');
        cell.textContent = value;
        tr.append(cell);
      }
      body.append(tr);
    }
  }

  function showNode(node) {
    currentRows = [];
    document.getElementById('replay-title').textContent = node.name;
    document.getElementById('replay-context').textContent = 'Valor no corte · ' + fmt(node.value);
    document.getElementById('replay-detail').hidden = true;
    document.getElementById('replay-coverage').replaceChildren();
  }

  function showViewNote(snapshot, selected) {
    const note = document.getElementById('graph-view-note');
    if (!note) return;
    const detail = document.getElementById('graph-update-detail');
    const modeNote = document.getElementById('graph-mode-note');
    const updates = policy_updates?.[policy.value];
    const refit = updates?.refit_policy;
    if (historical_source === 'published') {
      const data = snapshot?.update;
      const isBacktest = data?.kind === 'archived_backtest';
      const decision = selected.label === 'Entrada' ? data?.refit?.[selected.name] : null;
      const score = data?.monitoring?.find(row => row.output_name === selected.name && selected.label === 'Saída');
      const actions = decision ? [decision] : Object.values(data?.refit || {});
      const refitted = actions.some(item => item.action === 'reestimated');
      const fit = refitted ? 'parâmetros reestimados' :
        actions.some(item => item.action === 'state_updated') ? 'estado atualizado' : '';
      const gap = closing_cutoff && closing_cutoff !== reference_cutoff;
      note.textContent = [isBacktest ? 'Backtest arquivado' : 'Emissão de ' + date(snapshot?.cutoff || reference_cutoff),
        fit, score?.z != null ? 'z ' + fmt(score.z) : '', data?.review_recommended ? 'revisão sugerida' : '',
        gap ? 'sem emissão em ' + date(closing_cutoff) : ''].filter(Boolean).join(' · ');
      modeNote.textContent = 'O slider reúne as emissões salvas e o backtest disponível da seleção.';
      if (gap && payload.closing_failure) modeNote.textContent += ' Falha na publicação ' + payload.closing_failure + '.';
      if (!payload.monthly_view) modeNote.textContent += ' Seleção mês a mês ainda não salva neste workflow.';
      detail.textContent = [score?.innovation != null ? 'Realizado − previsão ' + fmt(score.innovation) : '',
        score?.signals?.length ? 'Sinais ' + score.signals.join(', ') : ''].filter(Boolean).join(' · ');
      return;
    }
    if (mode === 'fixed') {
      const source = historical_source === 'archived' ? 'backtest arquivado' :
        historical_source === 'refit' ? 'ajuste em cada corte' : 'emissão salva';
      note.textContent = 'Modelos de ' + date(reference_cutoff) + ' · ' + source;
      modeNote.textContent = historical_source === 'archived'
        ? 'As trajetórias e os realizados vêm da seleção arquivada. O slider navega pelos cortes avaliados.'
        : historical_source === 'refit' ? 'Os ajustes históricos usam o prefixo de cada corte.'
          : 'Apenas a previsão arquivada na data-base está aberta.';
      if (graphView && !payload.monthly_view) modeNote.textContent += ' Seleção mês a mês ainda não salva neste workflow.';
      detail.textContent = '';
      return;
    }
    if (mode === 'reselection') {
      const steps = snapshot?.aggregate.windows.length;
      note.textContent = history_mode === 'revised' ? 'Seleção mensal · base revisada' : 'Seleção mensal · dados até o corte';
      note.textContent += steps ? ' · ' + steps + ' meses' : ' · sem emissão';
      modeNote.textContent = history_mode === 'revised'
        ? 'Base revisada. O treino pode incluir correções divulgadas depois do corte.'
        : 'Cada corte usa o prefixo inicial e as atualizações disponíveis até aquele mês.';
      detail.textContent = snapshot?.failure || 'O modelo é escolhido novamente a cada corte.';
      return;
    }
    if (!refit) {
      note.textContent = 'Replay mensal';
      return;
    }
    const cadence = refit.every_months === 1 ? 'reestimação mensal' :
      refit.every_months === 3 ? 'reestimação trimestral' : 'reestimação a cada ' + refit.every_months + ' meses';
    const decisions = snapshot?.update?.refit || {};
    const decision = selected.label === 'Entrada' ? decisions[selected.name] : null;
    const reasons = {monthly: 'rotina mensal', scheduled: 'calendário', persistent_drift: 'desvio persistente',
      material_revision: 'revisão relevante dos dados', initial_selection: 'seleção inicial',
      no_compatible_fit: 'ajuste anterior incompatível', common_factor: 'fator comum',
      state_update_unavailable: 'atualização de estado indisponível',
      state_update_ineligible: 'estado incompatível com o realizado'};
    const updated = Object.values(decisions).filter(item => item.action === 'state_updated').length;
    const reestimated = Object.values(decisions).filter(item => item.action === 'reestimated').length;
    const outcome = decision
      ? decision.action === 'state_updated' ? 'estado atualizado' :
        decision.action === 'reestimated' ? reasons[decision.reason] || 'parâmetros reestimados' : 'ajuste reaproveitado'
      : [reestimated ? reestimated + (reestimated === 1 ? ' modelo reestimado' : ' modelos reestimados') : '',
        updated ? updated + (updated === 1 ? ' estado atualizado' : ' estados atualizados') : '']
        .filter(Boolean).join(' · ');
    note.textContent = ['Replay mensal', cadence, outcome].filter(Boolean).join(' · ');
    const signals = snapshot?.update?.signals || [];
    const sustained = signals.filter(item => item.persistent).length;
    const surprises = signals.filter(item => item.signals.includes('point_anomaly')).length;
    const triggers = [refit.on_persistent_drift ? 'desvio persistente no z' : '',
      refit.revision_relative_tolerance !== null ? 'revisão relevante' : ''].filter(Boolean);
    modeNote.textContent = (refit.every_months > 1 ? 'O estado é atualizado entre reestimações quando o modelo permite. ' : '') +
      (refit.every_months > 1 && triggers.length ? 'A reestimação pode ser antecipada por ' + triggers.join(' ou ') + '. ' : '') +
      'Uma surpresa isolada sinaliza investigação.';
    const review = [];
    if (updates.review_every) review.push('a cada ' + updates.review_every + ' fechamento(s)');
    if (updates.review_on_signal) review.push('quando há recomendação de revisão');
    detail.textContent = [
      sustained ? 'Desvio persistente em ' + sustained + ' saída(s).' : '',
      surprises ? 'Surpresa em ' + surprises + ' saída(s).' : '',
      review.length ? 'Revisão após a emissão ' + review.join(' ou ') +
        (updates.approve_if_qualified ? ', com aprovação simulada quando qualificada.' : ', em modo de avaliação.') : '',
    ].filter(Boolean).join(' ');
  }

  function drawCutoff({reveal = false} = {}) {
    const selected = groups[Number(series.value)];
    const snapshot = snapshotByCut.get(JSON.stringify([policy.value, cutoff.value]));
    const operation = snapshot?.nodes.find(node => node.id === inspectedOperation);
    const node = snapshot?.nodes.find(node => node.series === selected.name && nodeLabel(node) === selected.label);
    showScreening(snapshot, operation ? null : selected);
    slider.value = cutoff.selectedIndex;
    cutoffDate.textContent = date(cutoff.value) + (snapshot?.reference ? ' · emissão salva' : '');
    slider.setAttribute('aria-valuetext', cutoffDate.textContent);
    showViewNote(snapshot, selected);
    graph?.show(snapshot, node?.id, {reveal});
    updateMetrics(snapshot, policy.value, selected);
    const key = JSON.stringify([policy.value, cutoff.value, selected.label, selected.name, inspectedOperation]);
    if (key !== inspectionKey) {
      preview = previewModel = null;
      resetInspectionWindows();
      inspectionKey = key;
    }
    const scope = snapshot?.inspection?.[selected.label];
    inspection = !operation && scope && Object.hasOwn(scope, selected.name) ? scope[selected.name] : null;
    selectionCutoff = snapshot?.selection_cutoff;
    if (expand) {
      expand.hidden = !inspection?.history.length;
      modelsButton.hidden = !inspection?.models.length;
      if (expand.hidden) setExpanded(false);
    }
    previewNote.hidden = !preview;
    previewNote.textContent = preview
      ? 'Prévia temporária · ' + [preview.input, preview.specification, preview.adjustment].filter(Boolean).join(' · ') : '';
    if (operation) {
      showNode(operation);
      drawModelPicker();
      return;
    }
    const rows = classify(selected.rows, selected.crps);
    currentRows = rows.filter(row => row.cut === cutoff.value);
    document.getElementById('replay-title').textContent = selected.name;
    document.getElementById('replay-detail').hidden = !currentRows.length;
    document.getElementById('replay-context').textContent = node
      ? 'Valor no corte · ' + fmt(node.value) + ' · ' + selected.label
      : selected.label + ' · Corte ' + cutoffDate.textContent;
    if (!currentRows.length) {
      drawModelPicker();
      return;
    }
    if (preview) currentRows = currentRows.map(row => {
      const alternative = preview.future[row.horizon - 1];
      if (!alternative) return {...row, mean: null, lower: null, upper: null, crps: null, covered: null};
      const [mean, lower, upper, crps] = alternative;
      return {...row, mean, lower, upper, crps: crps ?? null,
        covered: row.actual === null ? null : lower <= row.actual && row.actual <= upper};
    });
    const {inside, n} = count(currentRows);
    const missing = currentRows.filter(row => row.actual === null).length;
    const unissued = currentRows.filter(row => row.actual !== null && row.mean === null).length;
    const rate = n ? inside + ' de ' + n + ' dentro da faixa · ' + percent.format(inside / n) : 'Sem pares avaliáveis';
    const coverage = document.getElementById('cutoff-coverage');
    coverage.replaceChildren();
    const label = document.createElement('small');
    label.textContent = preview ? 'Cobertura da prévia neste corte' : 'Cobertura deste corte';
    const headline = document.createElement('b');
    headline.textContent = rate;
    coverage.append(label, headline, ' · ' + missing + ' sem realizado');
    if (unissued) coverage.append(' · ' + unissued + ' realizados sem previsão');
    canvas.setAttribute('aria-label', selected.name + ', corte em ' + date(cutoff.value) + '. ' + rate);
    const note = document.getElementById('cutoff-note');
    note.textContent = snapshot?.failure || (historical_source === 'published'
      ? snapshot?.update?.kind === 'archived_backtest' ? 'Trajetórias do backtest arquivado.' :
        'Trajetórias da emissão salva para este corte.'
      : reference_cutoff && !snapshot?.reference
      ? (historical_source === 'archived' ? 'Trajetórias do backtest arquivado na seleção de ' :
        'Ajuste histórico com especificações da emissão de ') + date(reference_cutoff) + '.'
      : selected.mode === 'known'
      ? 'Entrada conhecida. A faixa pontual compara o valor planejado no corte com o realizado.'
      : 'Um ponto fora da faixa conta uma vez, qualquer que seja a distância ao limite.');
    if (snapshot?.violations?.length) {
      note.textContent += ' A reconstrução violou ' + snapshot.violations.length + ' regra(s) de publicação.';
    }

    document.getElementById('replay-values').replaceChildren(...currentRows.map(row => {
      const tr = document.createElement('tr');
      const status = row.covered === null ? '—' : (row.covered ? 'Dentro' : 'Fora');
      const cells = [date(row.target), 'H' + row.horizon, fmt(row.mean), fmt(row.lower),
                     fmt(row.upper), fmt(row.actual), status];
      for (const value of cells) {
        const td = document.createElement('td');
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }));
    const horizons = [...new Set(rows.map(row => row.horizon))].sort((a, b) => a - b);
    document.getElementById('replay-coverage').replaceChildren(...horizons.map(h => {
      const pairs = count(rows.filter(row => row.horizon === h));
      const cell = document.createElement('div');
      cell.className = pairs.n ? 'sample' : 'empty';
      const title = document.createElement('b');
      title.textContent = 'H' + h;
      const value = document.createElement('strong');
      value.textContent = pairs.n ? percent.format(pairs.inside / pairs.n) : '—';
      const sample = document.createElement('span');
      sample.textContent = pairs.inside + '/' + pairs.n;
      cell.append(title, value, sample);
      return cell;
    }));
    drawing(currentRows);
    drawModelPicker();
  }

  function loadCuts({reveal = false} = {}) {
    const options = classify(groups[Number(series.value)].rows);
    const cuts = [...new Set(options.map(row => row.cut).concat(
      graphs.filter(item => item.policy === policy.value).map(item => item.cutoff),
    ))].sort();
    const old = cutoff.value;
    const sizes = new Map();
    for (const row of options) {
      if (row.covered !== null) sizes.set(row.cut, (sizes.get(row.cut) || 0) + 1);
    }
    const mostScored = cuts.reduce((best, cut) => (sizes.get(cut) || 0) >= (sizes.get(best) || 0) ? cut : best);
    cutoff.replaceChildren(...cuts.map(value => new Option(date(value), value)));
    slider.max = Math.max(0, cuts.length - 1);
    const preferred = mode === 'reselection' ? cuts.at(-1) : reference_cutoff;
    cutoff.value = cuts.includes(old) ? old : cuts.includes(preferred) ? preferred : mostScored;
    drawCutoff({reveal});
  }

  function loadSeries(old = series.value === '' ? null : groups[Number(series.value)]) {
    const options = groups.map((group, index) => ({group, index})).filter(({group}) =>
      group.policy === policy.value && (!graph || graphSeries.has(JSON.stringify([group.policy, group.label, group.name]))));
    const root = graphs.find(graph => graph.policy === policy.value)?.aggregate.output;
    series.replaceChildren(...options.map(({group, index}) => new Option(
      group.label + ' · ' + group.name + (group.mode === 'known' ? ' (conhecida)' : ''), index,
    )));
    const same = old && options.find(({group}) => group.name === old.name && group.label === old.label);
    const rootOption = options.find(({group}) => group.name === root && group.label === 'Saída');
    if (same || rootOption) series.value = (same || rootOption).index;
    loadCuts({reveal: true});
  }

  if (!groups.length) {
    document.getElementById('cutoff-coverage').textContent = 'Sem séries no backtest.';
    return;
  }
  function loadPolicies() {
    policy.replaceChildren(...[...new Set(groups.map(group => group.policy))].map(name => new Option(name, name)));
  }
  loadPolicies();
  graphView?.addEventListener('change', event => {
    const view = event.target.value === 'monthly' ? payload.monthly_view : payload;
    if (!view) return;
    const former = groups[Number(series.value)];
    ({series: groups, graphs, selections, reference_cutoff, historical_source, closing_cutoff,
      mode, history_mode, policy_updates} = view);
    indexView();
    inspectedOperation = null;
    resetInspectionWindows();
    inspectionKey = null;
    loadPolicies();
    showScreening.setSelections(selections);
    updateMetrics.setView(groups, selections, graphs, view.forecast_only_window, view.calendar_window, view.horizon);
    loadSeries(former);
    if (menu) menu.open = false;
  });
  policy.addEventListener('change', () => { inspectedOperation = null; loadSeries(); });
  series.addEventListener('change', () => {
    inspectedOperation = null;
    loadCuts({reveal: true});
    openSeries();
    if (menu) menu.open = false;
  });
  if (menu) {
    document.addEventListener('pointerdown', event => {
      if (menu.open && !menu.contains(event.target)) menu.open = false;
    });
    menu.addEventListener('keydown', event => {
      if (event.key === 'Escape' && menu.open) {
        menu.open = false;
        menu.querySelector('summary').focus();
      }
    });
    document.getElementById('open-series').addEventListener('click', () => { menu.open = false; });
  }
  cutoff.addEventListener('change', drawCutoff);
  expand?.addEventListener('click', () => {
    setExpanded(expand.getAttribute('aria-pressed') !== 'true');
    replayWindows.fitContent(inspector);
    drawing(currentRows);
  });
  modelInput?.addEventListener('change', drawModelPicker);
  if (modelHorizon) {
    // Candidate scores come from the selection backtest, independently of the issue horizon.
    const selectionHorizon = Math.max(24, ...[payload, payload.monthly_view].flatMap(item =>
      Object.values(item?.selections || {}).flatMap(s => (s.inputs || []).map(c => c.by_horizon?.length || 0))));
    modelHorizon.append(...Array.from({length: selectionHorizon}, (_, i) => new Option('H' + (i + 1), i + 1)));
    modelHorizon.addEventListener('change', drawModelPicker);
  }
  modelReset?.addEventListener('click', () => { preview = previewModel = null; resetInspectionWindows(); drawCutoff(); });
  parameterChoice?.addEventListener('change', selectParameter);
  parameterSlider?.addEventListener('input', applyParameter);
  document.getElementById('parameter-reset')?.addEventListener('click', selectParameter);
  slider.addEventListener('input', () => {
    cutoff.selectedIndex = Number(slider.value);
    drawCutoff();
  });
  new ResizeObserver(() => drawing(currentRows)).observe(canvas);
  document.addEventListener('replay:zoom', () => drawing(currentRows));
  loadSeries();
  if (mode === 'reselection' && document.getElementById('open-aggregate') &&
      document.getElementById('aggregate-gaps').hidden) {
    document.getElementById('open-aggregate').click();
    slider.focus({preventScroll: true});
  }
})();
