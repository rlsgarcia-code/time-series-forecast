const replayPeriod = stamp => Number(stamp.slice(0, 4)) * 12 + Number(stamp.slice(5, 7)) - 1;
const replayMonth = value => Math.floor(value / 12) + '-' + String(value % 12 + 1).padStart(2, '0');
const replaySum = values => values.reduce((sum, value) => sum + value, 0);

function seriesAccumulation(snapshot, {label, name}) {
  if (label === 'Saída' && name === snapshot.aggregate.output) return snapshot.aggregate;
  const lookup = snapshot.accumulations?.[label];
  return lookup && Object.hasOwn(lookup, name) ? lookup[name] : null;
}

function accumulateWindow({observed, windows}, cutoff, start, end) {
  const cut = replayPeriod(cutoff);
  const historicalEnd = Math.min(end, cut);
  const past = observed.filter(([stamp, value]) => {
    const month = replayPeriod(stamp);
    return month >= start && month <= historicalEnd && Number.isFinite(value);
  });
  const expected = Math.max(0, historicalEnd - start + 1);
  const futureStart = Math.max(0, start - cut - 1), futureEnd = end - cut - 1;
  return {
    past: past.length === expected ? replaySum(past.map(([, value]) => value)) : null,
    observed: past.length, expected,
    window: windows[futureStart]?.[futureEnd - futureStart],
    futureMonths: Math.max(0, end - Math.max(cut, start - 1)),
  };
}

function replayMonthRanges(months) {
  const list = [...new Set(months)].sort((a, b) => a - b);
  const format = n => replayMonth(n).split('-').reverse().join('/');
  const spans = [];
  for (let i = 0; i < list.length; i++) {
    const first = list[i];
    while (list[i + 1] === list[i] + 1) i++;
    spans.push(first === list[i] ? format(first) : format(first) + ' a ' + format(list[i]));
  }
  return spans.join(', ');
}

// Traverse the published hierarchy only. Each terminal output already includes its private formula.
function replayCoverage(snapshot, target, start, end) {
  const cut = replayPeriod(snapshot.cutoff);
  const nodes = new Map(snapshot.nodes.map(node => [node.id, node]));
  const sources = new Map();
  for (const {source, target} of snapshot.edges) {
    if (!sources.has(target)) sources.set(target, []);
    sources.get(target).push(source);
  }
  const leaves = [], inputs = new Set(), seen = new Set();
  function visit(id) {
    if (seen.has(id)) return;
    seen.add(id);
    const node = nodes.get(id);
    if (node.kind === 'leaf') leaves.push(node.series);
    if (node.kind === 'forecast' || node.kind === 'known') inputs.add(node.series);
    for (const child of sources.get(id) || []) visit(child);
  }
  const selected = snapshot.nodes.find(node => node.series === target.name &&
    (target.label === 'Saída' ? node.depth !== undefined : ['forecast', 'known'].includes(node.kind)));
  if (selected) visit(selected.id);
  const months = Array.from({length: end - start + 1}, (_, i) => start + i);
  function coverage(series) {
    const data = seriesAccumulation(snapshot, series);
    const values = new Map();
    for (const [stamp, value] of data?.observed || []) {
      const t = replayPeriod(stamp);
      if (t <= cut && Number.isFinite(value)) values.set(t, value);
    }
    for (const [i, path] of (data?.windows || []).entries()) {
      if (Number.isFinite(path?.[0]?.[0])) values.set(cut + i + 1, path[0][0]);
    }
    const missing = months.filter(t => !values.has(t));
    return {name: series.name, values, missing};
  }
  const gaps = [];
  const add = (reason, name, dates) => {
    if (dates.length) gaps.push({reason, name, dates});
  };
  if (!selected || !seriesAccumulation(snapshot, target)) {
    return {reason: 'Série indisponível neste corte.', gaps};
  }
  const data = coverage(target);
  const parts = leaves.map(name => coverage({label: 'Saída', name}));
  const excluded = parts.filter(part => part.missing.length);
  const kept = parts.filter(part => !part.missing.length);
  const historyGaps = new Map();
  const reason = [];
  const horizon = snapshot.aggregate.windows.length;
  for (const name of inputs) {
    const {values, missing} = coverage({label: 'Entrada', name});
    const past = missing.filter(t => t <= cut);
    historyGaps.set(name, new Set(past));
    add('Sem realizado', name, past);
    if (!horizon && end > cut && !past.includes(cut) && !values.has(cut)) {
      add('Sem realizado no corte', name, [cut]);
    }
    if (horizon) add('Sem previsão', name, missing.filter(t => t > cut));
  }
  function missingInput(id, t) {
    const node = nodes.get(id);
    if (node.kind === 'forecast' || node.kind === 'known') return historyGaps.get(node.series)?.has(t);
    return (sources.get(id) || []).some(child => missingInput(child, t));
  }
  for (const part of excluded) {
    add('Fórmula sem resultado', part.name, part.missing.filter(t =>
      t <= cut && !missingInput('output:' + part.name, t)));
  }
  const history = data.missing.filter(t => t <= cut);
  if (history.length) {
    reason.push('Histórico incompleto.');
    if (!gaps.length) add('Sem realizado', target.name, history);
  }
  const future = data.missing.filter(t => t > cut);
  if (future.length) {
    if (!horizon) {
      reason.push('Sem emissão para ' + replayMonthRanges(future) + '.');
      if (snapshot.failure && !Object.keys(snapshot.calendar_gaps || {}).length) reason.push(snapshot.failure);
      else if (snapshot.violations?.length) reason.push('Emissão bloqueada pelas regras de publicação.');
    } else {
      reason.push(future.some(t => t > cut + horizon)
        ? 'Previsão até ' + replayMonthRanges([cut + horizon]) + '.' : 'Projeção incompleta.');
      if (!gaps.some(gap => gap.reason === 'Sem previsão')) add('Sem previsão', target.name, future);
    }
    for (const [name, dates] of Object.entries(snapshot.calendar_gaps || {})) {
      add('Calendário indisponível no corte', name, dates.map(replayPeriod));
    }
    if (!horizon && !Object.keys(snapshot.calendar_gaps || {}).length) {
      for (const name of inputs.size ? inputs : [target.name]) add('Sem projeção emitida', name, future);
    }
  }
  // Keep a constant basket over the entire window. Only means are additive.
  let partial = null;
  if (excluded.length && kept.length) {
    partial = {value: replaySum(kept.map(part => replaySum(months.map(t => part.values.get(t))))),
      label: kept.length + '/' + parts.length + ' folhas completas',
      omitted: excluded.map(part => part.name), unit: 'folhas'};
  } else {
    const included = months.filter(t => data.values.has(t));
    if (included.length && included.length < months.length) {
      partial = {value: replaySum(included.map(t => data.values.get(t))),
        label: included.length + '/' + months.length + ' meses completos',
        omitted: [replayMonthRanges(data.missing)], unit: 'meses'};
    }
  }
  return {reason: reason.join(' '), gaps, excluded, partial};
}

function indexReplayPoints(rows) {
  const index = new Map();
  for (const point of rows) {
    if (!index.has(point[0])) index.set(point[0], []);
    index.get(point[0]).push(point);
  }
  return index;
}

// Use only this origin's history and joint path sums. Later actuals are for evaluation only.
function replayWindowScore(snapshot, groupIndex, series, start, end) {
  const {cutoff} = snapshot;
  const data = seriesAccumulation(snapshot, series);
  if (!data) return {cutoff, projection: null, actual: null, error: null, ape: null, missing: true};
  const span = accumulateWindow(data, cutoff, start, end);
  const {past, window, futureMonths} = span;
  const projection = past !== null && window ? past + window[0] : null;
  const cut = replayPeriod(cutoff);
  const later = (groupIndex.get(cutoff) || []).filter(point => {
    const month = replayPeriod(point[1]);
    return month >= start && month <= end && month > cut && Number.isFinite(point[3]);
  });
  const actual = past !== null && later.length === futureMonths
    ? past + replaySum(later.map(point => point[3])) : null;
  const error = projection !== null && actual !== null ? actual - projection : null;
  const pairs = later.filter(point => Number.isFinite(point[4]));
  const partialError = pairs.length > 0 && pairs.length < futureMonths
    ? replaySum(pairs.map(point => point[3] - point[4])) : null;
  return {cutoff, ...span, horizon: data.windows.length, projection, actual, error, laterCount: later.length,
    partialError, pairCount: pairs.length,
    ape: error !== null && actual !== 0 ? 100 * Math.abs(error / actual) : null};
}

function cumulativeReplayRows(graphs, groupIndex, series, start, end, forecastOnly = false) {
  return graphs.map(snapshot => {
    const score = replayWindowScore(snapshot, groupIndex, series, start, end);
    // Score complete out-of-sample windows separately from planning totals.
    return {...score, eligible: !forecastOnly || replayPeriod(snapshot.cutoff) < start};
  });
}

function createReplayMetrics(groups, selections, fmt, graphs, updateGraphErrors, options) {
  let {forecastOnly, calendarWindow} = options;
  const {monthlyGraphs = []} = options;
  const first = document.getElementById('aggregate-start');
  if (!first) return () => {};
  const monthlyCuts = new Map(monthlyGraphs.map(graph => [graph.cutoff, graph]));
  const last = document.getElementById('aggregate-end');
  const aggregateMean = document.getElementById('aggregate-mean');
  const preview = document.getElementById('aggregate-preview');
  const previewName = document.getElementById('aggregate-preview-name');
  const previewLabel = document.getElementById('aggregate-preview-label');
  const targetLabel = document.getElementById('aggregate-target');
  const aggregateRange = document.getElementById('aggregate-range');
  const result = document.getElementById('aggregate-result');
  const revision = document.getElementById('aggregate-revision');
  const monthly = document.getElementById('aggregate-monthly');
  const graphView = document.getElementById('graph-view');
  const isMonthly = () => graphView ? graphView.value === 'monthly' : options.monthly;
  const aggregateSplit = document.getElementById('aggregate-split');
  const horizon = document.getElementById('mae-horizon');
  const view = document.getElementById('model-view');
  let snapshot, policy, target;
  const year = document.getElementById('aggregate-year');
  const yearControl = document.getElementById('annual-plan');
  let limit = options.monthsAhead, windowEdited = false;
  let byMonth = new Map(), activePolicy;
  const period = replayPeriod, month = replayMonth;
  const label = depth => 'Nível ' + (depth + 1);
  const total = replaySum;
  const indexGroups = list => new Map(list.map(group => [
    JSON.stringify([group.policy, group.label, group.name]), indexReplayPoints(group.rows),
  ]));
  let pointIndex = indexGroups(groups);
  const emptyIndex = new Map();
  const points = ({label, name}) => pointIndex.get(JSON.stringify([policy, label, name])) || emptyIndex;
  const displayMean = (value, label = 'Acumulado') => {
    previewLabel.textContent = label;
    aggregateMean.textContent = preview.textContent = fmt(value);
    if (year.value) previewLabel.textContent = label + ' ' + year.value;
    preview.closest('button').title = target.name + ' · ' + preview.textContent;
  };

  let subtotal = null;
  const gapsCard = document.getElementById('aggregate-gaps');
  const reason = document.getElementById('aggregate-reason');
  const missing = document.getElementById('aggregate-missing');
  const option = document.getElementById('aggregate-option');
  const exclude = document.getElementById('aggregate-exclude');
  const optionLabel = document.getElementById('aggregate-option-label');
  const coverage = document.getElementById('aggregate-coverage');

  function resetGaps() {
    gapsCard.hidden = true;
    subtotal = null;
    exclude.onchange = null;
    option.hidden = true;
    exclude.checked = false;
    missing.replaceChildren();
    coverage.textContent = '';
  }

  function showGaps(details) {
    gapsCard.hidden = false;
    reason.textContent = details.reason;
    for (const gap of details.gaps) {
      const line = document.createElement('p');
      const name = document.createElement('b');
      name.textContent = gap.name;
      line.append(name, ' · ' + gap.reason + ' · ' + replayMonthRanges(gap.dates));
      missing.append(line);
    }
    const partial = details.partial;
    if (!partial) {
      if (details.excluded?.length) {
        coverage.textContent = 'Sem cobertura na janela · ' + details.excluded.map(part => part.name).join(', ');
      }
      return;
    }
    option.hidden = false;
    optionLabel.textContent = partial.unit === 'folhas' ? 'Ver sem as folhas incompletas' : 'Ver só os meses completos';
    const excluded = partial.unit === 'folhas' ? 'Fora da soma' : 'Meses fora da soma';
    const scope = partial.label + ' · ' + excluded + ' · ' + partial.omitted.join(', ');
    coverage.textContent = scope;
    exclude.onchange = () => {
      if (exclude.checked) {
        subtotal = partial;
        displayMean(partial.value, 'Subtotal');
        aggregateRange.textContent = scope;
        result.textContent = '';
        aggregateSplit.textContent = 'Soma parcial dos meses e das folhas com cobertura.';
      } else {
        accumulated();
      }
      refreshGraph();
    };
  }

  function accumulated() {
    resetGaps();
    if (!snapshot) return;
    const output = target.name;
    previewName.textContent = output;
    targetLabel.textContent = [target.label, output, 'Corte ' + shortMonth(snapshot.cutoff),
      isMonthly() ? 'Seleção mês a mês' : ''].filter(Boolean).join(' · ');
    result.textContent = '';
    revision.textContent = '';
    monthly.hidden = true;
    const start = period(first.value), end = period(last.value);
    displayMean(null);
    aggregateRange.textContent = '';
    aggregateSplit.textContent = '';
    if (!validWindow()) {
      aggregateRange.textContent = 'Escolha um intervalo válido.';
      showGaps({reason: 'Escolha o mês inicial e final em ordem.', gaps: []});
      return;
    }
    const score = replayWindowScore(snapshot, points(target), target, start, end);
    if (score.missing || score.past === null || (score.futureMonths && !score.window)) {
      showGaps(replayCoverage(snapshot, target, start, end));
    }
    if (score.missing) {
      aggregateRange.textContent = 'Série indisponível neste corte.';
      return;
    }
    const {past, observed, expected, window, futureMonths, projection, actual, error, laterCount} = score;
    const signed = delta => (delta > 0 ? '+' : '') + fmt(delta);
    const monthlySnapshot = monthlyCuts.get(snapshot.cutoff);
    if (graphView?.value === 'primary' && monthlySnapshot && (!window || past === null)) {
      const other = seriesAccumulation(monthlySnapshot, target);
      const alternative = other && accumulateWindow(other, snapshot.cutoff, start, end);
      monthly.hidden = !alternative?.window || alternative.past === null;
    }
    if (past === null) {
      aggregateRange.textContent = observed + '/' + expected + ' meses realizados disponíveis até o corte.';
      return;
    }
    if (!futureMonths) {
      displayMean(past, 'Realizado');
      aggregateRange.textContent = 'Realizado até o corte · ' + observed + (observed === 1 ? ' mês' : ' meses');
      return;
    }
    if (actual !== null && window) {
      result.textContent = 'Realizado na janela ' + fmt(actual) + ' · Δ ' + signed(error);
    } else if (actual !== null) {
      result.textContent = 'Realizado apurado depois do corte · ' + fmt(actual);
    } else if (laterCount) {
      result.textContent = laterCount + '/' + futureMonths + ' meses após o corte com realizado.';
    }
    if (score.partialError !== null) {
      result.textContent += ' Δ parcial ' + signed(score.partialError) + ' em ' + score.pairCount +
        '/' + futureMonths + ' meses previstos.';
    }
    if (!window) {
      const limit = period(snapshot.cutoff) + score.horizon;
      const covered = start <= limit && score.horizon > 0
        ? accumulateWindow(seriesAccumulation(snapshot, target), snapshot.cutoff, start, limit).window : null;
      if (covered) {
        aggregateSplit.textContent = 'Parcial até ' + shortMonth(month(limit)) + ' · ' +
          fmt(past + covered[0]) + ' (' + fmt(past) + ' realizado + ' + fmt(covered[0]) + ' previsto).';
      } else if (observed) {
        aggregateSplit.textContent = fmt(past) + ' realizado até o corte.';
      }
      aggregateRange.textContent = score.horizon
        ? 'Previsão até ' + shortMonth(month(limit)) + '. Falta cobertura até ' + shortMonth(last.value) + '.'
        : 'Sem previsão neste corte. ' + (snapshot.failure || '');
      return;
    }
    if (!observed) {
      aggregateSplit.textContent = 'Previsão · H' + (start - period(snapshot.cutoff)) +
        (start === end ? '' : ' a H' + (end - period(snapshot.cutoff)));
    }
    const [mean, lower, upper] = window;
    displayMean(projection);
    const previous = byMonth.get(period(snapshot.cutoff) - 1);
    if (previous && !observed) {
      const before = seriesAccumulation(previous, target);
      const baseline = before && accumulateWindow(before, previous.cutoff, start, end).window;
      if (baseline) {
        revision.textContent = 'Variação desde ' + shortMonth(previous.cutoff) + ' · ' +
          signed(projection - baseline[0]);
      }
    }
    aggregateRange.textContent = 'Faixa de 95% de ' + fmt(past + lower) + ' a ' + fmt(past + upper);
    if (observed) aggregateSplit.textContent = fmt(past) + ' realizado (' + observed + 'm) + ' +
      fmt(mean) + ' previsto (' + futureMonths + 'm)';
  }

  function row(values, header = false, title = null) {
    const tr = document.createElement('tr');
    if (title) tr.title = title;
    for (const value of values) {
      const td = document.createElement(header ? 'th' : 'td');
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  }

  function validWindow() {
    return first.value !== '' && last.value !== '' && period(first.value) <= period(last.value);
  }

  const chartWindow = document.getElementById('aggregate-chart-window');
  const chart = document.getElementById('aggregate-chart');
  const context = document.getElementById('aggregate-chart-context');
  const note = document.getElementById('aggregate-chart-note');
  const table = document.getElementById('aggregate-chart-rows');
  const compact = new Intl.NumberFormat('pt-BR', {notation: 'compact', maximumSignificantDigits: 3});
  const shortMonth = stamp => stamp.slice(5, 7) + '/' + stamp.slice(2, 4);

  function plotBand(band, cls, series, scale) {
    const plot = document.createElement('div');
    plot.className = 'cumulative-band ' + cls;
    const position = value => (scale.max - value) / (scale.max - scale.min) * 100;
    const zero = position(0);
    plot.style.setProperty('--zero', zero + '%');
    for (const [kind, value] of series) {
      if (value === null) continue;
      const bar = document.createElement('span');
      bar.className = 'cumulative-bar ' + kind;
      bar.style.top = Math.min(position(value), zero) + '%';
      bar.style.height = Math.abs(position(value) - zero) + '%';
      if (value === 0 && zero === 100) bar.classList.add('zero-at-bottom');
      plot.append(bar);
    }
    band.append(plot);
    return plot;
  }

  function drawComparison() {
    if (!snapshot || chartWindow.hidden) return;
    chart.replaceChildren();
    table.replaceChildren();
    context.textContent = policy;
    if (!validWindow()) {
      note.textContent = 'Escolha um intervalo válido em Acumulado no corte.';
      return;
    }
    const start = period(first.value), end = period(last.value);
    const cuts = [...byMonth.values()];
    const rows = cumulativeReplayRows(cuts, points(target), target, start, end, forecastOnly);
    context.textContent = [policy, target.name,
      shortMonth(first.value) + ' a ' + shortMonth(last.value)].join(' · ');
    const scored = rows.filter(row => row.eligible && row.error !== null);
    chartWindow.classList.toggle('forecast-only', !rows.some(row => row.actual !== null));
    const count = scored.length;
    const complete = rows.filter(row => row.projection !== null).length;
    note.textContent = complete + '/' + rows.length + ' cortes com projeção completa. Clique em uma barra para escolher o corte.';
    if (count) note.textContent += ' ' + count + ' cortes com realizado completo para cálculo do erro.';
    if (forecastOnly && count) note.textContent += ' As métricas usam apenas cortes anteriores à janela.';
    if (count) {
      const percentages = scored.filter(row => row.ape !== null);
      const mae = total(scored.map(row => Math.abs(row.error))) / count;
      const mape = percentages.length ? total(percentages.map(row => row.ape)) / percentages.length : null;
      note.textContent += ' MAE ' + fmt(mae) + ' · MAPE ' + (mape === null ? '—' : fmt(mape) + '%')
        + ' (' + percentages.length + ' cortes com realizado diferente de zero).';
    }
    function scale(values, symmetric = false) {
      const min = Math.min(0, ...values), max = Math.max(0, ...values);
      const extent = Math.max(-min, max) || 1;
      return symmetric ? {min: -extent, max: extent} : {min, max: max || (min < 0 ? 0 : 1)};
    }
    const totals = scale(rows.flatMap(row => [row.projection, row.actual]).filter(Number.isFinite));
    const errors = scale(rows.map(row => row.error).filter(Number.isFinite), true);
    const axis = document.createElement('div');
    axis.className = 'cumulative-axis';
    for (const [cls, bounds] of [['totals', totals], ['errors', errors]]) {
      const band = plotBand(axis, cls, [], bounds);
      band.append(...[bounds.max, bounds.min].map(value => {
        const tick = document.createElement('span');
        tick.textContent = compact.format(value);
        return tick;
      }));
    }
    const scroll = document.createElement('div');
    scroll.className = 'cumulative-columns';
    for (const [index, entry] of rows.entries()) {
      const {cutoff, projection, actual, error, ape} = entry;
      const prior = rows[index - 1];
      const change = prior?.projection != null && projection !== null &&
        period(cutoff) === period(prior.cutoff) + 1 && period(cutoff) < start
        ? projection - prior.projection : null;
      const column = document.createElement('button');
      column.type = 'button';
      column.className = 'cumulative-cut';
      if (cutoff === snapshot.cutoff) column.classList.add('active');
      const date = document.createElement('span');
      date.textContent = shortMonth(cutoff);
      date.className = 'cumulative-date';
      column.title = [date.textContent, 'Projeção ' + fmt(projection), 'Realizado ' + fmt(actual),
        'Erro ' + fmt(error)].join(' · ');
      plotBand(column, 'totals', [['projection', projection], ['actual', actual]], totals);
      plotBand(column, 'errors', [['error', error]], errors);
      if (change !== null) column.title += ' · Variação mensal ' + fmt(change);
      column.setAttribute('aria-label', column.title);
      column.setAttribute('aria-pressed', String(cutoff === snapshot.cutoff));
      column.addEventListener('click', () => {
        const selector = document.getElementById('replay-cutoff');
        selector.value = cutoff;
        selector.dispatchEvent(new Event('change'));
      });
      column.append(date);
      scroll.append(column);
      const line = row([cutoff.slice(0, 10), fmt(projection), fmt(change), fmt(actual), fmt(error),
        ape === null ? '—' : fmt(ape) + '%']);
      if (cutoff === snapshot.cutoff) line.className = 'active';
      table.append(line);
    }
    chart.append(axis, scroll);
    const active = scroll.querySelector('.active');
    if (active) {
      const delta = active.getBoundingClientRect().left - scroll.getBoundingClientRect().left;
      scroll.scrollLeft = delta - (scroll.clientWidth - active.offsetWidth) / 2;
    }
  }

  function mae() {
    if (!snapshot) return;
    const outputs = new Map(snapshot.nodes.filter(node => node.depth !== undefined).map(node => [node.name, node.depth]));
    const grid = groups.filter(group => group.policy === policy && group.label === 'Saída');
    const replayScores = step => grid.flatMap(group => {
      const levels = new Map();
      for (const r of group.rows) {
        if (r[2] !== step) continue;
        const depth = r[7] ?? outputs.get(group.name);
        if (depth === undefined) continue;
        if (!levels.has(depth)) levels.set(depth, []);
        if (r[3] !== null && r[4] !== null) levels.get(depth).push(Math.abs(r[3] - r[4]));
      }
      return [...levels].map(([depth, errors]) => ({
        name: group.name, depth, n: errors.length, mae: errors.length ? total(errors) / errors.length : null,
      }));
    }).sort((a, b) => a.depth - b.depth || a.name.localeCompare(b.name));
    const scoresH1 = replayScores(1);
    const preview = [...new Set([...outputs.values(), ...scoresH1.map(score => score.depth)])]
      .sort((a, b) => a - b).map(depth => {
      const rows = scoresH1.filter(score => score.depth === depth && score.n);
      const n = total(rows.map(score => score.n));
      const value = n ? total(rows.map(score => score.mae * score.n)) / n : null;
      const text = document.createElement('span');
      text.textContent = label(depth) + ' · ' + fmt(value) + ' (' + n + ' pares)';
      return text;
    });
    document.getElementById('mae-preview').replaceChildren(...preview);
    document.getElementById('mae-replay').replaceChildren(...replayScores(Number(horizon.value)).map(score =>
      row([label(score.depth), score.name, fmt(score.mae), score.n])));
    const evidence = selections[snapshot.selection_id];
    const heading = document.getElementById('model-head');
    const body = document.getElementById('model-rows');
    const basis = document.getElementById('model-basis');
    if (view.value === 'inputs') {
      const rows = evidence?.inputs || [];
      basis.textContent = rows.length
        ? 'Backtest interno da seleção associada ao corte. Veja as origens de cada especificação e quantas usaram alternativa.'
        : 'Sem MAE marginal arquivado para a seleção deste corte.';
      heading.replaceChildren(row(['Entrada', 'Modelo', 'MAE', 'Origens', 'Alternativa', 'Motivo'], true));
      body.replaceChildren(...rows.map(candidate => row([
        candidate.input, candidate.family, fmt(candidate.mae),
        candidate.origins ?? '—', candidate.fallback_origins ?? '—', candidate.reason ?? '—',
      ], false, candidate.specification)));
    } else {
      const rows = evidence?.combinations || [];
      basis.textContent = rows.length
        ? 'Cada combinação foi pontuada nas saídas do grafo durante a seleção. Passe o mouse no ID para ver as especificações.'
        : 'Sem comparações de combinações arquivadas para a seleção deste corte.';
      heading.replaceChildren(row(['Combinação', 'Nível', 'Saída', 'MAE', 'Pares'], true));
      body.replaceChildren(...rows.flatMap(candidate => Object.entries(candidate.outputs)
        .filter(([name]) => outputs.has(name)).map(([name, score]) => row([
          candidate.id.slice(-8), label(outputs.get(name)), name, fmt(score.mae), score.n,
        ], false, Object.entries(candidate.models).map(([name, model]) => name + ' · ' + model).join('\n')))));
    }
  }

  replayWindow('aggregate-window');
  const openComparison = replayWindow('aggregate-chart-window', drawComparison);
  replayWindow('mae-window');
  function refreshAccumulated() {
    const selectedYear = first.value.slice(0, 4);
    const annual = first.value === selectedYear + '-01' && last.value === selectedYear + '-12';
    if (annual && ![...year.options].some(item => item.value === selectedYear)) {
      year.add(new Option(selectedYear, selectedYear));
    }
    year.value = annual ? selectedYear : '';
    accumulated();
    drawComparison();
    refreshGraph();
  }

  function refreshGraph() {
    const errors = new Map();
    if (snapshot && validWindow()) {
      for (const node of snapshot.nodes) {
        const input = node.kind === 'forecast' || node.kind === 'known';
        if (!input && node.depth === undefined) continue;
        const series = {label: input ? 'Entrada' : 'Saída', name: node.series};
        const score = replayWindowScore(snapshot, points(series), series, period(first.value), period(last.value));
        if (subtotal && series.label === target.label && series.name === target.name) score.subtotal = subtotal;
        errors.set(node.id, {...score, period: shortMonth(first.value) + ' a ' + shortMonth(last.value)});
      }
    }
    updateGraphErrors(errors);
  }
  monthly.addEventListener('click', () => {
    windowEdited = true;
    graphView.value = 'monthly';
    graphView.dispatchEvent(new Event('change'));
  });
  const editWindow = () => {
    windowEdited = true;
    refreshAccumulated();
  };
  first.addEventListener('input', editWindow);
  last.addEventListener('input', editWindow);
  year.addEventListener('change', () => {
    if (!year.value) {
      const panel = document.getElementById('aggregate-window');
      if (panel.hidden) document.getElementById('open-aggregate').click();
      first.focus();
      return;
    }
    first.value = year.value + '-01';
    last.value = year.value + '-12';
    editWindow();
  });
  document.getElementById('compare-year').addEventListener('click', openComparison);
  function configureHorizon() {
    horizon.replaceChildren(...Array.from({length: limit}, (_, i) => new Option('H' + (i + 1), i + 1)));
    yearControl.hidden = !graphs.length;
    year.replaceChildren(new Option('Outro período…', ''));
    const years = new Set();
    for (const graph of graphs) {
      const cut = period(graph.cutoff);
      const end = cut + graph.aggregate.windows.length;
      const earliest = graph.aggregate.observed[0]?.[0];
      for (let y = Math.floor((earliest ? period(earliest) : cut) / 12); y * 12 + 11 <= end; y++) years.add(y);
    }
    for (const y of [...years].sort()) year.add(new Option(y, y));
  }
  configureHorizon();
  horizon.addEventListener('change', mae);
  view.addEventListener('change', mae);
  const update = (nextSnapshot, nextPolicy, nextTarget) => {
    if (!nextSnapshot) {
      target = nextTarget;
      snapshot = null;
      resetGaps();
      displayMean(null);
      showGaps({reason: 'Árvore indisponível neste corte.', gaps: []});
      return;
    }
    snapshot = nextSnapshot;
    if (activePolicy !== nextPolicy) {
      activePolicy = nextPolicy;
      byMonth = new Map(graphs.filter(item => item.policy === nextPolicy)
        .map(item => [period(item.cutoff), item]));
    }
    policy = nextPolicy;
    target = nextTarget;
    const dates = [...byMonth.values()]
      .map(graph => seriesAccumulation(graph, target)?.observed[0]?.[0]).filter(Boolean).sort();
    first.min = last.min = dates[0]?.slice(0, 7) || month(period(snapshot.cutoff) + 1);
    const latest = Math.max(...byMonth.keys());
    first.max = last.max = month(latest + limit);
    if (!windowEdited) {
      if (calendarWindow) {
        [first.value, last.value] = calendarWindow;
        windowEdited = true;
      } else if (isMonthly() && limit >= 23) {
        const nextYear = Number(snapshot.cutoff.slice(0, 4)) + 1;
        first.value = nextYear + '-01';
        last.value = nextYear + '-12';
        windowEdited = true;
      } else {
        first.value = month(period(snapshot.cutoff) + 1);
        last.value = month(period(snapshot.cutoff) + Math.min(limit, 12));
      }
    }
    refreshAccumulated();
    mae();
  };
  update.setView = (nextGroups, nextSelections, nextGraphs, nextForecastOnly, nextCalendarWindow, nextHorizon) => {
    activePolicy = null;
    groups = nextGroups;
    selections = nextSelections;
    graphs = nextGraphs;
    forecastOnly = nextForecastOnly;
    calendarWindow = nextCalendarWindow;
    limit = nextHorizon;
    configureHorizon();
    pointIndex = indexGroups(groups);
  };
  return update;
}
