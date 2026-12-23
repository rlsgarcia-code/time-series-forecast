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
  const past = observed.filter(([stamp]) => replayPeriod(stamp) >= start && replayPeriod(stamp) <= historicalEnd);
  const expected = Math.max(0, historicalEnd - start + 1);
  const futureStart = Math.max(0, start - cut - 1), futureEnd = end - cut - 1;
  return {
    past: past.length === expected ? replaySum(past.map(([, value]) => value)) : null,
    observed: past.length, expected,
    window: windows[futureStart]?.[futureEnd - futureStart],
    futureMonths: Math.max(0, end - Math.max(cut, start - 1)),
  };
}

function indexReplayPoints(rows) {
  const index = new Map();
  for (const point of rows) {
    if (!index.has(point[0])) index.set(point[0], []);
    index.get(point[0]).push(point);
  }
  return index;
}

function cumulativeReplayRows(graphs, groupIndex, series, start, end, forecastOnly = false) {
  return graphs.map(snapshot => {
    const {cutoff} = snapshot;
    if (forecastOnly && replayPeriod(cutoff) >= start) {
      return {cutoff, projection: null, actual: null, error: null, ape: null};
    }
    const data = seriesAccumulation(snapshot, series);
    if (!data) return {cutoff, projection: null, actual: null, error: null, ape: null};
    const {past, window, futureMonths} = accumulateWindow(data, cutoff, start, end);
    const projection = past !== null && window ? past + window[0] : null;
    const points = groupIndex.get(cutoff) || [];
    const later = points.filter(point => {
      const month = replayPeriod(point[1]);
      return month >= start && month <= end && month > replayPeriod(cutoff) && Number.isFinite(point[3]);
    });
    const actual = past !== null && later.length === futureMonths
      ? past + replaySum(later.map(point => point[3])) : null;
    const error = projection !== null && actual !== null ? actual - projection : null;
    return {cutoff, projection, actual, error,
      ape: error !== null && actual !== 0 ? 100 * Math.abs(error / actual) : null};
  });
}

function createReplayMetrics(groups, selections, fmt, graphs, updateGraphErrors, {forecastOnly, calendarWindow}) {
  const first = document.getElementById('aggregate-start');
  if (!first) return () => {};
  const last = document.getElementById('aggregate-end');
  const aggregateMean = document.getElementById('aggregate-mean');
  const preview = document.getElementById('aggregate-preview');
  const previewName = document.getElementById('aggregate-preview-name');
  const targetLabel = document.getElementById('aggregate-target');
  const aggregateRange = document.getElementById('aggregate-range');
  const aggregateSplit = document.getElementById('aggregate-split');
  const horizon = document.getElementById('mae-horizon');
  const view = document.getElementById('model-view');
  let snapshot, policy, target;
  let windowEdited = false;
  const period = replayPeriod, month = replayMonth;
  const label = depth => 'Nível ' + (depth + 1);
  const total = replaySum;
  const indexGroups = list => new Map(list.map(group => [
    JSON.stringify([group.policy, group.label, group.name]), indexReplayPoints(group.rows),
  ]));
  let pointIndex = indexGroups(groups);
  const emptyIndex = new Map();
  const points = ({label, name}) => pointIndex.get(JSON.stringify([policy, label, name])) || emptyIndex;
  const displayMean = value => {
    aggregateMean.textContent = preview.textContent = fmt(value);
    preview.closest('button').title = target.name + ' · ' + preview.textContent;
  };

  function accumulated() {
    if (!snapshot) return;
    const output = target.name;
    previewName.textContent = output;
    targetLabel.textContent = target.label + ' · ' + output;
    const data = seriesAccumulation(snapshot, target);
    const start = period(first.value), end = period(last.value);
    displayMean(null);
    aggregateRange.textContent = '';
    aggregateSplit.textContent = '';
    if (!validWindow()) {
      aggregateRange.textContent = 'Escolha um intervalo válido.';
      return;
    }
    if (forecastOnly && period(snapshot.cutoff) >= start) {
      aggregateRange.textContent = 'Escolha um corte anterior ao início da janela para avaliar a projeção completa.';
      return;
    }
    if (!data) {
      aggregateRange.textContent = 'Série indisponível neste corte.';
      return;
    }
    const {past, observed, expected, window, futureMonths} = accumulateWindow(data, snapshot.cutoff, start, end);
    if (past === null) {
      aggregateRange.textContent = observed + '/' + expected + ' meses realizados disponíveis até o corte.';
      return;
    }
    if (!futureMonths) {
      displayMean(past);
      aggregateRange.textContent = observed + ' meses realizados no corte.';
      return;
    }
    if (!window) {
      aggregateRange.textContent = 'Sem previsão publicada para todo o intervalo.';
      return;
    }
    const [mean, lower, upper] = window;
    displayMean(past + mean);
    aggregateRange.textContent = 'Faixa de 95% de ' + fmt(past + lower) + ' a ' + fmt(past + upper);
    aggregateSplit.textContent = (observed ? fmt(past) + ' realizado + ' : '') + fmt(mean) + ' previsto';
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
      note.textContent = 'Escolha um intervalo válido em Projeção acumulada.';
      return;
    }
    const cuts = graphs.filter(graph => graph.policy === policy);
    const rows = cumulativeReplayRows(cuts, points(target), target, period(first.value), period(last.value),
      forecastOnly);
    context.textContent = [policy, target.name,
      shortMonth(first.value) + ' a ' + shortMonth(last.value)].join(' · ');
    const scored = rows.filter(row => row.error !== null);
    const count = scored.length;
    note.textContent = count + '/' + rows.length + ' cortes com erro calculável. O erro exige projeção e realizado para a janela completa.';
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
    const totals = scale(rows.flatMap(row => [row.projection, row.actual]));
    const errors = scale(rows.map(row => row.error), true);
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
    for (const entry of rows) {
      const {cutoff, projection, actual, error, ape} = entry;
      const column = document.createElement('div');
      column.className = 'cumulative-cut';
      if (cutoff === snapshot.cutoff) column.classList.add('active');
      const date = document.createElement('span');
      date.textContent = shortMonth(cutoff);
      date.className = 'cumulative-date';
      column.title = [date.textContent, 'Projeção ' + fmt(projection), 'Realizado ' + fmt(actual),
        'Erro ' + fmt(error)].join(' · ');
      plotBand(column, 'totals', [['projection', projection], ['actual', actual]], totals);
      plotBand(column, 'errors', [['error', error]], errors);
      column.append(date);
      scroll.append(column);
      const line = row([cutoff.slice(0, 10), fmt(projection), fmt(actual), fmt(error),
        ape === null ? '—' : fmt(ape) + '%']);
      if (cutoff === snapshot.cutoff) line.className = 'active';
      table.append(line);
    }
    chart.append(axis, scroll);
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
  replayWindow('aggregate-chart-window', drawComparison);
  replayWindow('mae-window');
  function refreshAccumulated() {
    accumulated();
    drawComparison();
    const errors = new Map();
    if (snapshot && validWindow()) {
      for (const node of snapshot.nodes) {
        if (node.kind !== 'forecast' && node.depth === undefined) continue;
        const series = {label: node.kind === 'forecast' ? 'Entrada' : 'Saída', name: node.series};
        const [score] = cumulativeReplayRows([snapshot], points(series), series, period(first.value),
          period(last.value), forecastOnly);
        errors.set(node.id, {error: score.error, period: shortMonth(first.value) + ' a ' + shortMonth(last.value)});
      }
    }
    updateGraphErrors(errors);
  }
  const editWindow = () => {
    windowEdited = true;
    refreshAccumulated();
  };
  first.addEventListener('input', editWindow);
  last.addEventListener('input', editWindow);
  horizon.replaceChildren(...Array.from({length: 24}, (_, i) => new Option('H' + (i + 1), i + 1)));
  horizon.addEventListener('change', mae);
  view.addEventListener('change', mae);
  const update = (nextSnapshot, nextPolicy, nextTarget) => {
    if (!nextSnapshot) return;
    snapshot = nextSnapshot;
    policy = nextPolicy;
    target = nextTarget;
    const dates = graphs.filter(graph => graph.policy === policy)
      .map(graph => seriesAccumulation(graph, target)?.observed[0]?.[0]).filter(Boolean).sort();
    first.min = last.min = dates[0]?.slice(0, 7) || month(period(snapshot.cutoff) + 1);
    const latest = graphs.filter(graph => graph.policy === policy).at(-1)?.cutoff || snapshot.cutoff;
    first.max = last.max = month(period(latest) + 24);
    if (!first.value) first.value = calendarWindow?.[0] || month(period(snapshot.cutoff) + 1);
    if (!last.value) last.value = calendarWindow?.[1] || month(period(snapshot.cutoff) + 12);
    refreshAccumulated();
    mae();
  };
  update.setView = (nextGroups, nextSelections, nextGraphs, nextForecastOnly, nextCalendarWindow) => {
    groups = nextGroups;
    selections = nextSelections;
    graphs = nextGraphs;
    forecastOnly = nextForecastOnly;
    if (!windowEdited && !calendarWindow) {
      first.value = nextCalendarWindow?.[0] || '';
      last.value = nextCalendarWindow?.[1] || '';
    }
    pointIndex = indexGroups(groups);
  };
  return update;
}
