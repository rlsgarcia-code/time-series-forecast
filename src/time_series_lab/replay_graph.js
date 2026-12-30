function createReplayGraph(onSelect) {
  const viewport = document.getElementById('graph-viewport');
  if (!viewport) return null;
  const stage = document.getElementById('graph-stage');
  const canvas = document.getElementById('graph-edges');
  const collapse = document.getElementById('graph-collapse');
  const topControls = document.querySelector('.board-top');
  const zoomControls = document.querySelector('.graph-tools');
  const background = getComputedStyle(viewport).backgroundColor;
  const fmt = new Intl.NumberFormat('pt-BR', {maximumFractionDigits: 2});
  const kinds = {forecast: 'Prevista', known: 'Dada', constant: 'Constante',
                 operation: 'Operação', leaf: 'Resultado', group: 'Grupo', total: 'Total'};
  const nodeWidth = 130, nodeHeight = 59, pitchX = 181, pitchY = 84;
  const collapsed = new Set();
  const manual = new Map();
  let graph, topology, nodes = [], edges = [], elements = new Map(), boxes = new Map();
  let selected, x = 0, y = 0, zoom = 1, size = {width: 1, height: 1}, fitZoom = 1;
  let movedView = false, errors = new Map();

  function paintErrors() {
    for (const [id, element] of elements) {
      const badge = element.querySelector('.graph-node-error');
      const score = errors.get(id);
      badge.hidden = !score;
      if (!score) continue;
      const {error, period, projection, actual, partialError, pairCount, futureMonths} = score;
      if (score.subtotal) {
        badge.textContent = 'Parcial ' + fmt.format(score.subtotal.value);
        badge.title = 'Subtotal · ' + score.subtotal.label + ' · ' + period;
        badge.setAttribute('aria-label', badge.title);
        continue;
      }
      const amount = projection ?? actual;
      const kind = projection !== null ? 'Projeção acumulada' : 'Realizado acumulado';
      const signed = value => (value > 0 ? '+' : '') + fmt.format(value);
      let reading = '—', description = 'Cobertura incompleta';
      if (error !== null) {
        reading = 'Δ ' + signed(error);
        description = 'Realizado − projeção: ' + signed(error);
      } else if (partialError != null) {
        reading = 'Δ* ' + signed(partialError);
        description = 'Desvio parcial em ' + pairCount + '/' + futureMonths + ' meses previstos: ' + signed(partialError);
      } else if (amount !== null) {
        reading = (projection !== null ? 'Σ ' : 'R ') + fmt.format(amount);
        description = kind + ': ' + fmt.format(amount);
      }
      badge.textContent = reading;
      const label = description + ' · ' + period;
      badge.title = label;
      badge.setAttribute('aria-label', label);
    }
  }

  function visibleGraph() {
    const incoming = new Map(graph.nodes.map(node => [node.id, []]));
    const sources = new Set();
    for (const edge of graph.edges) {
      incoming.get(edge.target).push(edge.source);
      sources.add(edge.source);
    }
    const shown = new Set();
    function visit(id) {
      if (shown.has(id)) return;
      shown.add(id);
      if (!collapsed.has(id)) incoming.get(id).forEach(visit);
    }
    graph.nodes.filter(node => !sources.has(node.id)).forEach(node => visit(node.id));
    nodes = graph.nodes.filter(node => shown.has(node.id));
    edges = graph.edges.filter(edge => shown.has(edge.source) && shown.has(edge.target) && !collapsed.has(edge.target));
  }

  function positionNodes() {
    const parents = new Map(nodes.map(node => [node.id, []]));
    for (const edge of edges) {
      parents.get(edge.source).push(edge.target);
    }
    const rank = new Map();
    function depth(id) {
      if (!rank.has(id)) rank.set(id, Math.max(0, ...parents.get(id).map(parent => depth(parent) + 1)));
      return rank.get(id);
    }
    const levels = [];
    for (const node of nodes) (levels[depth(node.id)] ||= []).push(node.id);
    const cols = levels.length;
    const longest = Math.max(1, ...levels.map(level => level.length));
    const order = new Map();
    // Consecutive columns follow their parents' average row. Shared inputs stay between branches.
    levels.forEach((level, index) => {
      const score = id => {
        const rows = parents.get(id).map(parent => order.get(parent)).filter(Number.isFinite);
        return rows.length ? rows.reduce((a, b) => a + b) / rows.length : 0;
      };
      if (index) level.sort((a, b) => score(a) - score(b));
      level.forEach((id, row) => order.set(id, row + (longest - level.length) / 2));
    });
    boxes = new Map(nodes.map(node => {
      const origin = {left: 18 + (cols - 1 - rank.get(node.id)) * pitchX, top: 18 + order.get(node.id) * pitchY};
      return [node.id, origin];
    }));
    for (const node of nodes) {
      if (manual.has(node.id)) move(node.id, manual.get(node.id));
    }
    size = {width: Math.max(1, ...[...boxes.values()].map(box => box.left + nodeWidth + 26)),
            height: Math.max(1, ...[...boxes.values()].map(box => box.top + nodeHeight + 26))};
  }

  function move(id, target) {
    const left = Math.max(12, Math.round(target.left / 12) * 12);
    let top = Math.max(12, Math.round(target.top / 12) * 12);
    const others = [...boxes].filter(([key]) => key !== id).map(([, box]) => box);
    while (others.some(box => Math.abs(left - box.left) < nodeWidth + 12 && Math.abs(top - box.top) < nodeHeight + 12)) {
      top += 12;
    }
    boxes.set(id, {left, top});
  }

  function drawEdges() {
    // Render the visible viewport only. Large graphs keep a fixed-size canvas.
    const ctx = canvas.getContext('2d');
    const ratio = window.devicePixelRatio || 1;
    const {clientWidth: w, clientHeight: h} = viewport;
    const width = Math.round(w * ratio), height = Math.round(h * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.translate(x, y);
    ctx.scale(zoom, zoom);
    ctx.font = 'bold 13px system-ui,sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const edge of edges) {
      const a = boxes.get(edge.source), b = boxes.get(edge.target);
      const isForward = b.left >= a.left + nodeWidth;
      const startX = a.left + (isForward ? nodeWidth : 0), endX = b.left + (isForward ? 0 : nodeWidth);
      const startY = a.top + nodeHeight / 2, endY = b.top + nodeHeight / 2;
      const middle = (startX + endX) / 2;
      const active = selected === edge.source || selected === edge.target;
      ctx.strokeStyle = active ? '#006b60' : '#819c9c';
      ctx.lineWidth = active ? 2.2 : 1.2;
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.bezierCurveTo(middle, startY, middle, endY, endX, endY);
      const arrow = isForward ? 6 : -6;
      ctx.moveTo(endX - arrow, endY - 3);
      ctx.lineTo(endX, endY);
      ctx.lineTo(endX - arrow, endY + 3);
      ctx.stroke();
      const midY = (startY + endY) / 2;
      const width = ctx.measureText(edge.label).width + 6;
      ctx.fillStyle = background;
      ctx.fillRect(middle - width / 2, midY - 9, width, 18);
      ctx.fillStyle = '#32565a';
      ctx.fillText(edge.label, middle, midY);
    }
  }

  function paint() {
    for (const [id, el] of elements) {
      const {left, top} = boxes.get(id);
      el.style.transform = `translate(${x + left * zoom}px,${y + top * zoom}px) scale(${zoom})`;
      const active = id === selected;
      el.classList.toggle('selected', active);
      el.querySelector('.graph-node-main').setAttribute('aria-pressed', String(active));
    }
    drawEdges();
  }

  function fit({overview = false} = {}) {
    const width = viewport.clientWidth, height = viewport.clientHeight;
    const viewportRect = viewport.getBoundingClientRect();
    const top = topControls.getBoundingClientRect().bottom - viewportRect.top + 12;
    const bottom = zoomControls.getBoundingClientRect().top - viewportRect.top - 12;
    const available = Math.max(1, bottom - top);
    fitZoom = Math.min(Math.max(1, width - 24) / size.width, available / size.height, 1.12);
    zoom = overview ? fitZoom : Math.max(.43, fitZoom);
    x = Math.max(12, (width - size.width * zoom) / 2);
    y = top + Math.max(0, (available - size.height * zoom) / 2);
    movedView = false;
    paint();
  }

  function zoomAt(factor, atX = viewport.clientWidth / 2, atY = viewport.clientHeight / 2) {
    const next = Math.max(Math.min(fitZoom, .43), Math.min(2.5, zoom * factor));
    x = atX - (atX - x) * next / zoom;
    y = atY - (atY - y) * next / zoom;
    zoom = next;
    replayWindows.setZoom(next);
    movedView = true;
    paint();
  }

  function text(tag, value, className) {
    const el = document.createElement(tag);
    el.textContent = value;
    if (className) el.className = className;
    return el;
  }

  function select(node) {
    onSelect(node);
  }

  function render() {
    for (const el of elements.values()) el.remove();
    elements = new Map();
    visibleGraph();
    positionNodes();
    for (const node of nodes) {
      const el = text('div', '', 'graph-node ' + node.kind);
      el.dataset.id = node.id;
      const main = text('button', '', 'graph-node-main');
      main.type = 'button';
      main.title = node.name;
      const reading = text('span', '', 'graph-node-reading');
      reading.append(text('span', node.value === null ? '—' : fmt.format(node.value), 'graph-node-value'),
                     text('span', '', 'graph-node-error'));
      main.append(text('span', kinds[node.kind], 'graph-node-kind'), text('b', node.name), reading);
      main.addEventListener('click', () => {
        if (!dragged) select(node);
      });
      el.append(main);
      if ((node.kind === 'group' || node.kind === 'total') && graph.edges.some(edge => edge.target === node.id)) {
        const closed = collapsed.has(node.id);
        const toggle = text('button', closed ? '+' : '−', 'graph-toggle');
        toggle.type = 'button';
        toggle.setAttribute('aria-label', (closed ? 'Expandir ' : 'Recolher ') + node.name);
        toggle.setAttribute('aria-expanded', String(!closed));
        toggle.addEventListener('click', () => {
          if (closed) collapsed.delete(node.id);
          else collapsed.add(node.id);
          render();
          fit();
        });
        el.append(toggle);
      }
      elements.set(node.id, el);
      stage.append(el);
    }
    const groups = graph.nodes.filter(node => node.kind === 'group');
    collapse.hidden = !groups.length;
    const all = groups.length > 0 && groups.every(node => collapsed.has(node.id));
    collapse.setAttribute('aria-pressed', String(all));
    collapse.textContent = all ? 'Expandir grupos' : 'Recolher grupos';
    paintErrors();
    paint();
  }

  let pointer, dragged = false;
  viewport.addEventListener('pointerdown', event => {
    if (event.button !== 0 || event.target.closest('.graph-toggle')) return;
    dragged = false;
    const el = event.target.closest('.graph-node');
    const id = el?.dataset.id;
    pointer = {id, px: event.clientX, py: event.clientY, viewX: x, viewY: y,
               origin: id ? boxes.get(id) : null, pointerId: event.pointerId};
  });
  viewport.addEventListener('pointermove', event => {
    if (!pointer || event.pointerId !== pointer.pointerId) return;
    const dx = event.clientX - pointer.px, dy = event.clientY - pointer.py;
    if (!dragged && Math.hypot(dx, dy) < 5) return;
    if (!dragged) viewport.setPointerCapture(event.pointerId);
    dragged = true;
    viewport.classList.add('dragging');
    if (pointer.id) {
      move(pointer.id, {left: pointer.origin.left + dx / zoom, top: pointer.origin.top + dy / zoom});
      manual.set(pointer.id, boxes.get(pointer.id));
    } else {
      x = pointer.viewX + dx;
      y = pointer.viewY + dy;
      movedView = true;
    }
    paint();
  });
  function endDrag() {
    if (pointer?.id && dragged) {
      const box = boxes.get(pointer.id);
      size.width = Math.max(size.width, box.left + nodeWidth + 26);
      size.height = Math.max(size.height, box.top + nodeHeight + 26);
    }
    pointer = null;
    viewport.classList.remove('dragging');
    setTimeout(() => { dragged = false; }, 0);
  }
  viewport.addEventListener('pointerup', endDrag);
  viewport.addEventListener('pointercancel', endDrag);
  viewport.addEventListener('pointerleave', () => { if (!dragged) endDrag(); });
  viewport.addEventListener('wheel', event => {
    event.preventDefault();
    const rect = viewport.getBoundingClientRect();
    zoomAt(event.deltaY < 0 ? 1.13 : 1 / 1.13, event.clientX - rect.left, event.clientY - rect.top);
  }, {passive: false});
  viewport.addEventListener('keydown', event => {
    if (event.target !== viewport) return;
    const direction = {ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40]}[event.key];
    if (direction) {
      event.preventDefault();
      x += direction[0];
      y += direction[1];
      movedView = true;
      paint();
    } else if (event.key === '+' || event.key === '-') {
      zoomAt(event.key === '+' ? 1.25 : .8);
    }
  });
  collapse.addEventListener('click', () => {
    const all = collapse.getAttribute('aria-pressed') === 'true';
    graph.nodes.filter(node => node.kind === 'group').forEach(node => {
      if (all) collapsed.delete(node.id);
      else collapsed.add(node.id);
    });
    render();
    fit();
  });
  document.getElementById('graph-plus').addEventListener('click', () => zoomAt(1.25));
  document.getElementById('graph-minus').addEventListener('click', () => zoomAt(.8));
  document.getElementById('graph-fit').addEventListener('click', () => {
    manual.clear();
    render();
    fit({overview: true});
    replayWindows.setZoom(zoom);
  });
  window.addEventListener('resize', () => {
    if (movedView) paint();
    else fit();
  });
  return {
    setErrors(next) {
      errors = next;
      paintErrors();
    },
    show(snapshot, nodeId, {reveal = false} = {}) {
      selected = nodeId;
      if (!snapshot) return;
      const key = JSON.stringify([snapshot.nodes.map(node => node.id), snapshot.edges]);
      const changed = key !== topology || !graph;
      if (changed) {
        topology = key;
        if (!graph && snapshot.nodes.length > 28) {
          snapshot.nodes.filter(node => node.kind === 'group').forEach(node => collapsed.add(node.id));
        }
        graph = snapshot;
        render();
        fit();
      } else {
        graph = snapshot;
        const byId = new Map(snapshot.nodes.map(node => [node.id, node]));
        for (const node of nodes) {
          node.value = byId.get(node.id).value;
          elements.get(node.id).querySelector('.graph-node-value').textContent =
            node.value === null ? '—' : fmt.format(node.value);
        }
        paint();
      }
      if (reveal && nodeId && !elements.has(nodeId)) {
        const parents = new Map(snapshot.nodes.map(node => [node.id, []]));
        for (const edge of snapshot.edges) parents.get(edge.source).push(edge.target);
        const seen = new Set();
        const revealParents = id => {
          if (seen.has(id)) return;
          seen.add(id);
          for (const parent of parents.get(id) || []) {
            collapsed.delete(parent);
            revealParents(parent);
          }
        };
        revealParents(nodeId);
        render();
        fit();
      }
      const element = reveal && elements.get(nodeId);
      if (element) {
        const bounds = element.getBoundingClientRect();
        const frame = viewport.getBoundingClientRect();
        const top = topControls.getBoundingClientRect().bottom;
        if (bounds.left < frame.left || bounds.right > frame.right || bounds.top < top || bounds.bottom > frame.bottom) {
          x += (frame.left + frame.right - bounds.left - bounds.right) / 2;
          y += (top + frame.bottom - bounds.top - bounds.bottom) / 2;
          movedView = true;
          paint();
        }
      }
    },
  };
}
