const replayWindows = (() => {
  const open = [];
  const narrow = matchMedia('(max-width: 759px)');
  const workspace = document.querySelector('.graph-workspace');
  const gap = 12;
  const clamp = (value, lower, upper) => Math.max(lower, Math.min(value, upper));
  const rect = element => element.getBoundingClientRect();
  let pendingResize;
  let scale = 1;
  const registry = new Map();

  function area() {
    return {left: gap, top: rect(document.querySelector('.board-top')).bottom + gap,
      right: window.innerWidth - gap, bottom: rect(document.querySelector('.graph-tools')).top - gap};
  }

  function place(element, left, top, width, height) {
    for (const [key, value] of Object.entries({left, top, width, height})) {
      const logical = key === 'width' || key === 'height' ? value / scale : value;
      element.style.setProperty('--window-' + key, logical + 'px');
    }
  }

  function clear(element) {
    for (const key of ['left', 'top', 'width', 'height']) {
      element.style.removeProperty('--window-' + key);
    }
  }

  function focus(element) {
    const previous = open.indexOf(element);
    if (previous < 0) return;
    open.splice(previous, 1);
    open.push(element);
    open.forEach((item, index) => {
      item.classList.toggle('front', item === element);
      item.style.zIndex = 6 + index;
    });
    updateNavigation();
  }

  function updateNavigation() {
    const nav = document.getElementById('window-switcher');
    if (!nav) return;
    const items = [...registry.keys()].filter(item => open.includes(item));
    nav.hidden = !items.length;
    for (const [item, button] of registry) {
      button.hidden = !items.includes(item);
      button.setAttribute('aria-pressed', String(item.classList.contains('front')));
      button.textContent = item.querySelector('.window-titlebar h2').textContent;
    }
  }

  function overlaps(a, b) {
    return a.left < b.right + gap && a.right + gap > b.left &&
      a.top < b.bottom + gap && a.bottom + gap > b.top;
  }

  function findFree(element, bounds, preferred) {
    const other = open.filter(item => item !== element && !item.hidden).map(rect);
    const size = rect(element);
    const width = Math.min(size.width, bounds.right - bounds.left);
    const height = Math.min(size.height, bounds.bottom - bounds.top);
    const left = [preferred.left, bounds.left, bounds.right - width];
    const top = [preferred.top, bounds.top, bounds.bottom - height];
    for (const box of other) {
      left.push(box.right + gap, box.left - gap - width);
      top.push(box.bottom + gap, box.top - gap - height);
    }
    for (const y of top) {
      for (const x of left) {
        const box = {left: x, top: y, right: x + width, bottom: y + height};
        if (x < bounds.left - .5 || y < bounds.top - .5 || box.right > bounds.right + .5 ||
            box.bottom > bounds.bottom + .5 || other.some(item => overlaps(box, item))) continue;
        place(element, x, y, width, height);
        return true;
      }
    }
    return false;
  }

  function arrange() {
    const items = open.filter(element => !element.hidden);
    if (!items.length) return;
    if (narrow.matches) {
      items.forEach(clear);
      return;
    }
    const bounds = area();
    if (items.length === 1) {
      const [element] = items;
      clear(element);
      findFree(element, bounds, rect(element));
      return;
    }
    // Try the grid that offers the most readable cells for this viewport.
    const width = bounds.right - bounds.left, height = bounds.bottom - bounds.top;
    const layouts = items.map((_, index) => {
      const columns = index + 1, rows = Math.ceil(items.length / columns);
      const w = (width - gap * (columns - 1)) / columns;
      const h = (height - gap * (rows - 1)) / rows;
      return {columns, w, h, score: Math.min(w / 400, h / 260)};
    });
    const {columns, w, h} = layouts.reduce((best, layout) => layout.score > best.score ? layout : best);
    // Keep the projection in a predictable corner and inspect its options alongside it.
    const ordered = [...items].sort((a, b) => Number(b.id === 'series-window') - Number(a.id === 'series-window'));
    ordered.forEach((element, i) => {
      const x = bounds.right - w - (i % columns) * (w + gap);
      const y = bounds.top + Math.floor(i / columns) * (h + gap);
      place(element, x, y, w, h);
    });
  }

  function position(element) {
    if (narrow.matches || element.hidden) return;
    const preferred = rect(element);
    if (!findFree(element, area(), preferred)) arrange();
  }

  function opened(element) {
    open.push(element);
    focus(element);
    document.getElementById('arrange-windows').hidden = false;
    position(element);
  }

  function closed(element) {
    const index = open.indexOf(element);
    if (index < 0) return;
    open.splice(index, 1);
    element.classList.remove('front');
    if (open.length) focus(open.at(-1));
    updateNavigation();
    document.getElementById('arrange-windows').hidden = !open.length;
  }

  function register(element) {
    const nav = document.getElementById('window-switcher');
    if (!nav) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.hidden = true;
    button.setAttribute('aria-controls', element.id);
    button.addEventListener('click', () => {
      focus(element);
      element.querySelector('[data-window-close]').focus({preventScroll: true});
    });
    registry.set(element, button);
    nav.append(button);
  }

  function resize(element, width, height) {
    if (narrow.matches) return;
    const box = rect(element), bounds = area();
    const maxWidth = bounds.right - box.left, maxHeight = bounds.bottom - box.top;
    const w = clamp(width, Math.min(268 * scale, maxWidth), maxWidth);
    const h = clamp(height, Math.min(165 * scale, maxHeight), maxHeight);
    place(element, box.left, box.top, w, h);
  }

  function move(element, left, top) {
    const box = rect(element), bounds = area();
    place(element, clamp(left, bounds.left, bounds.right - box.width),
          clamp(top, bounds.top, bounds.bottom - box.height), box.width, box.height);
  }

  function fitContent(element) {
    if (!element || element.hidden || narrow.matches) return;
    if (open.length > 1) {
      arrange();
      return;
    }
    const before = rect(element);
    clear(element);
    if (!findFree(element, area(), before)) arrange();
  }

  function setZoom(value) {
    if (!workspace) return;
    const previous = scale;
    scale = clamp(value, .4, 1.12);
    if (scale === previous) return;
    const positions = open.map(element => [element, rect(element)]);
    workspace.style.setProperty('--window-scale', scale);
    if (narrow.matches) return;
    const bounds = area();
    for (const [element, old] of positions) {
      const box = rect(element);
      const width = Math.min(box.width, bounds.right - bounds.left);
      const height = Math.min(box.height, bounds.bottom - bounds.top);
      place(element, clamp(old.left, bounds.left, bounds.right - width),
            clamp(old.top, bounds.top, bounds.bottom - height), width, height);
    }
    if (scale > previous && open.some((element, i) =>
      open.slice(i + 1).some(other => overlaps(rect(element), rect(other))))) arrange();
    document.dispatchEvent(new Event('replay:zoom'));
  }

  document.getElementById('arrange-windows')?.addEventListener('click', arrange);
  window.addEventListener('resize', () => {
    cancelAnimationFrame(pendingResize);
    pendingResize = requestAnimationFrame(arrange);
  });
  return {opened, closed, focus, move, resize, fitContent, register, setZoom};
})();

function replayWindow(id, onOpen = () => {}) {
  const element = document.getElementById(id);
  if (!element) return () => {};
  const bar = element.querySelector('.window-titlebar');
  const close = element.querySelector('[data-window-close]');
  const launcher = document.querySelector('[aria-controls="' + id + '"]');
  const grip = document.createElement('button');
  grip.className = 'window-resize';
  grip.type = 'button';
  grip.setAttribute('aria-label', 'Redimensionar ' + element.getAttribute('aria-label'));
  grip.title = 'Arraste ou use as setas para redimensionar';
  element.append(grip);
  replayWindows.register(element);
  let trigger;

  function dismiss(restoreFocus = true) {
    element.hidden = true;
    replayWindows.closed(element);
    launcher?.setAttribute('aria-expanded', 'false');
    const menu = trigger?.closest('details:not([open])');
    const previous = menu?.querySelector('summary') || trigger;
    if (restoreFocus && previous?.isConnected) previous.focus({preventScroll: true});
  }

  function gesture(handle, callback) {
    let drag;
    handle.addEventListener('pointerdown', event => {
      if (event.button !== 0 || (handle === bar && event.target.closest('button'))) return;
      drag = {id: event.pointerId, x: event.clientX, y: event.clientY, box: element.getBoundingClientRect()};
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener('pointermove', event => {
      if (drag?.id !== event.pointerId) return;
      callback(drag.box, event.clientX - drag.x, event.clientY - drag.y);
    });
    handle.addEventListener('lostpointercapture', () => { drag = null; });
  }

  gesture(bar, (box, dx, dy) => replayWindows.move(element, box.left + dx, box.top + dy));
  gesture(grip, (box, dx, dy) => replayWindows.resize(element, box.width + dx, box.height + dy));
  grip.addEventListener('keydown', event => {
    const direction = {ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20]}[event.key];
    if (!direction) return;
    event.preventDefault();
    const {width, height} = element.getBoundingClientRect();
    replayWindows.resize(element, width + direction[0], height + direction[1]);
  });
  element.addEventListener('pointerdown', () => replayWindows.focus(element));
  close.addEventListener('click', () => dismiss());
  element.addEventListener('keydown', event => { if (event.key === 'Escape') dismiss(); });
  element.addEventListener('replay:close', () => dismiss(false));

  function show() {
    const wasHidden = element.hidden;
    if (wasHidden) trigger = document.activeElement;
    element.hidden = false;
    if (!wasHidden) replayWindows.focus(element);
    launcher?.setAttribute('aria-expanded', 'true');
    onOpen();
    if (wasHidden) replayWindows.opened(element);
    close.focus({preventScroll: true});
  }
  launcher?.addEventListener('click', () => {
    if (!element.hidden && element.classList.contains('front')) dismiss();
    else show();
  });
  return show;
}
