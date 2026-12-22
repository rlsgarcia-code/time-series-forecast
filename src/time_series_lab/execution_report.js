(() => {
  const series = document.getElementById('series');
  const month = document.getElementById('period');
  const panels = [...document.querySelectorAll('.panel')];
  function update() {
    panels.forEach((panel, index) => { panel.hidden = index !== series.selectedIndex; });
    const panel = panels[series.selectedIndex];
    const hit = panel.querySelectorAll('.hit')[month.selectedIndex];
    const cursor = panel.querySelector('.cursor');
    cursor.setAttribute('transform', 'translate(' + hit.dataset.x + ',0)');
    cursor.querySelector('circle').setAttribute('cy', hit.dataset.y);
    panel.querySelectorAll('.reading').forEach((item, i) => { item.hidden = i !== month.selectedIndex; });
  }
  if (series) {
    series.addEventListener('change', update);
    month.addEventListener('change', update);
    document.getElementById('projecao').addEventListener('click', e => {
      if (e.target.matches('.hit')) {
        month.selectedIndex = Number(e.target.dataset.index);
        update();
      }
    });
    update();
  }
  function reveal(hash) {
    const target = document.getElementById(hash.slice(1));
    if (target && target.matches('details')) target.open = true;
  }
  document.addEventListener('click', e => {
    const link = e.target.closest('a[href^="#"]');
    if (link) reveal(link.hash);
  });
  window.addEventListener('hashchange', () => reveal(location.hash));
  reveal(location.hash);
})();
