"""Exercise the offline calculation with the same asset embedded in the HTML."""

from importlib.resources import files
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed to exercise the offline HTML")
def test_offline_window_at_different_cutoffs():
    script = files("time_series_lab").joinpath("replay_metrics.js").read_text(encoding="utf-8")
    checks = """
const assert = require('node:assert/strict');
const output = {label: 'Saída', name: 'total'};
const cutoff = '2026-11-30';
const observed = [['2026-09', 0], ['2026-10', 20], ['2026-11', 30]];
const windows = [[[40, 35, 45], [100, 97, 112]], [[60, 56, 69]]];
const snapshot = {cutoff, aggregate: {output: 'total', observed, windows}};
const index = indexReplayPoints([[cutoff, '2026-12', 1, 42, 40], [cutoff, '2027-01', 2, null, 60]]);
const score = (start, end) => replayWindowScore(snapshot, index, output, replayPeriod(start), replayPeriod(end));

const mixed = score('2026-10', '2027-01');
assert.equal(mixed.projection, 150);
assert.deepEqual(mixed.window, [100, 97, 112]);
assert.equal(mixed.actual, null);
assert.equal(mixed.partialError, 2);
assert.equal(mixed.error, null);
assert.equal(score('2026-09', '2026-10').actual, 20);
assert.equal(score('2026-09', '2026-10').error, null);
assert.equal(score('2027-01', '2027-01').projection, 60);
assert.equal(score('2026-08', '2026-12').projection, null);
assert.equal(score('2026-10', '2027-02').projection, null);

const earlier = {cutoff: '2026-10-31', aggregate: {
  output: 'total', observed: observed.slice(0, 2), windows: [[[31], [76]], [[45]]],
}};
const pair = indexReplayPoints([[earlier.cutoff, '2026-11', 1, 30, 31],
  [earlier.cutoff, '2026-12', 2, 42, 45]]);
const [then, now] = cumulativeReplayRows([earlier, snapshot], pair, output,
  replayPeriod('2026-10'), replayPeriod('2026-12'), true);
assert.equal(then.projection, 96);
assert.equal(then.actual, 92);
assert.equal(then.error, -4);
assert.equal(then.eligible, false);
assert.equal(now.projection, 90);
assert.equal(now.actual, null);
const [future] = cumulativeReplayRows([earlier], pair, output,
  replayPeriod('2026-11'), replayPeriod('2026-12'), true);
assert.equal(future.eligible, true);
assert.equal(future.projection, 76);
assert.equal(future.error, -4);

const cuts = Array.from({length: 12}, (_, month) => ({
  cutoff: '2025-' + String(month + 1).padStart(2, '0') + '-28',
  aggregate: {output: 'total', observed: [], windows: Array.from({length: 48}, (_, offset) =>
    Array.from({length: 48 - offset}, (_, index) => [(index + 1) * (month + 1)]))},
}));
const plan = cumulativeReplayRows(cuts, new Map(), output,
  replayPeriod('2027-01'), replayPeriod('2027-12'), true);
assert.deepEqual(plan.map(row => row.projection), Array.from({length: 12}, (_, i) => 12 * (i + 1)));
assert.ok(plan.every(row => row.eligible && row.actual === null && row.error === null));
"""
    subprocess.run(["node", "-"], input=script + "\n" + checks, text=True, check=True, timeout=15)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed to exercise the offline HTML")
def test_incomplete_tree_diagnosis_and_optional_subtotal():
    script = files("time_series_lab").joinpath("replay_metrics.js").read_text(encoding="utf-8")
    checks = '''
const assert = require('node:assert/strict');
const first = replayPeriod('2025-01');
const cut = '2025-02-28';
const series = (values, h1) => ({
  observed: values.map((value,i) => [replayMonth(first+i), value]).filter(pair => pair[1] !== null),
  windows: h1 == null ? [] : [[[h1]]],
});
const target = {name:'total', label:'Saída'};
const root = series([null, 35], 29);
const x = series([0, 6], 8), factor = series([null, 2], 1);
const a = series([0, 12], 16), b = series([null, 12], 8), c = series([null, 11], 5);
const graph = {
  cutoff: cut, aggregate: {...root,output:'total'},
  accumulations: {Entrada:{x, factor}, Saída:{a,b,c,group:series([null,23],13)}},
  nodes: ['total','group','a','b','c'].map(name => ({id:'output:'+name,series:name,depth:1,
    kind:['a','b','c'].includes(name)?'leaf':'group'})).concat([
      {id:'x',series:'x',kind:'forecast'},{id:'f',series:'factor',kind:'known'}]),
  edges: [['x','output:a'],['x','output:b'],['f','output:b'],['f','output:c'],
    ['output:a','output:total'],['output:b','output:group'],['output:c','output:group'],
    ['output:group','output:total']].map(([source,target])=>({source,target})),
};
const gap = replayCoverage(graph, target, first, first+2);
assert.deepEqual(gap.gaps, [{name:'factor', reason:'Sem realizado', dates:[first]}]);
assert.deepEqual(gap.partial.omitted, ['b','c']);
assert.equal(gap.partial.value,28);
assert.equal(gap.partial.unit,'folhas');
assert.equal(replayWindowScore(graph,new Map(),target,first,first+2).projection,null);
const child = replayCoverage(graph,{name:'group',label:'Saída'},first,first+2);
assert.equal(child.partial.value,36);
assert.equal(child.partial.unit,'meses');
assert.equal(replayCoverage(graph,{name:'factor',label:'Entrada'},first,first).partial,null);
const outside = replayCoverage(graph,target,first+2,first+3);
assert.equal(outside.partial.value,29);
assert.equal(outside.partial.unit,'meses');
assert.deepEqual(outside.gaps.map(gap => gap.name).sort(),['factor','x']);
const failed = {...graph,aggregate:{...root,output:'total',windows:[]},
  accumulations:{Entrada:{factor:{...factor,windows:[]},x:{...x,windows:[]}},
    Saída:{a:{...a,windows:[]},b:{...b,windows:[]},c:{...c,windows:[]}}},
  calendar_gaps:{factor:['2025-03-31','2025-04-30','2025-06-30']}};
const outage = replayCoverage(failed,target,first+2,first+3);
assert.equal(outage.partial,null);
assert.equal(outage.gaps[0].name,'factor');
assert.equal(replayMonthRanges(outage.gaps[0].dates),'03/2025 a 04/2025, 06/2025');
assert.deepEqual(replayCoverage(graph,target,first+1,first+2).gaps,[]);
'''
    subprocess.run(["node", "-"], input=script + "\n" + checks, text=True, check=True, timeout=15)


def test_undefined_formula_preserves_valid_months():
    import pandas as pd
    from time_series_lab import ForecastVariable
    from time_series_lab.replay_graph import history_and_windows

    dates = pd.date_range("2025-01-31", periods=3, freq="ME", tz="UTC")
    expr = ForecastVariable.leaf("x", mode="forecast", source="x") / ForecastVariable.leaf(
        "y", mode="forecast", source="y",
    )
    data = {"x": dict.fromkeys(dates, 10.), "y": dict(zip(dates, [2., 0., 5.], strict=True))}
    result = history_and_windows(expr, data, None, "ratio")
    assert result["observed"] == [[dates[0], 5.], [dates[2], 2.]]
