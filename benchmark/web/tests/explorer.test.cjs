// Runs the explorer's own script against the real final-campaign CSVs. fetch
// resolves URLs relative to benchmark/web/, exactly as a browser does when the
// repository root is served, so a broken relative path fails these checks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const web = process.env.EXPLORER_WEB || path.join(__dirname, '..');
const repo = path.join(web, '..', '..');
const results = process.env.EXPLORER_RESULTS || path.join(repo, 'experiments/glm-recheck-2026-11-07/results');
const fixtures = path.resolve(__dirname, '../../../experiments/glm-recheck-2026-11-07/results');
const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function csv(name) {
  const [head, ...lines] = fs.readFileSync(path.join(fixtures, name), 'utf8').trim().split('\n');
  const keys = head.split(',');
  return lines.map(l => Object.fromEntries(l.split(',').map((v, i) => [keys[i], v])));
}

function explorer({ missing = [] } = {}) {
  const nodes = {};
  const el = id => nodes[id] ??= { id, innerHTML: '', textContent: '', hidden: false, handlers: {},
    addEventListener(name, fn) { this.handlers[name] = fn; } };
  const requested = [];
  const context = {
    console, location: { protocol: 'http:' }, document: { getElementById: el },
    async fetch(url) {
      const file = path.resolve(web, url);
      requested.push(path.relative(repo, file));
      if (missing.includes(path.basename(file)) || !fs.existsSync(file)) return { ok: false, status: 404 };
      return { ok: true, status: 200, text: async () => fs.readFileSync(file, 'utf8') };
    },
  };
  vm.createContext(context);
  vm.runInContext(script, context);
  const run = src => vm.runInContext(src, context);
  return { el, run, requested, read: src => JSON.parse(run(`JSON.stringify(${src})`)) };
}

const close = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-6, `${msg}: ${a} != ${b}`);
const tests = [];
const test = (name, fn) => tests.push([name, fn]);

test('shows a loading state, then loads the four final-campaign files', async () => {
  const x = explorer();
  assert.match(x.el('status').innerHTML, /Loading final-campaign results/);
  assert.equal(await x.run('ready'), true);
  assert.deepEqual(x.requested.sort(), ['conditions.csv', 'predictions.csv', 'table1_dataset_validation.csv',
    'table3_rq2_calibration.csv'].map(f => path.relative(repo, path.join(results, f))));
  assert.equal(x.el('status').innerHTML, '');
  assert.equal(x.el('controls').hidden, false);
  assert.equal(x.read('S.preds.length'), 5568);
});

test('default stylus view plots real predictions against the archived score', async () => {
  const x = explorer(); await x.run('ready');
  const sel = x.read('S.sel');
  assert.deepEqual([sel.outcome, sel.dataset, sel.model, sel.n_anchors, sel.prompt_version, sel.representation],
    ['timing', 'mackenzie', 'anthropic/claude-opus-5.5', '3', 'v1', 'text']);
  const v = x.read('compute(cascade().rows)');
  assert.equal(v.held.length, 13); assert.equal(v.anchors.length, 3); assert.equal(v.calls, 3);
  close(v.primary, v.archivedPrimary, 'primary MAE');
  close(v.sameMAE, v.archivedSameMAE, 'same-anchor MAE');
  const plot = x.el('plot').innerHTML;
  assert.equal((plot.match(/fill="var\(--blue\)"/g) || []).length, 13, 'one prediction mark per held-out condition');
  assert.match(plot, /stroke="var\(--orange\)"/); assert.match(plot, /stroke-dasharray/);
  assert.match(x.el('table').innerHTML, /A16W2[\s\S]*Anchor/);
  assert.doesNotMatch(html, /No model runs yet/);
});

test('every archived calibration row is reproduced from predictions.csv', async () => {
  const x = explorer(); await x.run('ready');
  const rows = csv('table3_rq2_calibration.csv');
  assert.equal(rows.length, 288);
  for (const r of rows) {
    x.run(`S.sel = ${JSON.stringify({ outcome: 'timing', dataset: r.dataset, model: r.model,
      n_anchors: r.n_anchors, prompt_version: r.prompt_version, representation: r.representation })}`);
    const v = x.read('render()');
    const sel = x.read('S.sel'), tag = `${r.dataset}/${r.model}/k${r.n_anchors}/${r.prompt_version}`;
    assert.equal(sel.dataset + sel.model + sel.n_anchors + sel.prompt_version, r.dataset + r.model + r.n_anchors + r.prompt_version, tag);
    assert.equal(v.held.length, Number(r.n_conditions), tag);
    close(v.primary, Number(r.primary_mae), `${tag} primary`);
    if (Number(r.n_anchors) >= 3) {
      close(v.sameMAE, Number(r.same_anchor_fits_mae), `${tag} same-anchor`);
      assert.match(x.el('plot').innerHTML, /var\(--orange\)/, tag);
    } else {
      assert.ok(!v.sa, `${tag} must not show same-anchor Fitts`);
      assert.doesNotMatch(x.el('plot').innerHTML, /var\(--orange\)/, tag);
      assert.match(x.el('notes').innerHTML, /No same-anchor Fitts baseline/, tag);
    }
  }
});

test('collected variants stay separate and keep their own measurements', async () => {
  const x = explorer(); await x.run('ready');
  assert.deepEqual(x.read('cascade().options.dataset'), ['mackenzie', 'pdd', 'collected_phone_including',
    'collected_phone_excluding', 'collected_trackpad_including', 'collected_trackpad_excluding']);
  const truth = d => { x.run(`choose("dataset", "${d}")`); x.run('choose("n_anchors", "0")');
    return Object.fromEntries(x.read('compute(cascade().rows).held').map(p => [p.id, p.truth])); };
  assert.deepEqual(truth('collected_phone_including'), truth('collected_phone_excluding'));
  assert.notDeepEqual(truth('collected_trackpad_including'), truth('collected_trackpad_excluding'));
  for (const c of csv('conditions.csv').filter(c => c.dataset === 'collected_trackpad_excluding'))
    close(truth('collected_trackpad_excluding')[c.cond_id], Number(c.time_ms), c.cond_id);
  x.run('choose("n_anchors", "5")');
  assert.equal(x.read('compute(cascade().rows).held.length'), 1);
  assert.match(x.el('notes').innerHTML, /One held-out condition/);
});

test('representation controls reproduce RQ3 and invalid combinations fall back', async () => {
  const x = explorer(); await x.run('ready');
  x.run('choose("dataset", "pdd")'); x.run('choose("model", "openai/gpt-6.1-sol")'); x.run('choose("n_anchors", "0")');
  assert.deepEqual(x.read('cascade().options.prompt_version'), ['v1', 'v2', 'rq3-v1']);
  x.run('choose("prompt_version", "rq3-v1")');
  assert.deepEqual(x.read('cascade().options.representation'), ['structured', 'natural_language', 'rendered_interface']);
  const table5 = csv('table5_rq3_representation.csv');
  for (const rep of ['structured', 'natural_language', 'rendered_interface']) {
    const v = x.read(`choose("representation", "${rep}")`);
    assert.equal(v.held.length, 8);
    close(v.primary, table5.reduce((s, r) => s + Number(r[`${rep}_abs_error_ms`]), 0) / table5.length, rep);
  }
  // Switching to a model with no RQ3 calls must not leave an empty or mixed slice.
  x.run('choose("model", "anthropic/claude-opus-5.5")');
  const sel = x.read('S.sel');
  assert.equal(sel.prompt_version, 'v1'); assert.equal(sel.representation, 'text');
  // Clicking through the real delegated handler changes the view.
  x.el('controls').handlers.click({ target: { closest: () => ({ dataset: { key: 'n_anchors', value: '3' },
    getAttribute: () => 'false' }) } });
  assert.equal(x.read('S.sel.n_anchors'), '3');
  x.el('controls').handlers.change({ target: { dataset: { key: 'dataset' }, value: 'mackenzie' } });
  assert.equal(x.read('S.sel.dataset'), 'mackenzie');
});

test('every reachable combination is non-empty and never mixes outcomes', async () => {
  const x = explorer(); await x.run('ready');
  let combos = 0;
  const walk = (outcome, depth) => {
    const keys = ['dataset', 'model', 'n_anchors', 'prompt_version', 'representation'];
    if (depth === keys.length) {
      const rows = x.read('cascade().rows');
      assert.ok(rows.length > 0);
      assert.equal(new Set(rows.map(r => `${r.task}|${r.representation === 'offgrid'}`)).size, 1);
      assert.equal(new Set(rows.map(r => r.cond_id + '|' + r.repeat)).size, rows.length, 'one row per condition per call');
      combos++; return;
    }
    for (const value of x.read(`cascade().options.${keys[depth]}`)) {
      x.run(`S.sel.${keys[depth]} = ${JSON.stringify(value)}`); walk(outcome, depth + 1);
    }
  };
  for (const outcome of ['timing', 'error', 'offgrid']) { x.run(`S.sel = {outcome: "${outcome}"}`); walk(outcome, 0); }
  assert.equal(combos, 288 + 3 + 2 + 12);
});

test('error rates and off-grid proxies are scored in their own modes', async () => {
  const x = explorer(); await x.run('ready');
  let v = x.read('choose("outcome", "error")');
  assert.deepEqual(x.read('cascade().options.dataset'), ['mackenzie']);
  assert.deepEqual(x.read('cascade().options.model'), ['openai/gpt-6.1-sol']);
  assert.equal(v.unit, '%'); assert.ok(!v.ref && !v.sa, 'no timing baselines on error rates');
  const t6 = csv('table6_error_rate.csv').filter(r => r.prompt_version === x.read('S.sel.prompt_version'));
  close(v.primary, t6.reduce((s, r) => s + Number(r.llm_abs_error_pct), 0) / t6.length, 'error MAE');
  assert.match(x.el('notes').innerHTML, /separate outcome/);

  v = x.read('choose("outcome", "offgrid")');
  assert.deepEqual(x.read('cascade().options.dataset'), ['mackenzie', 'pdd']);
  assert.equal(v.held.length, 12); assert.equal(v.anchors.length, 0); assert.ok(!v.ref && !v.sa, 'no timing baselines on proxies');
  assert.match(x.el('table').innerHTML, /Fit proxy/); assert.match(x.el('notes').innerHTML, /Not human measurements/);
  const score = csv('table_optional_offgrid_scores.csv').find(r => r.dataset === 'mackenzie' && r.model === x.read('S.sel.model'));
  close(v.primary, Number(score.primary_mae), 'off-grid MAE');
  x.run('choose("outcome", "timing")');
  assert.ok(x.read('cascade().rows').every(r => r.representation !== 'offgrid' && r.task === 'time'));
});

test('a missing file shows which file and how to serve the page', async () => {
  const x = explorer({ missing: ['predictions.csv'] });
  assert.equal(await x.run('ready'), false);
  const status = x.el('status').innerHTML;
  assert.match(status, /could not be loaded/); assert.match(status, /predictions\.csv<\/code>: HTTP 404/);
  assert.match(status, /python3 -m http\.server 8000/); assert.match(status, /localhost:8000\/benchmark\/web\//);
  assert.equal(x.read('S.preds.length'), 0, 'nothing rendered from a partial load');
  assert.equal(x.el('plot').innerHTML, '');
});

(async () => {
  let n = 0;
  for (const [name, fn] of tests) { await fn(); console.log(`ok ${++n} - ${name}`); }
  console.log(`1..${n}`);
})().catch(e => { console.error(e); process.exit(1); });
