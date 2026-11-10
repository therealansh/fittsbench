const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../public/index.html'), 'utf8');

function collector(device = 'phone') {
  let time = 100;
  const listeners = {}, nodes = {};
  const context = {
    console, Uint32Array, innerWidth:800, innerHeight:900,
    crypto:{getRandomValues(values) { values[0] = 12345; return values; }},
    performance:{now:() => time}, matchMedia:() => ({matches:device === 'phone'}),
    addEventListener(name, fn) { listeners[name] = fn; },
    confirm:() => true, setTimeout:fn => fn(), location:{reload() {}},
    Blob:class { constructor(parts) { this.text = parts.join(''); } },
    URL:{createObjectURL(blob) { context.exported = JSON.parse(blob.text); return 'blob:test'; }, revokeObjectURL() {}},
  };
  function element(id) {
    if (nodes[id]) return nodes[id];
    const handlers = {};
    return nodes[id] = {
      value:id === 'calibration' ? '300' : id === 'purpose' ? html.match(/<select id="purpose"><option value="([^"]+)"/)[1] : '',
      style:{}, hidden:false, checked:false, disabled:false, attributes:{},
      clientWidth:760, clientHeight:340, parentElement:{clientWidth:760},
      classList:{toggle() {}, add() {}, remove() {}},
      addEventListener(name, fn) { handlers[name] = fn; },
      setAttribute(name, value) { this.attributes[name] = value; },
      fire(name, event) { return handlers[name](event); },
      scrollIntoView() {}, click() {}, remove() {},
      set innerHTML(value) { this.value = value.match(/value="([^"]+)"/)?.[1] || ''; },
      getBoundingClientRect() {
        if (id === 'board') return {left:0, top:0, width:this.clientWidth, height:this.clientHeight};
        const width=parseFloat(this.style.width), height=parseFloat(this.style.height);
        const cx=parseFloat(this.style.left), cy=nodes.board.clientHeight/2;
        return {left:cx-width/2, right:cx+width/2, top:cy-height/2, bottom:cy+height/2, width, height};
      },
    };
  }
  context.window = context;
  context.document = {getElementById:element, createElement:() => element('download-link'),
    body:{appendChild() {}}, hidden:false, addEventListener(name, fn) { listeners[name] = fn; }};
  vm.createContext(context);
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
  function run(source) { return vm.runInContext(source, context); }
  function read(source) { return JSON.parse(run(`JSON.stringify(${source})`)); }
  function press(side = read('state.active'), extras = {}) {
    time += 250;
    const rect = element(side).getBoundingClientRect();
    context.input = {clientX:(rect.left+rect.right)/2, clientY:(rect.top+rect.bottom)/2,
      pointerType:device === 'phone' ? 'touch' : 'mouse', isPrimary:true, button:0, preventDefault() {}, ...extras};
    run('select(input)');
  }
  function begin() {
    element('consent').checked = true; element('calibrated').checked = true;
    element('begin').fire('click');
  }
  function practice() {
    for(let i=0; i<7; i++) press();
    assert.equal(read('state.phase'), 'ready');
  }
  function recorded() {
    element('understood').checked=true; element('start-recorded').fire('click');
  }
  function complete() {
    for(let block=0; block<6; block++) for(let i=0; i<16; i++) press();
    assert.equal(read('state.phase'), 'done');
    element('download').fire('click');
    return context.exported;
  }
  return {context, listeners, element, run, read, press, begin, practice, recorded, complete,
    advance(ms) { time += ms; }};
}

if (process.argv.includes('--fixture')) {
  const c=collector(); c.element('purpose').value='pilot'; c.begin(); c.practice(); c.recorded();
  process.stdout.write(JSON.stringify(c.complete()));
} else {
  let count=0;
  function test(name, fn) { fn(); count++; console.log(`ok ${count} - ${name}`); }
  test('consent and physical calibration are required', () => {
    const c=collector(); c.element('begin').fire('click');
    assert.equal(c.read('state.phase'), 'setup');
    c.element('consent').checked=true; c.element('begin').fire('click');
    assert.equal(c.read('state.phase'), 'setup');
    c.begin(); assert.equal(c.read('state.phase'), 'practice');
  });
  test('missed and wrong-side starts neither arm the timer nor switch sides', () => {
    const c=collector(); c.begin(); c.press('right'); c.press('left', {clientX:0, clientY:0});
    assert.equal(c.read('state.lastTime'), null); assert.equal(c.read('state.active'), 'left');
    c.press(); assert.equal(c.read('state.active'), 'right'); assert.equal(c.read('state.starts.length'), 1);
  });
  test('misses advance once and remain in the recorded data', () => {
    const c=collector(); c.begin(); c.practice(); c.recorded();
    c.press(); c.press('left');
    assert.equal(c.read('state.trials.length'), 1);
    assert.equal(c.read('state.trials[0].hit'), false);
    assert.equal(c.read('state.trials[0].time_ms'), 250);
    assert.equal(c.read('state.active'), 'left');
  });
  test('secondary touches, right clicks, and the wrong device are ignored', () => {
    for (const device of ['phone','trackpad']) {
      const c=collector(device); c.begin(); c.press();
      c.press(undefined, {isPrimary:false}); c.press(undefined, {button:2});
      c.press(undefined, {pointerType:device==='phone'?'mouse':'touch'});
      assert.equal(c.read('state.measured'), 0); assert.equal(c.read('state.active'), 'right');
    }
  });
  test('practice is separate, repeatable, and must be acknowledged', () => {
    const c=collector(); c.begin(); c.practice();
    c.element('start-recorded').fire('click'); assert.equal(c.read('state.phase'), 'ready');
    c.element('repeat-practice').fire('click'); c.practice();
    assert.equal(c.read('state.practice.length'), 12); assert.equal(c.read('state.trials.length'), 0);
    c.recorded(); assert.equal(c.read('state.measured'), 0);
  });
  test('six blocks export exactly 90 ordered attempts, six recorded starts and version metadata', () => {
    const c=collector(); c.begin(); c.practice(); c.recorded(); const data=c.complete();
    assert.equal(data.schema_version,2); assert.equal(data.collector_version,'2.0.0');
    assert.equal(data.protocol_version,'alternating-attempts-v2'); assert.equal(data.collection_purpose,'study');
    assert.equal(data.complete,true); assert.equal(data.trials.length,90); assert.equal(data.practice_trials.length,6);
    assert.equal(data.block_starts.filter(s=>s.phase==='recorded').length,6);
    for (const cond of data.condition_order) {
      const rows=data.trials.filter(t=>t.cond_id===cond.cond_id);
      assert.deepEqual(rows.map(t=>t.trial_index),Array.from({length:15},(_,i)=>i+1));
      assert(rows.every(t=>t.time_ms===250 && t.hit));
    }
  });
  test('pilot remains available when explicitly selected', () => {
    const c=collector(); c.element('purpose').value='pilot'; c.begin(); c.practice(); c.recorded();
    assert.equal(c.complete().collection_purpose,'pilot');
  });
  test('long interruptions are retained and linked to the affected interval', () => {
    const c=collector(); c.begin(); c.practice(); c.recorded(); c.press();
    c.listeners.blur(); c.advance(60000); c.press();
    assert.equal(c.read('state.trials[0].time_ms'),60250);
    assert.deepEqual(c.read('state.trials[0].interruption_ids'),[0]);
    c.press(); assert.deepEqual(c.read('state.trials[1].interruption_ids'),[]);
  });
  test('geometry that cannot fit is blocked without changing calibration', () => {
    const c=collector(); c.element('board').clientWidth=300; c.begin();
    assert.equal(c.read('state.phase'),'setup'); assert.equal(c.element('calibration').value,'300');
    assert.match(c.element('setup-error').textContent,/do not fit/);
  });
  test('width changes stop the session and leave an incomplete export', () => {
    const c=collector(); c.begin(); c.practice(); c.recorded(); c.press(); c.press();
    c.context.innerWidth=600; c.listeners.resize(); c.element('download').fire('click');
    assert.equal(c.context.exported.complete,false); assert.equal(c.context.exported.trials.length,1);
    assert.equal(c.context.exported.interruptions[0].kind,'viewport_change');
  });
  test('viewport height changes are flagged without ending an otherwise unchanged task', () => {
    const c=collector(); c.begin(); c.practice(); c.context.innerHeight=850; c.listeners.resize();
    assert.equal(c.read('state.phase'),'ready'); assert.equal(c.read('state.interruptions.length'),1);
  });
  test('mobile toolbar height changes preserve setup calibration; width changes invalidate it', () => {
    const c=collector(); c.element('calibrated').checked=true;
    c.context.innerHeight=850; c.listeners.resize();
    assert.equal(c.element('calibrated').checked,true);
    c.context.innerWidth=600; c.listeners.resize();
    assert.equal(c.element('calibrated').checked,false);
  });
  test('new session IDs are created at start, and no network upload is implemented', () => {
    const c=collector(); assert.equal(c.read('state.sessionId || null'),null); c.begin();
    assert.match(c.read('state.sessionId'),/^\d{4}-/);
    assert(!/\b(fetch|XMLHttpRequest|sendBeacon|WebSocket)\s*\(/.test(html));
  });
  console.log(`${count} collector behavior checks passed.`);
}
