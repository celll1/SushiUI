const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const plain = value => JSON.parse(JSON.stringify(value));
function compile(source, requireFn = () => { throw new Error('unexpected import'); }, globals = {}) {
  const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }, reportDiagnostics: true });
  assert.equal((result.diagnostics || []).filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  const output = { exports: {} };
  vm.runInNewContext(result.outputText, { module: output, exports: output.exports, require: requireFn, ...globals });
  return output.exports;
}
const helper = compile(fs.readFileSync(path.join(root, 'src/utils/mossNativeIO.ts'), 'utf8'));
const defaults = { output_prediction: "velocity", checkpoint: null, calibration_manifest: null, ridge: null, cpu_threads: 7, optimizer_state: "fresh" };
const idle = { state: 'idle', process_live: false };
const queued = { state: 'queued', process_live: true, job_id: 'a'.repeat(32), source: 'run_step_000001.safetensors' };
const deferred = () => { let resolve, reject; const promise = new Promise((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject }; };

test('drafts use served defaults and explicit clearing preserves nullable semantics', () => {
  const custom = { output_prediction: "velocity", checkpoint: 'run_step_000002.safetensors', calibration_manifest: 'C:/plan.json', ridge: .02, cpu_threads: 9, optimizer_state: "shared" };
  const draft = helper.mossNativeIODraft(custom);
  assert.deepEqual(plain(helper.mossNativeIORequest(draft).request), custom);
  draft.manifest = ''; draft.ridge = ''; draft.checkpoint = '';
  assert.deepEqual(plain(helper.mossNativeIORequest(draft).request), { ...defaults, cpu_threads: 9, optimizer_state: "shared" });
});

for (const threads of ['', '0', '65', '1.5', 'Infinity']) test(`invalid CPU thread draft ${JSON.stringify(threads)} is not transported`, () => {
  const draft = helper.mossNativeIODraft(defaults); draft.threads = threads;
  assert.equal(helper.mossNativeIORequest(draft).request, null);
});
for (const patch of [{ ridge: '.01' }, { manifest: 'C:/plan.json' }, { manifest: 'C:/plan.json', ridge: '0' }, { manifest: 'C:/plan.json', ridge: '1.1' }, { manifest: 'C:/plan.json', ridge: '1e' }]) test(`coupled calibration validation ${JSON.stringify(patch)}`, () => {
  assert.equal(helper.mossNativeIORequest({ ...helper.mossNativeIODraft(defaults), ...patch }).request, null);
});
for (const checkpoint of ['../file', 'C:\\file', 'nested/file', 'nested\\file']) test(`checkpoint stays inside its run: ${checkpoint}`, () => {
  assert.equal(helper.mossNativeIORequest({ ...helper.mossNativeIODraft(defaults), checkpoint }).request, null);
});

test('terminal status remains busy until verified worker exit; unknown is never idle', () => {
  for (const state of ['completed', 'failed', 'cancelled']) assert.equal(helper.mossNativeIOBusy({ state, process_live: true }), true);
  assert.equal(helper.mossNativeIOBusy({ state: 'unknown', process_live: false }), true);
  assert.equal(helper.mossNativeIOBusy({ state: 'idle', process_live: null }), true);
  assert.equal(helper.mossNativeIOBusy({ state: 'completed', process_live: false }), false);
});

test('actual API client functions preserve the request and observed cancellation identity', async () => {
  const text = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  const ast = ts.createSourceFile('api.ts', text, ts.ScriptTarget.Latest, true);
  const names = new Set(['fetchMossNativeIODefaults', 'getMossNativeIOStatus', 'startMossNativeIO', 'cancelMossNativeIO']);
  const selected = ast.statements.filter(node => ts.isVariableStatement(node) && node.declarationList.declarations.some(d => ts.isIdentifier(d.name) && names.has(d.name.text))).map(node => node.getText(ast)).join('\n');
  const calls = [], api = { get: async (...args) => { calls.push(['get', ...args]); return { data: idle }; }, post: async (...args) => { calls.push(['post', ...args]); return { data: queued }; } };
  const client = compile(selected, undefined, { api });
  await client.fetchMossNativeIODefaults(); await client.getMossNativeIOStatus(7); await client.startMossNativeIO(7, defaults); await client.cancelMossNativeIO(7, queued.job_id);
  assert.deepEqual(plain(calls), [['get', '/schema/moss-native-io-defaults'], ['get', '/training/runs/7/native-io'], ['post', '/training/runs/7/native-io', defaults], ['post', '/training/runs/7/native-io/cancel', { job_id: queued.job_id }]]);
});

function harness(overrides = {}, initialProps = {}) {
  let index = 0, dirty = false, mounted = true, view, props;
  const slots = [], effects = [], timers = new Map(), busy = [], starts = [], cancels = [];
  let timerId = 0, writesAfterUnmount = 0;
  const same = (a, b) => a && b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
  const react = {
    useState(initial) { const key = index++; const entry = slots[key] || (slots[key] = { kind: 'state', value: initial }); return [entry.value, value => { if (!mounted) { writesAfterUnmount++; return; } const next = typeof value === 'function' ? value(entry.value) : value; if (!Object.is(next, entry.value)) { entry.value = next; dirty = true; } }]; },
    useRef(initial) { const key = index++; return (slots[key] || (slots[key] = { kind: 'ref', value: { current: initial } })).value; },
    useCallback(fn, dependencies) { const key = index++; let entry = slots[key]; if (!entry || !same(entry.dependencies, dependencies)) entry = slots[key] = { kind: 'callback', value: fn, dependencies }; return entry.value; },
    useEffect(fn, dependencies) { const key = index++; let entry = slots[key]; if (!entry) entry = slots[key] = { kind: 'effect' }; if (!same(entry.dependencies, dependencies)) { entry.dependencies = dependencies; entry.fn = fn; effects.push(() => { if (entry.cleanup) entry.cleanup(); entry.cleanup = fn(); }); } },
  };
  const api = { fetchMossNativeIODefaults: async () => defaults, getMossNativeIOStatus: async () => idle,
    startMossNativeIO: async (id, request) => { starts.push([id, plain(request)]); return queued; },
    cancelMossNativeIO: async (id, jobId) => { cancels.push([id, jobId]); return { ...queued, state: 'cancelling' }; }, ...overrides };
  const componentSource = fs.readFileSync(path.join(root, 'src/components/training/MossNativeIOControls.tsx'), 'utf8');
  const component = compile(componentSource, name => {
    if (name === 'react') return react;
    if (name === 'react/jsx-runtime') return { jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) };
    if (name === '@/utils/api') return api;
    if (name === '@/utils/mossNativeIO') return helper;
    if (name === '../common/NumberInput') return { __esModule: true, default: 'NumberInput' };
    throw new Error('Unexpected component import: ' + name);
  }, { setInterval: fn => { const key = ++timerId; timers.set(key, fn); return key; }, clearInterval: key => timers.delete(key) }).default;
  props = { runId: 7, exportBusy: false, onBusyChange: value => busy.push(value), ...initialProps };
  function render() { let count = 0; do { if (++count > 30) throw new Error('render loop'); index = 0; dirty = false; view = component(props); for (const effect of effects.splice(0)) effect(); } while (dirty); return view; }
  function nodes(node, output = []) { if (!node || typeof node !== 'object') return output; if (Array.isArray(node)) { node.forEach(child => nodes(child, output)); return output; } output.push(node); nodes(node.props?.children, output); return output; }
  function text(node) { if (node == null || typeof node === 'boolean') return ''; if (typeof node !== 'object') return String(node); if (Array.isArray(node)) return node.map(text).join(''); return text(node.props?.children); }
  const get = predicate => { const found = nodes(view).find(predicate); assert.ok(found, 'node missing in ' + text(view)); return found; };
  render();
  return { starts, cancels, busy, render, text: () => text(view), get,
    button: value => get(node => node.type === 'button' && text(node).includes(value)),
    field: value => get(node => node.props?.['aria-label'] === value || node.props?.label === value),
    async flush() { for (let i = 0; i < 12; i++) { await Promise.resolve(); if (dirty && mounted) render(); } },
    tick() { for (const fn of [...timers.values()]) fn(); },
    setProps(patch) { props = { ...props, ...patch }; render(); },
    replay() { for (const slot of slots) if (slot.kind === 'effect') { slot.cleanup?.(); slot.cleanup = undefined; slot.dependencies = undefined; } render(); },
    unmount() { mounted = false; for (const slot of slots) if (slot.kind === 'effect') slot.cleanup?.(); },
    get timers() { return timers.size; }, get lateWrites() { return writesAfterUnmount; },
  };
}

test('late polling cannot replace a queued action; completion waits for process exit', async () => {
  const old = deferred(); let reads = 0;
  const h = harness({ getMossNativeIOStatus: () => ++reads === 1 ? idle : reads === 2 ? old.promise : { ...queued, state: 'completed', process_live: reads === 3, path: 'C:/model.safetensors' } });
  await h.flush(); assert.equal(h.field('Native IO CPU threads').props.value, 7);
  h.tick(); h.button('Create IO').props.onClick(); await h.flush();
  assert.equal(h.starts.length, 1); old.resolve(idle); await h.flush();
  assert.equal(h.button('Create IO').props.disabled, true); assert.match(h.text(), /queued/);
  h.tick(); await h.flush(); assert.equal(h.button('Create IO').props.disabled, true); assert.equal(h.busy.at(-1), true);
  h.tick(); await h.flush(); assert.equal(h.button('Create IO').props.disabled, false); assert.equal(h.busy.at(-1), false); h.unmount();
});

test('cancel uses the observed job ID and is disabled before a job is observed', async () => {
  const initial = deferred(); const h = harness({ getMossNativeIOStatus: () => initial.promise });
  await h.flush(); assert.equal(h.button('Create IO').props.disabled, true); assert.equal(h.button('Cancel migration').props.disabled, true);
  initial.resolve(queued); await h.flush(); h.button('Cancel migration').props.onClick(); await h.flush();
  assert.deepEqual(h.cancels, [[7, queued.job_id]]); assert.match(h.text(), /cancelling/); h.unmount();
});

test('nullable ridge keeps partial exponents; central choice clears both fitting fields', async () => {
  const h = harness(); await h.flush();
  h.field('Native IO manifest').props.onChange({ target: { value: 'C:/plan.json' } }); h.render();
  h.field('Native IO calibration ridge').props.onChange({ target: { value: '1e' } }); h.render();
  assert.equal(h.field('Native IO calibration ridge').props.value, '1e'); assert.equal(h.button('Create IO').props.disabled, true);
  h.field('Native IO calibration ridge').props.onChange({ target: { value: '1e-3' } }); h.render();
  h.button('Use central seed').props.onClick(); h.render(); h.button('Create IO').props.onClick(); await h.flush();
  assert.deepEqual(h.starts[0], [7, defaults]); h.unmount();
});

test('StrictMode effect replay cannot reset a newer edited default', async () => {
  const first = deferred(), second = deferred(); let calls = 0;
  const h = harness({ fetchMossNativeIODefaults: () => ++calls === 1 ? first.promise : second.promise });
  h.replay(); second.resolve(defaults); await h.flush();
  h.field('Native IO CPU threads').props.onCommit(9); h.render();
  first.resolve({ ...defaults, cpu_threads: 1 }); await h.flush();
  assert.equal(h.field('Native IO CPU threads').props.value, 9); h.unmount();
});

test('run changes and unmount ignore old responses and stop polling', async () => {
  const old = deferred(), pending = deferred();
  const h = harness({ getMossNativeIOStatus: id => id === 7 ? old.promise : { ...idle, state: 'completed', path: 'new-model' } });
  h.setProps({ runId: 8 }); await h.flush(); old.resolve(queued); await h.flush();
  assert.match(h.text(), /new-model/); assert.doesNotMatch(h.text(), /queued/); assert.equal(h.busy.at(-1), false);
  h.unmount(); assert.equal(h.timers, 0);
  const late = harness({ fetchMossNativeIODefaults: () => pending.promise }); late.unmount(); pending.resolve(defaults); await late.flush();
  assert.equal(late.lateWrites, 0); assert.equal(late.timers, 0);
});

test('uncertain POST outcome stays locked until status recovery', async () => {
  const recovered = deferred(); let reads = 0;
  const h = harness({ getMossNativeIOStatus: () => ++reads === 1 ? idle : recovered.promise,
    startMossNativeIO: async () => { throw new Error('network result unknown'); } });
  await h.flush(); h.button('Create IO').props.onClick(); await h.flush();
  assert.match(h.text(), /unknown/); assert.equal(h.button('Create IO').props.disabled, true);
  recovered.resolve({ ...queued, state: 'completed', process_live: false, path: 'recovered-model' }); await h.flush();
  assert.match(h.text(), /recovered-model/); assert.equal(h.button('Create IO').props.disabled, false); h.unmount();
});

test('an inference export disables migration; monitor keys runs and locks destructive controls', async () => {
  const h = harness({}, { exportBusy: true }); await h.flush(); assert.equal(h.button('Create IO').props.disabled, true); h.unmount();
  const monitor = fs.readFileSync(path.join(root, 'src/components/training/TrainingMonitor.tsx'), 'utf8');
  assert.match(monitor, /MossNativeIOControls key=\{currentRun.id\}/);
  assert.match(monitor, /disabled=\{isStarting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/); assert.match(monitor, /disabled=\{isDeleting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/);
  assert.match(monitor, /disabled=\{materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy \|\| isExporting/);
});


test('structured migration explains preserved weights and fresh optimizer boundary',()=>{
 const source=fs.readFileSync(path.join(root,'src/components/training/MossNativeIOControls.tsx'),'utf8');
 assert.ok(source.includes('Saved residual/hybrid U-Net and compatible local refiner weights are preserved'));
 assert.ok(source.includes('Native-grid Parent IO is folded'));
 assert.ok(source.includes('target-channel Parent fine features are retained'));
 assert.ok(source.includes('remaining spatial/noise corrections are discarded'));
 assert.ok(source.includes('Preserve-N/D hidden grids are supported'));
 assert.ok(source.includes('Reversible source-grid transport remains unavailable'));
 assert.ok(source.includes('phase-aware output'));
 assert.ok(source.includes('fresh optimizer'));
 assert.equal(source.includes('Convert a flat legacy'),false);
});


test('shared moment selection survives drafts and refuses unknown policies',()=>{
 const draft=helper.mossNativeIODraft({...defaults,optimizer_state:'shared'});
 assert.equal(helper.mossNativeIORequest(draft).request.optimizer_state,'shared');
 assert.equal(helper.mossNativeIORequest({...draft,optimizerState:'resume'}).request,null);
 const form=fs.readFileSync(path.join(root,'src/components/training/MossNativeIOControls.tsx'),'utf8');
 assert.ok(form.includes('change("optimizerState",e.target.value)'));
 assert.ok(form.includes('status?.optimizer_seed_path'));
});


test('clean prediction requires explicit calibration and accepts optional shared moments', () => {
 const draft=helper.mossNativeIODraft({...defaults,output_prediction:'sample'});
 assert.equal(helper.mossNativeIORequest(draft).request,null);
 const fitted={...draft,manifest:'C:/plan.json',ridge:'.01'};
 assert.equal(helper.mossNativeIORequest(fitted).request.output_prediction,'sample');
 assert.equal(helper.mossNativeIORequest({...fitted,optimizerState:'shared'}).request.optimizer_state,'shared');
 assert.equal(helper.mossNativeIORequest({...fitted,outputPrediction:'epsilon'}).request,null);
 const form=fs.readFileSync(path.join(root,'src/components/training/MossNativeIOControls.tsx'),'utf8');
 assert.ok(form.includes('change("outputPrediction",e.target.value)'));
 assert.ok(form.includes('disabled={draft.outputPrediction === "sample"}'));
});


test('actual clean shared-moment form preserves calibration and transports both choices', async () => {
 const h=harness();await h.flush();
 h.get(node=>node.type==='select'&&node.props.value==='velocity').props.onChange({target:{value:'sample'}});h.render();
 h.get(node=>node.type==='select'&&node.props.value==='fresh').props.onChange({target:{value:'shared'}});h.render();
 h.field('Native IO manifest').props.onChange({target:{value:'C:/plan.json'}});h.render();
 h.field('Native IO calibration ridge').props.onChange({target:{value:'.01'}});h.render();
 assert.equal(h.button('Use central seed only').props.disabled,true);
 assert.equal(h.button('Create IO').props.disabled,false);h.button('Create IO').props.onClick();await h.flush();
 assert.equal(h.starts.length,1);assert.deepEqual(h.starts[0],[7,{...defaults,output_prediction:'sample',
   optimizer_state:'shared',calibration_manifest:'C:/plan.json',ridge:.01}]);h.unmount();
});
