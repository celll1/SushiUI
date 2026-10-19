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
const defaults={remove:[],insert:[{before:4,donor:3,count:1}],prompts:['cat','dog'],holdout_prompts:1,precision:'fp32'};
const idle={state:'idle'};
const queued={state:'queued',job_id:'a'.repeat(32),model_path:'C:/base'};
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}};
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
  const previews = [], used = [];
  const api = { getDepthConversionSchema: async () => ({architectures:['moss_image'],defaults}), getDepthConversionStatus: async () => idle,
    previewDepthConversion: async body => { previews.push(plain(body)); return {architecture:'moss_image',source_count:4,target_count:5,removed:[]}; },
    startDepthConversion: async body => { starts.push(plain(body)); return queued; },
    cancelDepthConversion: async id => { cancels.push(id); return {...queued,state:'cancelling'}; }, ...overrides };
  const componentSource = fs.readFileSync(path.join(root, 'src/components/training/DepthConversionPanel.tsx'), 'utf8');
  const component = compile(componentSource, name => {
    if (name === 'react') return react;
    if (name === 'react/jsx-runtime') return { jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) };
    if (name === '@/utils/api') return api;
    if (name === '@/utils/mossNativeIO') return helper;
    if (name === '../common/NumberInput') return { __esModule: true, default: 'NumberInput' };
    throw new Error('Unexpected component import: ' + name);
  }, { setTimeout: fn => { const key = ++timerId; timers.set(key, fn); return key; }, clearTimeout: key => timers.delete(key) }).default;
  props = { modelPath:'C:/base',architecture:'moss_image',onUse:value=>used.push(value), ...initialProps };
  function render() { let count = 0; do { if (++count > 30) throw new Error('render loop'); index = 0; dirty = false; view = component(props); for (const effect of effects.splice(0)) effect(); } while (dirty); return view; }
  function nodes(node, output = []) { if (!node || typeof node !== 'object') return output; if (Array.isArray(node)) { node.forEach(child => nodes(child, output)); return output; } output.push(node); nodes(node.props?.children, output); return output; }
  function text(node) { if (node == null || typeof node === 'boolean') return ''; if (typeof node !== 'object') return String(node); if (Array.isArray(node)) return node.map(text).join(''); return text(node.props?.children); }
  const get = predicate => { const found = nodes(view).find(predicate); assert.ok(found, 'node missing in ' + text(view)); return found; };
  render();
  return { starts, cancels, previews, used, busy, render, text: () => text(view), get,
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

test('MOSS uses served settings, previews native edits and starts a separate output',async()=>{
  const h=harness();await h.flush();assert.match(h.text(),/MOSS/);
  assert.deepEqual(JSON.parse(h.field('Depth conversion settings').props.value),defaults);
  h.button('構造を検証').props.onClick();await h.flush();assert.equal(h.previews.length,1);
  assert.deepEqual(h.previews[0],{model_path:'C:/base',remove:[],insert:defaults.insert});
  h.field('Depth conversion output name').props.onChange({target:{value:' new.safetensors '}});h.render();
  h.button('変換を開始').props.onClick();await h.flush();assert.equal(h.starts[0].output_name,'new.safetensors');assert.equal(h.starts[0].model_path,'C:/base');h.unmount();
});
test('source switch clears pending UI state and ignores the previous preview',async()=>{
  const late=deferred();const h=harness({previewDepthConversion:()=>late.promise});await h.flush();
  h.button('構造を検証').props.onClick();await h.flush();assert.equal(h.button('構造を検証').props.disabled,true);
  h.setProps({modelPath:'C:/other'});await h.flush();late.resolve({architecture:'stale',source_count:4,target_count:99,removed:[]});await h.flush();
  assert.equal(h.button('構造を検証').props.disabled,false);assert.doesNotMatch(h.text(),/stale/);h.unmount();
});
test('cancel targets the observed job identity',async()=>{
  const h=harness({getDepthConversionStatus:async()=>queued});await h.flush();h.button('キャンセル').props.onClick();await h.flush();assert.deepEqual(h.cancels,[queued.job_id]);h.unmount();
});
test('invalid JSON does not submit and reports an error',async()=>{
  const h=harness();await h.flush();h.field('Depth conversion settings').props.onChange({target:{value:'{'}});h.render();h.button('構造を検証').props.onClick();await h.flush();assert.equal(h.previews.length,0);assert.ok(h.get(n=>n.props?.role==='alert'));h.unmount();
});
test('late schema response after unmount does not write state',async()=>{
  const late=deferred();const h=harness({getDepthConversionSchema:()=>late.promise});h.unmount();late.resolve({architectures:['moss_image'],defaults});await h.flush();assert.equal(h.lateWrites,0);
});


test('MOSS source-run continuation submits all sidecars and preserves form after server refusal',async()=>{
  const h=harness({startDepthConversion:async body=>{h.starts.push(plain(body));throw {response:{data:{detail:'source EMA shadow must accompany its depth resume'}}};}});
  await h.flush();
  const options={...defaults,resume_optimizer:'C:/run/source_step_000002_optimizer.pt',resume_state:'C:/run/source_step_000002_state.json',resume_ema:'C:/run/source_step_000002_ema_state.pt'};
  h.field('Depth conversion settings').props.onChange({target:{value:JSON.stringify(options)}});h.render();
  h.field('Depth conversion output name').props.onChange({target:{value:'carried_step_000002.safetensors'}});h.render();
  h.button('変換を開始').props.onClick();await h.flush();
  assert.equal(h.starts.length,1);for(const key of ['resume_optimizer','resume_state','resume_ema'])assert.equal(h.starts[0][key],options[key]);
  assert.equal(h.starts[0].output_name,'carried_step_000002.safetensors');
  assert.deepEqual(JSON.parse(h.field('Depth conversion settings').props.value),options);
  assert.match(h.text(),/source EMA shadow/);assert.equal(h.button('変換を開始').props.disabled,false);h.unmount();
});


test('analytical controls survive JSON submission without optimizer update settings',async()=>{
  const h=harness();await h.flush();
  const settings={...defaults,remove:[1],insert:[],compensation:'linear_fold',local_updates:0,global_updates:0,
    linear_rank:16,linear_ridge:.02,linear_max_delta_norm:1.,linear_tokens_per_example:32,linear_following:false};
  h.field('Depth conversion settings').props.onChange({target:{value:JSON.stringify(settings)}});h.render();
  h.field('Depth conversion output name').props.onChange({target:{value:'folded.safetensors'}});h.render();
  h.button('変換を開始').props.onClick();await h.flush();
  assert.equal(h.starts.length,1);for(const key of Object.keys(settings))assert.deepEqual(h.starts[0][key],settings[key]);
  assert.match(h.text(),/linear_foldはAnima・Qwen2.1・Krea2・MOSS/);h.unmount();
});
