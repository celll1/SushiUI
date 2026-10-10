const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const compile = text => {
  const result = ts.transpileModule(text, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }, reportDiagnostics: true });
  assert.deepEqual(result.diagnostics, []); return result.outputText;
};
function initializer(file, name) {
  const text = fs.readFileSync(path.resolve(__dirname, file), 'utf8');
  const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith('tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  let found; function visit(node) { if (ts.isVariableDeclaration(node) && node.name.getText(source) === name) found = node.initializer; ts.forEachChild(node, visit); }
  visit(source); assert.ok(found); return found.getText(source);
}
const preview = initializer('../src/components/common/ControlNetSelector.tsx', 'preprocessImage');
const apiPreview = initializer('../src/utils/api.ts', 'preprocessControlNetImage');
function deferred() { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }
function harness(overrides = {}) {
  const pending = deferred(), updates = [], previews = new Map(), errors = new Map(), busy = new Map(), requests = [];
  const cn = { model_path: 'native', enable_preprocessor: true, preprocessor: 'blur', preprocessor_params: { blur_strength: 6 } };
  const setter = map => action => { const next = typeof action === 'function' ? action(map) : action; map.clear(); for (const [key, value] of next) map.set(key, value); };
  const scope = { latestValueRef: { current: [cn] }, mountedRef: { current: true },
    sourcePreviewRef: { current: 'source' }, imagePreviewsRef: { current: new Map([[0, 'condition']]) }, previewRevisionRef: { current: new Map() },
    processorOptions: cn => ({ down_sampling_rate: 3, blur_strength: 2, ...cn.preprocessor_params }),
    notifyChange: value => { scope.latestValueRef.current = value; updates.push(value); },
    invalidatePreview: index => { scope.previewRevisionRef.current.set(index, (scope.previewRevisionRef.current.get(index) || 0) + 1); previews.delete(index); errors.delete(index); busy.set(index, false); },
    setPreprocessedPreviews: setter(previews), setPreprocessorErrors: setter(errors), setIsPreprocessing: setter(busy),
    fetch: async source => { requests.push(source); return { ok: true, blob: async () => source }; }, irisNativeConditioning: true,
    preprocessControlNetImage: (...args) => { requests.push(args); return pending.promise; }, ...overrides };
  vm.runInNewContext(compile('const run = ' + preview + '; exports.run = run;'), { ...scope, exports: scope });
  return { scope, pending, previews, errors, busy, requests, updates, run: scope.run };
}
const tick = () => new Promise(resolve => setImmediate(resolve));
test('preview uses saved snake-case parameters and native source reuse', async () => {
  const h = harness(); h.scope.latestValueRef.current[0].use_input_image = true;
  const running = h.run(0); await tick();
  assert.equal(h.requests[0], 'source'); assert.equal(h.requests[1][2].blur_strength, 6); assert.equal(h.requests[1][3], true);
  h.pending.resolve({ preprocessed_image: 'processed' }); await running;
  assert.equal(h.previews.get(0), 'processed'); assert.equal(h.busy.get(0), false);
});
test('preview saves schema UI options for restored entries before sending', async () => {
  const h = harness(); delete h.scope.latestValueRef.current[0].preprocessor_params;
  const running = h.run(0); await tick(); assert.equal(h.updates[0][0].preprocessor_params.blur_strength, 2);
  h.pending.resolve({ preprocessed_image: 'processed' }); await running;
});
for (const reason of ['model', 'options', 'source', 'remove', 'unmount']) test('late preview cannot overwrite after ' + reason, async () => {
  const h = harness(); h.scope.latestValueRef.current[0].use_input_image = true;
  const running = h.run(0); await tick();
  if (reason === 'model') h.scope.latestValueRef.current[0] = { ...h.scope.latestValueRef.current[0], model_path: 'new' };
  if (reason === 'options') h.scope.latestValueRef.current[0].preprocessor_params.blur_strength = 9;
  if (reason === 'source') h.scope.sourcePreviewRef.current = 'new-source';
  if (reason === 'remove') h.scope.invalidatePreview(0);
  if (reason === 'unmount') h.scope.mountedRef.current = false;
  h.pending.resolve({ preprocessed_image: 'stale' }); await running; assert.equal(h.previews.size, 0);
});
test('current preview failure displays an error and clears busy state', async () => {
  const h = harness(); const running = h.run(0); await tick(); h.pending.reject(new Error('detector unavailable')); await running;
  assert.match(h.errors.get(0), /detector unavailable/); assert.equal(h.busy.get(0), false);
});
test('actual API transport sends only supplied options, nullable blur is omitted', async () => {
  const sent = []; class Form { append(...args) { sent.push(args); } }
  const scope = { exports: {}, FormData: Form, api: { post: async (url, form) => ({ data: { url } }) } };
  vm.runInNewContext(compile('const run = ' + apiPreview + '; exports.run = run;'), scope);
  await scope.exports.run('image', 'blur', { blur_strength: null, kernel_size: 5, sharpness: 1.7 }, true);
  assert.deepEqual(sent, [['image', 'image'], ['preprocessor', 'blur'], ['kernel_size', '5'], ['sharpness', '1.7'], ['native_iris', 'true']]);
  sent.length = 0; await scope.exports.run('image', 'canny');
  assert.deepEqual(sent, [['image', 'image'], ['preprocessor', 'canny']]);
});

const optionsHelper = initializer('../src/components/common/ControlNetSelector.tsx', 'processorOptions');
test('saved partial parameters use API defaults while new entries use UI defaults', () => {
  const scope = { exports: {}, generationDefaults: { controlnet_preprocessor: { blur_strength: null, kernel_size: 15 },
    controlnet_preprocessor_ui: { blur_strength: 1.5, kernel_size: 15 } } };
  vm.runInNewContext(compile('const run = ' + optionsHelper + '; exports.run = run;'), scope);
  assert.equal(scope.exports.run({}).blur_strength, 1.5);
  assert.equal(scope.exports.run({ preprocessor_params: { kernel_size: 5 } }).blur_strength, null);
  assert.equal(scope.exports.run({ preprocessor_params: { kernel_size: 5 } }).kernel_size, 5);
});
