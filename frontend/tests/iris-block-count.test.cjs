const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const exportsObject = {};
vm.runInNewContext(ts.transpileModule(fs.readFileSync(path.resolve(__dirname,
  '../src/components/training/irisBlockSwap.ts'), 'utf8'), { compilerOptions: {
  module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText, { exports: exportsObject });
const source = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.resolve(__dirname,
  '../src/components/training/TrainingConfig.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const fixtures = process.env.SUSHIUI_IRIS_BLOCKS_JSON ? JSON.parse(fs.readFileSync(process.env.SUSHIUI_IRIS_BLOCKS_JSON, 'utf8'))
  : [{ modelPath: 'iris.safetensors', expected: 7, info: { architecture: 'iris_3b', streams: [{ name: 'main', block_count: 4 }, { name: 'pixel', block_count: 3 }] } }];
function find(predicate) {
  let found;
  function visit(node) { if (predicate(node)) { assert.equal(found, undefined); found = node; } ts.forEachChild(node, visit); }
  visit(source); assert.ok(found); return found;
}
function opening(id) { return find(node => (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) && node.attributes.properties.some(item =>
  ts.isJsxAttribute(item) && item.name.getText(source) === 'id' && item.initializer?.text === id)); }
function evaluate(expression, scope) { return vm.runInNewContext(ts.transpileModule('(' + expression + ')',
  { compilerOptions: { target: ts.ScriptTarget.ES2020 } }).outputText, scope); }
function attribute(node, name) { return node.attributes.properties.find(item => item.name.getText(source) === name).initializer.expression.getText(source); }
const count = exportsObject.irisBlockSwapLayerCount;
const max = attribute(opening('blocks-to-swap'), 'max');
const effect = find(node => ts.isCallExpression(node) && node.expression.getText(source) === 'useEffect'
  && node.arguments[0]?.getText(source).includes('setIrisBlockCountRequest')).arguments[0].getText(source);
function job(options = {}) {
  const events = []; let resolve, reject;
  const pending = new Promise((a, b) => { resolve = a; reject = b; });
  const scope = { baseModelArch: 'iris_3b', rewiringMethodSupported: false, blockSwapUnsupported: undefined,
    baseModelPath: 'iris.safetensors', trainingMethod: 'relora', irisBlockSwapLayerCount: count, onRewiringInspected: info => events.push(['info', info]),
    setIrisBlockCountRequest: value => events.push(['status', JSON.parse(JSON.stringify(value))]),
    inspectDiTRewiring: modelPath => { events.push(['request', modelPath]); return pending; }, ...options };
  return { events, resolve, reject, cleanup: evaluate(effect, scope)() };
}
const tick = () => new Promise(resolve => setImmediate(resolve));
test('served Iris streams set the count and strict resident-layer maximum for all methods', () => {
  for (const value of fixtures) for (const method of ['full_finetune', 'lora', 'controlnet', 'relora']) {
    const actual = count({ ...value, method }, value.modelPath, method);
    assert.equal(actual, value.expected);
    assert.equal(evaluate(max, { baseModelArch: 'iris_3b', blockSwapLayerCount: actual, senseNovaBlockSwap: false }), value.expected - 1);
  }
});
test('stale path/method and missing or invalid stream declarations produce no guessed Iris maximum', () => {
  const value = fixtures[0]; const entry = { ...value, method: 'lora' };
  assert.equal(count(entry, 'different.safetensors', 'lora'), null);
  assert.equal(count(entry, value.modelPath, 'controlnet'), null);
  assert.equal(count(null, value.modelPath, 'lora'), null);
  for (const streams of [[], [{ name: 'pixel', block_count: 3 }], [{ name: 'main', block_count: 0 }],
    [{ name: 'main', block_count: 1.5 }], [{ name: 'main', block_count: 4 }, { name: 'main', block_count: 4 }],
    [{ name: 'unknown', block_count: 4 }]]) {
    assert.equal(count({ ...entry, info: { ...value.info, streams } }, value.modelPath, 'lora'), null);
  }
  assert.equal(evaluate(max, { baseModelArch: 'iris_3b', blockSwapLayerCount: null, senseNovaBlockSwap: false }), undefined);
  assert.equal(evaluate(max, { baseModelArch: 'sensenova_u15', blockSwapLayerCount: 42, senseNovaBlockSwap: true }), 41);
});
test('Iris share display does not invent percentages for unknown or invalid counts', () => {
  let parent = opening('training-block-swap-share');
  while (!(ts.isJsxExpression(parent) && ts.isBinaryExpression(parent.expression))) parent = parent.parent;
  const visible = parent.expression.left.getText(source);
  assert.equal(evaluate(visible, { baseModelArch: 'iris_3b', blocksToSwap: 3, blockSwapLayerCount: null }), false);
  assert.equal(evaluate(visible, { baseModelArch: 'iris_3b', blocksToSwap: 7, blockSwapLayerCount: 7 }), false);
  assert.equal(evaluate(visible, { baseModelArch: 'iris_3b', blocksToSwap: 3, blockSwapLayerCount: 7 }), true);
});
test('non-editor Iris inspection publishes matching path/method metadata and does not duplicate editor requests', async () => {
  const active = job(); active.resolve(fixtures[0].info); await tick();
  assert.equal(active.events.filter(item => item[0] === 'request').length, 1);
  assert.deepEqual(active.events.at(-1), ['status', { modelPath: 'iris.safetensors', method: 'relora', pending: false }]);
  for (const options of [{ rewiringMethodSupported: true }, { baseModelArch: 'anima' }, { blockSwapUnsupported: 'refused' }]) {
    assert.deepEqual(job(options).events, []);
  }
});
test('non-editor Iris inspection suppresses stale results after cancellation', async () => {
  for (const failure of [false, true]) {
    const active = job(); const before = active.events.length; active.cleanup();
    if (failure) active.reject(new Error('stale')); else active.resolve(fixtures[0].info);
    await tick(); assert.equal(active.events.length, before);
  }
});
test('non-editor Iris inspection surfaces API errors and can retry with a new request', async () => {
  const failed = job(); failed.reject({ response: { data: { detail: 'Missing model headers' } } }); await tick();
  assert.equal(failed.events.at(-1)[1].error, 'Missing model headers');
  const retry = opening('iris-block-count-retry'); let revision = 1;
  evaluate(attribute(retry, 'onClick'), { setIrisBlockCountRevision: update => { revision = update(revision); } })();
  assert.equal(revision, 2);
  assert.equal(evaluate(attribute(retry, 'disabled'), { loading: true, irisBlockCountRequest: { pending: false } }), true);
  const invalid = job(); invalid.resolve({ architecture: 'anima', streams: [] }); await tick();
  assert.match(invalid.events.at(-1)[1].error, /valid Iris block layout/);
  const recovered = job(); recovered.resolve(fixtures[0].info); await tick();
  assert.equal(recovered.events.at(-1)[1].pending, false);
  assert.equal(recovered.events.at(-1)[1].error, undefined);
});
