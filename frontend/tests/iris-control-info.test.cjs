const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const source = fs.readFileSync(path.resolve(__dirname, '../src/components/common/ControlNetSelector.tsx'), 'utf8');
const form = ts.createSourceFile('ControlNetSelector.tsx', source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const component = form.statements.find(n => ts.isFunctionDeclaration(n) && n.name?.text === 'ControlNetLayerWeights');
assert.ok(component);
const compiled = ts.transpileModule(component.getText(form) + '\nexports.render = ControlNetLayerWeights;', {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX },
  reportDiagnostics: true,
});
assert.equal((compiled.diagnostics || []).length, 0);
const jsx = (type, props) => ({ type, props });
const Graph = () => {};
function nodes(tree) {
  if (!tree || typeof tree !== 'object') return [];
  if (Array.isArray(tree)) return tree.flatMap(nodes);
  return [tree, ...nodes(tree.props?.children)];
}
function text(tree) {
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree);
  if (!tree) return '';
  if (Array.isArray(tree)) return tree.map(text).join('');
  return text(tree.props?.children);
}
function harness(load, patch = {}) {
  const state = [], effects = [], pending = [], updates = [];
  let cursor = 0, dirty = true, alive = true, lateWrites = 0, tree;
  let props = { controlnetPath: 'iris.safetensors', weights: {}, disabled: false,
    modelLoaded: true, loadControlNetInfo: load, onChange: value => updates.push(JSON.parse(JSON.stringify(value))), ...patch };
  const context = { exports: {}, LayerWeightGraph: Graph,
    require: name => { assert.equal(name, 'react/jsx-runtime'); return { jsx, jsxs: jsx }; },
    useState: initial => {
      const index = cursor++;
      if (!(index in state)) state[index] = initial;
      return [state[index], value => {
        if (!alive) { lateWrites++; return; }
        const next = typeof value === 'function' ? value(state[index]) : value;
        if (!Object.is(next, state[index])) { state[index] = next; dirty = true; }
      }];
    },
    useEffect: (callback, deps) => {
      const index = cursor++, previous = effects[index];
      if (previous && deps.every((v, i) => Object.is(v, previous.deps[i]))) return;
      if (previous?.cleanup) previous.cleanup();
      const effect = { deps, cleanup: null }; effects[index] = effect;
      pending.push(() => { effect.cleanup = callback(); });
    },
  };
  vm.runInNewContext(compiled.outputText, context);
  function render(patch) {
    if (patch) { props = { ...props, ...patch }; dirty = true; }
    let loops = 0;
    while (dirty) {
      assert.ok(loops++ < 20); dirty = false; cursor = 0;
      tree = context.exports.render(props);
      while (pending.length) pending.shift()();
    }
    return tree;
  }
  async function flush() { await new Promise(resolve => setImmediate(resolve)); return render(); }
  render();
  return { render, flush, updates, get tree() { return tree; }, get lateWrites() { return lateWrites; },
    unmount() { effects.forEach(e => e?.cleanup?.()); alive = false; } };
}
const layers = ['blocks.0.attn.q_proj_x', 'pixel_blocks.75.attn.v_proj_x'];
function native(channels) {
  return { exists: true, layers, is_lllite: true, architecture: 'iris_3b', input_channels: channels, supports_layer_weights: true };
}

test('Iris RGB controls render complete native projection inputs with accessible labels', async () => {
  const calls = [], h = harness(async (path, force) => { calls.push([path, force]); return native(3); });
  assert.match(text(h.tree), /Loading/);
  await h.flush();
  assert.deepEqual(calls, [['iris.safetensors', true]]);
  assert.match(text(h.tree), /RGB image/);
  const inputs = nodes(h.tree).filter(n => n.type === 'input');
  assert.equal(inputs.length, layers.length);
  assert.deepEqual(inputs.map(n => n.props['aria-label']), layers.map(n => `${n} weight`));
  assert.ok(nodes(h.tree).some(n => n.props.title === layers[1]));
});

test('native known-mask controls expose RGBA alpha semantics and disabled state', async () => {
  const h = harness(async () => native(4), { disabled: true }); await h.flush();
  assert.match(text(h.tree), /RGBA image; alpha marks the known region/);
  assert.ok(nodes(h.tree).filter(n => n.type === 'input').every(n => n.props.disabled));
});

test('native edits preserve other weights, allow negative finite values and delete explicit defaults', async () => {
  const h = harness(async () => native(3), { weights: { [layers[1]]: .3 } }); await h.flush();
  const input = nodes(h.tree).find(n => n.type === 'input');
  input.props.onChange({ currentTarget: { value: '-.5', valueAsNumber: -.5 } });
  assert.deepEqual(h.updates, [{ [layers[0]]: -.5, [layers[1]]: .3 }]);
  h.render({ weights: h.updates[0] });
  nodes(h.tree).find(n => n.type === 'input').props.onChange({ currentTarget: { value: '', valueAsNumber: NaN } });
  assert.deepEqual(h.updates[1], { [layers[1]]: .3 });
  input.props.onChange({ currentTarget: { value: 'Infinity', valueAsNumber: Infinity } });
  assert.equal(h.updates.length, 2);
});

test('legacy SD LLLite remains without per-layer weights', async () => {
  const h = harness(async () => ({ exists: true, is_lllite: true, layers: [] })); await h.flush();
  assert.match(text(h.tree), /Layer weights are not applicable/);
  assert.equal(nodes(h.tree).filter(n => n.type === 'input' || n.type === Graph).length, 0);
});

test('legacy standard controls retain the graph and supplied weights', async () => {
  const h = harness(async () => ({ exists: true, is_lllite: false, layers: ['IN00', 'MID'] }), { weights: { IN00: .2 } });
  await h.flush(); const graph = nodes(h.tree).find(n => n.type === Graph);
  assert.ok(graph); assert.deepEqual(graph.props.layers, ['IN00', 'MID']); assert.deepEqual(graph.props.weights, { IN00: .2 });
});

test('HTTP error payload and rejected requests show explicit errors without active controls', async () => {
  for (const load of [async () => ({ exists: false, error: 'Invalid Iris header' }), async () => { throw Error('network failed'); }]) {
    const h = harness(load); await h.flush();
    assert.match(text(h.tree), /Invalid Iris header|network failed/);
    assert.equal(nodes(h.tree).filter(n => n.type === 'input' || n.type === Graph).length, 0);
  }
});

test('late native response cannot replace a newer standard model selection', async () => {
  const pending = new Map(), h = harness(path => new Promise(resolve => pending.set(path, resolve)));
  h.render({ controlnetPath: 'standard.safetensors' });
  pending.get('standard.safetensors')({ exists: true, is_lllite: false, layers: ['MID'] }); await h.flush();
  pending.get('iris.safetensors')(native(4)); await h.flush();
  assert.ok(nodes(h.tree).some(n => n.type === Graph)); assert.doesNotMatch(text(h.tree), /RGBA/);
});

test('unmounted layer reader ignores delayed responses', async () => {
  let resolve; const h = harness(() => new Promise(done => { resolve = done; }));
  h.unmount(); resolve(native(3)); await h.flush(); assert.equal(h.lateWrites, 0);
});

test('empty model selection clears controls and avoids an info request', async () => {
  const h = harness(async () => assert.fail('unexpected request'), { controlnetPath: '' }); await h.flush();
  assert.match(text(h.tree), /No layer information/); assert.equal(h.updates.length, 0);
});


test('native reset removes restored legacy keys and all explicit projection weights', async () => {
  const h = harness(async () => native(3), { weights: { IN00: .2, [layers[0]]: .8 } }); await h.flush();
  const button = nodes(h.tree).find(n => n.type === 'button'); assert.ok(button);
  button.props.onClick(); assert.deepEqual(h.updates, [{}]);
});


test('native Standard controls retain block weights and known-mask semantics', async () => {
  const h = harness(async () => ({ ...native(4), is_lllite: false, layers: ['blocks.0', 'pixel_blocks.1'] })); await h.flush();
  assert.match(text(h.tree), /RGBA image; alpha marks the known region/);
  assert.deepEqual(nodes(h.tree).filter(n => n.type === 'input').map(n => n.props['aria-label']), ['blocks.0 weight', 'pixel_blocks.1 weight']);
});


let nativeTypeExpression;
function findNativeType(node) {
  if (ts.isVariableDeclaration(node) && node.name.getText(form) === 'modelType' && node.initializer?.getText(form).includes('iris_3b')) nativeTypeExpression = node.initializer.getText(form);
  ts.forEachChild(node, findNativeType);
}
findNativeType(form); assert.ok(nativeTypeExpression);
for (const [architecture, lowrank, expected] of [['iris_3b', true, 'Iris LLLite'], ['iris_3b', false, 'Iris Standard'], [null, true, 'LLLite'], [null, false, 'Standard']]) {
  test(`model badge classifies ${expected}`, () => {
    const context = { exports: {}, info: { architecture, is_lllite: lowrank } };
    vm.runInNewContext('exports.type = ' + nativeTypeExpression, context);
    assert.equal(context.exports.type, expected);
  });
}
