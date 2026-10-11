const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const defaults = process.env.SUSHIUI_IRIS_DEFAULTS_JSON
  ? JSON.parse(fs.readFileSync(process.env.SUSHIUI_IRIS_DEFAULTS_JSON, 'utf8')) : { block_swap_h2d_only: false, num_optimizer_groups: 0, gradient_checkpointing: true, dit_partition_training_enabled: false };
const source = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.resolve(__dirname,
  '../src/components/training/TrainingConfig.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
let button;
function visit(node) {
  if (ts.isJsxOpeningElement(node) && node.attributes.properties.some(attribute =>
    ts.isJsxAttribute(attribute) && attribute.name.getText(source) === 'id'
      && attribute.initializer?.text === 'iris-block-swap-h2d-reset')) {
    assert.equal(button, undefined); button = node;
  }
  ts.forEachChild(node, visit);
}
visit(source); assert.ok(button);
function attribute(name, opening = button) {
  return opening.attributes.properties.find(item => item.name.getText(source) === name).initializer.expression.getText(source);
}
let conditional = button;
while (!(ts.isJsxExpression(conditional) && ts.isBinaryExpression(conditional.expression))) conditional = conditional.parent;
const visible = conditional.expression.left.getText(source);
function evaluate(expression, scope) {
  return vm.runInNewContext(ts.transpileModule('(' + expression + ')', {
    compilerOptions: { target: ts.ScriptTarget.ES2020 } }).outputText, scope);
}
test('Iris inherited H2D-only recovery is visible only for an active invalid recipe', () => {
  for (const isIris3BModel of [false, true]) for (const blocksToSwap of [0, 3]) for (const enabled of [false, true]) {
    assert.equal(evaluate(visible, { isIris3BModel, blocksToSwap, params: { block_swap_h2d_only: enabled } }),
      isIris3BModel && blocksToSwap > 0 && enabled);
  }
});
test('Iris inherited H2D-only recovery uses the loaded schema value', () => {
  const updates = []; const scope = { schemaTrainingDefaults: defaults, loading: false,
    updateParam: (name, value) => updates.push([name, value]) };
  assert.equal(evaluate(attribute('disabled'), scope), false);
  evaluate(attribute('onClick'), scope)();
  assert.deepEqual(updates, [['block_swap_h2d_only', defaults.block_swap_h2d_only]]);
});
test('Iris inherited H2D-only recovery waits for defaults and does not mutate a loading run', () => {
  for (const [schemaTrainingDefaults, loading] of [[null, false], [{ block_swap_h2d_only: false }, true]]) {
    const updates = []; const scope = { schemaTrainingDefaults, loading, updateParam: (...values) => updates.push(values) };
    assert.equal(evaluate(attribute('disabled'), scope), true);
    evaluate(attribute('onClick'), scope)();
    assert.deepEqual(updates, []);
  }
});

function opening(id) {
  let found;
  function find(node) {
    if (ts.isJsxOpeningElement(node) && node.attributes.properties.some(item =>
      ts.isJsxAttribute(item) && item.name.getText(source) === 'id' && item.initializer?.text === id)) {
      assert.equal(found, undefined); found = node;
    }
    ts.forEachChild(node, find);
  }
  find(source); assert.ok(found, id); return found;
}
function visibility(element) {
  let parent = element;
  while (!(ts.isJsxExpression(parent) && ts.isBinaryExpression(parent.expression))) parent = parent.parent;
  return parent.expression.left.getText(source);
}
function initializer(name) {
  let found;
  function find(node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(source) === name) {
      assert.equal(found, undefined); found = node.initializer.getText(source);
    }
    ts.forEachChild(node, find);
  }
  find(source); assert.ok(found); return found;
}
function scopeFor(params, options = {}) {
  const scope = { isIris3BModel: true, blocksToSwap: 3, params, schemaTrainingDefaults: defaults, loading: false, ...options };
  for (const name of ['irisRegionTraining', 'irisGradientCheckpointing', 'numOptimizerGroups']) {
    scope[name] = evaluate(initializer(name), scope);
  }
  return scope;
}
const checkpoint = opening('iris-block-swap-checkpoint-enable');
const groups = opening('iris-region-optimizer-groups-reset');
test('Iris checkpoint recovery uses the resolved explicit or schema state', () => {
  for (const isIris3BModel of [false, true]) for (const blocksToSwap of [0, 3]) for (const enabled of [false, true, undefined]) {
    const scope = scopeFor({ gradient_checkpointing: enabled }, { isIris3BModel, blocksToSwap });
    assert.equal(evaluate(visibility(checkpoint), scope), isIris3BModel && blocksToSwap > 0
      && (enabled ?? defaults.gradient_checkpointing) === false);
  }
});
test('Iris checkpoint recovery changes only checkpointing and honors readiness guards', () => {
  for (const [schemaTrainingDefaults, loading] of [[defaults, false], [null, false], [defaults, true]]) {
    const updates = []; const params = { gradient_checkpointing: false, dit_partition_training_enabled: true, blocks_to_swap: 3 };
    const scope = scopeFor(params, { schemaTrainingDefaults, loading, updateParam: (name, value) => updates.push([name, value]) });
    const disabled = !schemaTrainingDefaults || loading;
    assert.equal(evaluate(attribute('disabled', checkpoint), scope), disabled);
    evaluate(attribute('onClick', checkpoint), scope)();
    assert.deepEqual(updates, disabled ? [] : [['gradient_checkpointing', true]]);
    assert.equal(params.gradient_checkpointing, false);
    assert.equal(params.dit_partition_training_enabled, true);
  }
});
test('Iris region group recovery recognizes canonical and legacy settings without changing full-frame groups', () => {
  for (const isIris3BModel of [false, true]) for (const enabled of [false, true]) for (const count of [0, 4, undefined]) {
    for (const field of ['dit_partition_training_enabled', 'qwen_partition_training_enabled']) {
      const scope = scopeFor({ [field]: enabled, num_optimizer_groups: count }, { isIris3BModel });
      assert.equal(evaluate(visibility(groups), scope), isIris3BModel && enabled
        && (count ?? defaults.num_optimizer_groups) > 0);
    }
  }
});
test('Iris region group recovery uses the schema default and honors readiness guards', () => {
  for (const [schemaTrainingDefaults, loading] of [[defaults, false], [null, false], [defaults, true]]) {
    const updates = []; const params = { num_optimizer_groups: 4, qwen_partition_training_enabled: true, blocks_to_swap: 3 };
    const scope = scopeFor(params, { schemaTrainingDefaults, loading, updateParam: (name, value) => updates.push([name, value]) });
    const disabled = !schemaTrainingDefaults || loading;
    assert.equal(evaluate(attribute('disabled', groups), scope), disabled);
    evaluate(attribute('onClick', groups), scope)();
    assert.deepEqual(updates, disabled ? [] : [['num_optimizer_groups', defaults.num_optimizer_groups]]);
    assert.equal(params.num_optimizer_groups, 4);
    assert.equal(params.qwen_partition_training_enabled, true);
  }
});
test('Iris region optimizer help describes conventional updates and preserves full-frame guidance', () => {
  const help = opening('iris-block-swap-optimizer-help').parent.children.find(child =>
    ts.isJsxExpression(child) && ts.isConditionalExpression(child.expression)).expression.getText(source);
  for (const field of ['dit_partition_training_enabled', 'qwen_partition_training_enabled']) {
    assert.match(evaluate(help, scopeFor({ [field]: true })), /conventional CPU-capable optimizer with zero optimizer groups/);
    const resident = evaluate(help, scopeFor({ [field]: true }, { blocksToSwap: 0 }));
    assert.match(resident, /conventional accumulated updates with zero optimizer groups/);
    assert.doesNotMatch(resident, /CPU-capable/);
  }
  assert.match(evaluate(help, scopeFor({ dit_partition_training_enabled: false })), /supported fused-backward updates/);
  assert.match(evaluate(help, scopeFor({ dit_partition_training_enabled: true }, { isIris3BModel: false })), /supported fused-backward updates/);
});
