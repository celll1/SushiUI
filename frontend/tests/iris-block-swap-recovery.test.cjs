const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const defaults = process.env.SUSHIUI_IRIS_DEFAULTS_JSON
  ? JSON.parse(fs.readFileSync(process.env.SUSHIUI_IRIS_DEFAULTS_JSON, 'utf8')) : { block_swap_h2d_only: false };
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
function attribute(name) {
  return button.attributes.properties.find(item => item.name.getText(source) === name).initializer.expression.getText(source);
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
