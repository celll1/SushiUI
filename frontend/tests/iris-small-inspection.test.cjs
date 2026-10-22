const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const info = process.env.SUSHIUI_SMALL_IRIS_JSON ? JSON.parse(fs.readFileSync(process.env.SUSHIUI_SMALL_IRIS_JSON, 'utf8'))
  : { architecture: 'iris_3b', streams: [{ name: 'main', block_count: 2 }], initial_spec: null };
const source = ts.createSourceFile('DiTRewiringEditor.tsx', fs.readFileSync(path.resolve(__dirname,
  '../src/components/training/DiTRewiringEditor.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
function find(predicate) {
  let found; function visit(node) { if (predicate(node)) { assert.equal(found, undefined); found = node; } ts.forEachChild(node, visit); }
  visit(source); assert.ok(found); return found;
}
function callback(name) { return find(node => ts.isVariableDeclaration(node) && node.name.getText(source) === name).initializer.getText(source); }
function evaluate(expression, scope) { return vm.runInNewContext(ts.transpileModule('(' + expression + ')',
  { compilerOptions: { target: ts.ScriptTarget.ES2020 } }).outputText, scope); }
const noTemplate = { ...info, initial_spec: null };
test('native-only inspection leaves custom layout and interval builders empty', () => {
  const scope = { info: noTemplate, stream: info.streams[0], current: { regions: [], streams: info.streams } };
  assert.equal(evaluate(callback('customLayout'), scope)(), null);
  assert.equal(evaluate(callback('freeInterval'), scope)(null), null);
});
test('native-only inspection cannot add a region or rewrite the restored recipe', () => {
  const events = []; const scope = { info: noTemplate, stream: info.streams[0], current: null, editable: true,
    onChange: (...value) => events.push(value), setSelected: value => events.push(value) };
  evaluate(callback('addRegion'), scope)(null); assert.deepEqual(events, []);
});
test('configure selection is disabled without a template and supported responses retain builders', () => {
  const option = find(node => ts.isJsxOpeningElement(node) && node.tagName.getText(source) === 'option'
    && node.attributes.properties.some(item => item.name.getText(source) === 'disabled'
      && item.initializer?.expression?.getText(source).includes('initial_spec')));
  const expression = option.attributes.properties.find(item => item.name.getText(source) === 'disabled').initializer.expression.getText(source);
  assert.equal(evaluate(expression, { info: noTemplate }), true);
  if (info.initial_spec) {
    assert.equal(evaluate(expression, { info }), false);
    const result = evaluate(callback('customLayout'), { info, stream: info.streams[0] })();
    assert.equal(result.regions[0].start_block, info.initial_spec.regions[0].start_block);
    assert.ok(result.regions[0].end_block > result.regions[0].start_block);
  }
});
test('configured native-only recipes receive an actionable message while inherit stays clear', () => {
  const effect = find(node => ts.isCallExpression(node) && node.expression.getText(source) === 'useEffect'
    && node.arguments[0]?.getText(source).includes('no configurable U-Net template')).arguments[0].getText(source);
  for (const configuring of [false, true]) {
    const errors = []; const scope = { info: noTemplate, configuring, current: null, inheritOnly: false,
      mode: configuring ? 'configure' : 'inherit', hybridEditing: false, onValidated: () => {},
      setPending: () => {}, setPlan: () => {}, setError: value => errors.push(value) };
    evaluate(effect, scope)();
    if (configuring) assert.match(errors.at(-1), /Inherit checkpoint/); else assert.equal(errors.at(-1), null);
  }
});
