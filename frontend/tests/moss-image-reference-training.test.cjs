const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const source = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.join(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
let handler;
function walk(node) {
  if (ts.isJsxSelfClosingElement(node) && node.tagName.getText(source) === 'input') {
    const attributes = node.attributes.properties;
    const id = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'id');
    if (id?.initializer?.text === 'use-reference-images') {
      const event = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'onChange');
      handler = event.initializer.expression.getText(source);
    }
  }
  ts.forEachChild(node, walk);
}
walk(source);
assert.ok(handler);
for (const [name, moss, enabled, expected] of [
  ['MOSS activation selects live encoding atomically', true, true, 'onthefly_gpu'],
  ['MOSS deactivation preserves the selected encoding mode', true, false, 'swap_onthefly'],
  ['Other architectures retain their selected encoding mode', false, true, 'swap_onthefly'],
  ['Other architectures can disable references without changing encoding', false, false, 'swap_onthefly'],
]) {
  test(name, () => {
    let state = { text_encoding_mode: 'swap_onthefly', use_reference_images: !enabled, learning_rate: 0.0003 };
    let writes = 0;
    const context = { isMossImageModel: moss, setParams(update) { writes++; state = update(state); } };
    const code = ts.transpileModule(`const onChange = ${handler}; onChange({ target: { checked: ${enabled} } });`, { compilerOptions: { target: ts.ScriptTarget.ES2021 } }).outputText;
    vm.runInNewContext(code, context);
    assert.equal(writes, 1);
    assert.equal(state.use_reference_images, enabled);
    assert.equal(state.text_encoding_mode, expected);
    assert.equal(state.learning_rate, 0.0003);
  });
}
