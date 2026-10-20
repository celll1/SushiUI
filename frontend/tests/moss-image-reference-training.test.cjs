const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const source = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.join(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
let handler;
let languageHandler;
let visionHandler;
let externalHandler;
function walk(node) {
  if (ts.isJsxSelfClosingElement(node) && node.tagName.getText(source) === 'input') {
    const attributes = node.attributes.properties;
    const id = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'id');
    if (id?.initializer?.text === 'train-vision-encoder') {
      const event = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'onChange');
      externalHandler = event.initializer.expression.getText(source);
    }
    if (id?.initializer?.text === 'train-native-vision') {
      const event = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'onChange');
      visionHandler = event.initializer.expression.getText(source);
    }
    if (id?.initializer?.text === 'train-text-encoder') {
      const event = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'onChange');
      languageHandler = event.initializer.expression.getText(source);
    }
    if (id?.initializer?.text === 'use-reference-images') {
      const event = attributes.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'onChange');
      handler = event.initializer.expression.getText(source);
    }
  }
  ts.forEachChild(node, walk);
}
walk(source);
assert.ok(handler);
for (const [name, moss, enabled, expected, initial = "swap_onthefly", text = false] of [
  ['MOSS activation preserves frozen swap encoding', true, true, 'swap_onthefly'],
  ['MOSS preserves CPU reference prefetch', true, true, 'cpu_prefetch', 'cpu_prefetch'],
  ['MOSS preserves frozen Qwen reference caches', true, true, 'pre_encoded_cache', 'pre_encoded_cache'],
  ['MOSS language updates select live encoding', true, true, 'onthefly_gpu', 'pre_encoded_cache', true],
  ['MOSS deactivation preserves the selected encoding mode', true, false, 'swap_onthefly'],
  ['Other architectures retain their selected encoding mode', false, true, 'swap_onthefly'],
  ['Other architectures can disable references without changing encoding', false, false, 'swap_onthefly'],
]) {
  test(name, () => {
    let state = { text_encoding_mode: initial, train_text_encoder: text, use_reference_images: !enabled, learning_rate: 0.0003 };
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


function disabledExpression(node) {
  const attr = node.attributes.properties.find(value => ts.isJsxAttribute(value) && value.name.getText(source) === 'disabled');
  return attr?.initializer?.expression?.getText(source) ?? 'false';
}
let select;
function findEncoding(node) {
  if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'select') {
    const value = node.openingElement.attributes.properties.find(attr => ts.isJsxAttribute(attr) && attr.name.getText(source) === 'value');
    if (value?.initializer?.expression?.getText(source) === 'textEncodingMode') select = node;
  }
  ts.forEachChild(node, findEncoding);
}
findEncoding(source);
for (const [name, moss, references, text, expected, vision = false, external = false] of [
  ['Vision updates require live encoding', true, true, false, [true, true, false, true], true],
  ['External SigLIP2 updates require live encoding', true, true, false, [true, true, false, true], false, true],
  ['Frozen MOSS references can select disk cache', true, true, false, [false, false, false, false]],
  ['Trainable MOSS Qwen requires live encoding', true, true, true, [true, true, false, true]],
  ['MOSS without references retains all encoding modes', true, false, false, [false, false, false, false]],
  ['Other architectures retain encoding choices', false, true, false, [false, false, false, false]],
]) {
  test(name, () => {
    assert.ok(select);
    const context = { isMossImageModel: moss, useReferenceImages: references, effectiveTrainTextEncoder: text, trainImageEncoder: vision, trainVisionEncoder: external, isMingImageModel: false, requiredValue: () => undefined };
    assert.equal(vm.runInNewContext(disabledExpression(select.openingElement), context), false);
    const options = select.children.filter(node => ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'option');
    assert.deepEqual(options.map(node => vm.runInNewContext(disabledExpression(node.openingElement), context)), expected);
  });
}


for (const [name, moss, references, enabled, expected] of [
  ['Qwen learning atomically leaves the reference cache', true, true, true, 'onthefly_gpu'],
  ['Disabling Qwen updates preserves encoding', true, true, false, 'pre_encoded_cache'],
  ['Nonreference Qwen toggle preserves encoding', true, false, true, 'pre_encoded_cache'],
  ['Other architecture language toggle preserves encoding', false, true, true, 'pre_encoded_cache'],
]) {
  test(name, () => {
    assert.ok(languageHandler);
    let state = { use_reference_images: references, text_encoding_mode: 'pre_encoded_cache', learning_rate: 0.0003 };
    const context = { isMossImageModel: moss, setParams(update) { state = update(state); } };
    const code = ts.transpileModule(`const onChange = ${languageHandler}; onChange({ target: { checked: ${enabled} } });`, { compilerOptions: { target: ts.ScriptTarget.ES2021 } }).outputText;
    vm.runInNewContext(code, context);
    assert.equal(state.train_text_encoder, enabled);
    assert.equal(state.text_encoding_mode, expected);
    assert.equal(state.learning_rate, 0.0003);
  });
}


for (const enabled of [true, false]) {
  test(`Native vision toggle ${enabled ? 'arms explicit live references' : 'preserves reference settings'}`, () => {
    assert.ok(visionHandler);
    let state = { use_reference_images: false, text_encoding_mode: 'cpu_prefetch', learning_rate: .0003 };
    const context = { setParams(update) { state = update(state); } };
    const code = ts.transpileModule(`const onChange = ${visionHandler}; onChange({ target: { checked: ${enabled} } });`, { compilerOptions: { target: ts.ScriptTarget.ES2021 } }).outputText;
    vm.runInNewContext(code, context);
    assert.equal(state.train_image_encoder, enabled);
    assert.equal(state.use_reference_images, enabled);
    assert.equal(state.text_encoding_mode, enabled ? 'onthefly_gpu' : 'cpu_prefetch');
    assert.equal(state.learning_rate, .0003);
  });
}

for (const trainingMethod of ['lora', 'controlnet', 'full_finetune', 'relora']) for (const isMossImageModel of [false, true]) {
  test(`Native visual controls for ${trainingMethod}, MOSS=${isMossImageModel}`, () => {
    let condition;
    function find(node) {
      if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken
          && ts.isJsxElement(node.right) && node.right.getText(source).includes('id="train-native-vision"')) condition = node.left.getText(source);
      ts.forEachChild(node, find);
    }
    find(source); assert.ok(condition);
    const context = { trainingMethod, isMossImageModel };
    vm.runInNewContext(`result = (${condition});`, context);
    assert.equal(context.result, isMossImageModel);
  });
}


for (const enabled of [false, true]) test(`External VE toggle ${enabled} preserves unrelated state`, () => {
  assert.ok(externalHandler);
  let state = { use_reference_images: false, text_encoding_mode: 'cpu_prefetch', train_image_encoder: true, gradient_routing_ve: true, learning_rate: .0003 };
  const code = ts.transpileModule(`const change = ${externalHandler}; change({ target: { checked: ${enabled} } });`, { compilerOptions: { target: ts.ScriptTarget.ES2021 } }).outputText;
  vm.runInNewContext(code, { isMossImageModel: true, setParams(update) { state = update(state); } });
  assert.equal(state.train_vision_encoder, enabled);
  assert.equal(state.use_reference_images, enabled);
  assert.equal(state.text_encoding_mode, enabled ? 'onthefly_gpu' : 'cpu_prefetch');
  assert.equal(state.train_image_encoder, !enabled);
  assert.equal(state.gradient_routing_ve, true);
  assert.equal(state.learning_rate, .0003);
});
