const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const helperSource = fs.readFileSync(path.resolve(__dirname, '../src/utils/controlNetDefaults.ts'), 'utf8');
const transpile = text => ts.transpileModule(text, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const context = { exports: {} }; vm.runInNewContext(transpile(helperSource), context);
const create = context.exports.createControlNetItem;
const clone = value => JSON.parse(JSON.stringify(value));
const defaults = { image_base64: null, strength: .37, start_step: 123, end_step: 789,
  layer_weights: null, prompt: null, is_lllite: true, is_reference_guide: false,
  preprocessor: 'invert', enable_preprocessor: false, is_style_transfer: false };

test('control creation waits for schema defaults without inventing a fallback', () => {
  assert.equal(create(null, 'iris.safetensors'), null); assert.equal(create(undefined, 'iris.safetensors'), null);
});

test('every new entry value comes from the supplied schema response', () => {
  assert.deepEqual(clone(create(defaults, 'iris.safetensors')), {
    model_path: 'iris.safetensors', strength: .37, start_step: 123, end_step: 789,
    is_lllite: true, is_reference_guide: false, preprocessor: 'invert', enable_preprocessor: false, is_style_transfer: false,
  });
});

test('restored optional values and exact native weight names survive creation', () => {
  const supplied = { ...defaults, image_base64: 'png payload', prompt: 'stored prompt',
    layer_weights: { 'blocks.0.attn.q_proj_x': -.5 }, is_reference_guide: true, is_style_transfer: true };
  const actual = clone(create(supplied, 'stored.safetensors'));
  assert.equal(actual.image_base64, supplied.image_base64); assert.equal(actual.prompt, supplied.prompt);
  assert.deepEqual(actual.layer_weights, supplied.layer_weights); assert.equal(actual.is_reference_guide, true);
  assert.equal(actual.is_style_transfer, true);
});

test('entries own their weight maps without mutating the schema or another entry', () => {
  const supplied = { ...defaults, layer_weights: { 'native.projection': .2 } };
  const first = create(supplied, 'first'), second = create(supplied, 'second'); first.layer_weights['native.projection'] = 1.7;
  assert.equal(supplied.layer_weights['native.projection'], .2); assert.equal(second.layer_weights['native.projection'], .2);
});

const componentText = fs.readFileSync(path.resolve(__dirname, '../src/components/common/ControlNetSelector.tsx'), 'utf8');
const source = ts.createSourceFile('ControlNetSelector.tsx', componentText, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
let add;
function find(node) {
  if (ts.isVariableDeclaration(node) && node.name.getText(source) === 'addControlNet') add = node.initializer;
  ts.forEachChild(node, find);
}
find(source); assert.ok(add);
function addItem(schema, available = [{ path: 'selected.safetensors' }]) {
  const updates = [], scope = { generationDefaults: schema, availableControlNets: available,
    value: [{ model_path: 'already selected' }], createControlNetItem: create, notifyChange: value => updates.push(clone(value)) };
  vm.runInNewContext(transpile('const add = ' + add.getText(source) + '; add();'), scope);
  return updates;
}

test('actual selector add operation uses schema defaults and preserves existing entries', () => {
  assert.deepEqual(addItem({ controlnet_item: defaults }), [[
    { model_path: 'already selected' }, clone(create(defaults, 'selected.safetensors')),
  ]]);
});

test('actual selector add operation does nothing without defaults or a model candidate', () => {
  assert.deepEqual(addItem(null), []); assert.deepEqual(addItem({}), []);
  assert.deepEqual(addItem({ controlnet_item: defaults }, []), []);
});


test('new entries own processor settings from schema UI defaults', () => {
  const ui = { low_threshold: 35, high_threshold: 170, down_sampling_rate: 4, sharpness: 2, kernel_size: 7, blur_strength: 3 };
  const first = create(defaults, 'first', ui), second = create(defaults, 'second', ui);
  first.preprocessor_params.blur_strength = 9;
  assert.equal(ui.blur_strength, 3); assert.equal(second.preprocessor_params.blur_strength, 3);
  assert.equal(addItem({ controlnet_item: defaults, controlnet_preprocessor_ui: ui })[0][1].preprocessor_params.blur_strength, 3);
});

test('stored source flag and explicit legacy kernel blur override UI defaults', () => {
  const params = { blur_strength: null, kernel_size: 5 };
  const actual = create({ ...defaults, use_input_image: true, preprocessor_params: params }, 'native', { blur_strength: 4 });
  assert.equal(actual.use_input_image, true); assert.equal(actual.preprocessor_params.blur_strength, null);
  actual.preprocessor_params.kernel_size = 11; assert.equal(params.kernel_size, 5);
});
