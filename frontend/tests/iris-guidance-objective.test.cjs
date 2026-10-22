const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const root = path.resolve(__dirname, '../src/components/training');
const source = fs.readFileSync(path.join(root, 'TrainingObjective.tsx'), 'utf8');
const jsx = (type, props) => ({ type, props });
const context = { exports: {}, require: name => { assert.equal(name, 'react/jsx-runtime'); return { jsx, jsxs: jsx }; } };
vm.runInNewContext(ts.transpileModule(source, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX,
} }).outputText, context);
const render = context.exports.default;
const defaults = {
  guidance_loss_weight: .23, guidance_loss_high_noise_weight: .91,
  guidance_loss_weight_schedule: 'high_noise_smoothstep', guidance_loss_mix_mode: 'stochastic',
  guidance_loss_scale: 2.75, guidance_loss_schedule: 'constant',
  guidance_loss_extrapolation_max_rms: .17, guidance_loss_ramp_start: .31,
  guidance_loss_ramp_end: .72, qwen_cfg_null_sigma_schedule: false,
};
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
function controls(params = {}) {
  const updates = [];
  const tree = render({ arch: "iris_3b", archLabel: "Iris-3B", params, defaults, onChange: patch => updates.push(JSON.parse(JSON.stringify(patch))) });
  return { tree, updates, inputs: nodes(tree).filter(n => n.type === 'input'), selects: nodes(tree).filter(n => n.type === 'select') };
}
test('Iris objective waits for schema defaults without offering active controls', () => {
  const tree = render({ arch: "iris_3b", archLabel: "Iris-3B", params: {}, defaults: null, onChange: () => assert.fail('unexpected patch') });
  assert.match(text(tree), /Loading/);
  assert.equal(nodes(tree).filter(n => ['input', 'select'].includes(n.type)).length, 0);
});
test('Iris guidance inputs consume supplied schema values and expose RGB semantics', () => {
  const { tree, inputs, selects } = controls();
  assert.match(text(tree), /Iris-3B/); assert.match(text(tree), /clean RGB/);
  assert.match(text(tree), /discrete model sigma/); assert.match(text(tree), /Extra null forwards/);
  for (const value of [.23, .91, 2.75, .17, .31, .72]) assert.ok(inputs.some(n => n.props.value === value), String(value));
  assert.ok(selects.some(n => n.props.value === 'constant'));
  assert.ok(selects.some(n => n.props.value === 'high_noise_smoothstep'));
});
test('restored Iris sigma-null selection remains visible when its drop-rate prerequisite is invalid', () => {
  const { tree, inputs, updates } = controls({ qwen_cfg_null_sigma_schedule: true, cfg_uncond_drop_rate: 0 });
  const checkbox = inputs.find(n => n.props.type === 'checkbox');
  assert.equal(checkbox.props.checked, true); assert.equal(checkbox.props.disabled, false);
  assert.match(text(tree), /invalid combinations are rejected/);
  assert.deepEqual(updates, []);
  checkbox.props.onChange({ target: { checked: false } });
  assert.deepEqual(updates, [{ qwen_cfg_null_sigma_schedule: false }]);
});
test('explicit loss-mode changes clear incompatible sigma-null coupling', () => {
  const { selects, updates } = controls({ qwen_cfg_null_sigma_schedule: true, cfg_uncond_drop_rate: .5 });
  selects.find(n => n.props.value === 'stochastic').props.onChange({ target: { value: 'blend' } });
  assert.deepEqual(updates, [{ guidance_loss_mix_mode: 'blend', qwen_cfg_null_sigma_schedule: false }]);
});
test('Iris request gating preserves guidance and invalid restored sigma-null values for API validation', () => {
  const form = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.join(root, 'TrainingConfig.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let callback;
  function find(node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(form) === 'getRequestData') callback = node.initializer.arguments[0];
    ts.forEachChild(node, find);
  }
  find(form); assert.ok(callback);
  const returned = callback.body.statements.find(ts.isReturnStatement).expression;
  for (const [key, value] of Object.entries({ guidance_loss_weight: .23, qwen_cfg_null_sigma_schedule: true })) {
    const property = returned.properties.find(n => n.name?.getText(form) === key);
    const actual = vm.runInNewContext(property.initializer.getText(form), {
      guidanceLossUnsupported: null, isIris3BModel: true, isQwenImage21Model: false, isMingImageModel: false,
      params: { guidance_loss_weight: .23, qwen_cfg_null_sigma_schedule: true, cfg_uncond_drop_rate: 0 }, cfgUncondDropDefaultRate: 0,
    });
    assert.equal(actual, value, key);
  }
});

test('Iris sigma-null checkbox also uses the schema boolean when omitted from params', () => {
  const tree = render({ arch: "iris_3b", archLabel: "Iris-3B", params: {}, defaults: { ...defaults, qwen_cfg_null_sigma_schedule: true }, onChange: () => {} });
  const checkbox = nodes(tree).find(n => n.type === 'input' && n.props.type === 'checkbox');
  assert.equal(checkbox.props.checked, true);
  assert.match(text(tree), /Sigma-null scheduling requires/);
});

test('invalid restored ordinary-MSE coupling can be corrected directly without changing the objective', () => {
  const { tree, updates } = controls({ guidance_loss_weight: 0, guidance_loss_weight_schedule: 'constant', qwen_cfg_null_sigma_schedule: true });
  const clear = nodes(tree).find(n => n.type === 'button');
  assert.equal(text(clear), 'Disable sigma-null schedule');
  assert.deepEqual(updates, []);
  clear.props.onClick();
  assert.deepEqual(updates, [{ qwen_cfg_null_sigma_schedule: false }]);
});

test('generic guidance objectives never enable native sigma-null coupling', () => {
  const updates = [];
  const tree = render({ arch: 'sdxl', archLabel: 'SDXL', params: {cfg_uncond_drop_rate: .5},
    defaults, onChange: patch => updates.push(JSON.parse(JSON.stringify(patch))) });
  assert.doesNotMatch(text(tree), /Qwen defaults/);
  const objective = nodes(tree).find(n => n.type === 'select');
  objective.props.onChange({target: {value: 'mixed'}});
  assert.equal(updates[0].qwen_cfg_null_sigma_schedule, false);
  assert.equal(nodes(tree).filter(n => n.type === 'input' && n.props.type === 'checkbox').length, 0);
});
