const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const text = fs.readFileSync(path.resolve(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8');
const source = ts.createSourceFile('TrainingConfig.tsx', text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const selects = {};
function find(node) {
  if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'select') {
    for (const prop of node.openingElement.attributes.properties) {
      if (ts.isJsxAttribute(prop) && prop.name.getText(source) === 'value' && prop.initializer?.expression) {
        const name = prop.initializer.expression.getText(source);
        if (['controlnetType', 'conditioningMode'].includes(name)) selects[name] = node.getText(source);
      }
    }
  }
  ts.forEachChild(node, find);
}
find(source);
function render(name, iris, mode = 'preprocessor') {
  assert.ok(selects[name]); const updates = [];
  const scope = { exports: {}, controlnetType: 'lllite', conditioningMode: mode, isIris3BModel: iris,
    updateParam: (...args) => updates.push(args), require: () => ({ jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) }) };
  const compiled = ts.transpileModule('exports.tree = ' + selects[name] + ';', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
  assert.deepEqual(compiled.diagnostics, []); vm.runInNewContext(compiled.outputText, scope);
  return { tree: scope.exports.tree, updates };
}
test('Iris type choices describe native LLLite and refuse Standard', () => {
  const { tree } = render('controlnetType', true, 'outpaint');
  const options = tree.props.children;
  assert.equal(options[0].props.disabled, true); assert.equal(options[1].props.disabled, false);
  assert.match(options[1].props.children.join(''), /Native Iris LLLite/);
});
test('Iris selecting outpaint preserves its four-channel LLLite', () => {
  const h = render('conditioningMode', true); h.tree.props.onChange({ target: { value: 'outpaint' } });
  assert.deepEqual(h.updates, [['conditioning_mode', 'outpaint']]);
});
test('legacy selecting outpaint keeps the required Standard transition', () => {
  const h = render('conditioningMode', false); h.tree.props.onChange({ target: { value: 'outpaint' } });
  assert.deepEqual(h.updates, [['conditioning_mode', 'outpaint'], ['controlnet_type', 'standard']]);
  assert.equal(render('controlnetType', false, 'outpaint').tree.props.children[1].props.disabled, true);
});
test('Iris paired condition label does not promise unimplemented auto preprocessing', () => {
  const h = render('conditioningMode', true);
  assert.equal(h.tree.props.children[0].props.children, 'Paired reference image');
});

function defaults(params, schemaTrainingDefaults) {
  const wanted = ['controlnetType', 'controlnetInitFromUnet', 'llliteConditioningChannels', 'llliteRank'];
  const declarations = [];
  function visit(node) {
    if (ts.isVariableDeclaration(node) && wanted.includes(node.name.getText(source))) declarations.push('const ' + node.getText(source) + ';');
    ts.forEachChild(node, visit);
  }
  visit(source); assert.equal(declarations.length, wanted.length);
  const scope = { params, schemaTrainingDefaults, exports: {} };
  const compiled = ts.transpileModule(declarations.join('\n') + '\nexports.result = { ' + wanted.join(',') + ' };', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }, reportDiagnostics: true });
  assert.deepEqual(compiled.diagnostics, []); vm.runInNewContext(compiled.outputText, scope);
  return JSON.parse(JSON.stringify(scope.exports.result));
}
test('control and dimension fallback values come from schema defaults', () => {
  assert.deepEqual(defaults({}, { controlnet_type: 'lllite', controlnet_init_from_unet: false, lllite_conditioning_channels: 5, lllite_rank: 3 }),
    { controlnetType: 'lllite', controlnetInitFromUnet: false, llliteConditioningChannels: 5, llliteRank: 3 });
});
test('restored values survive schema defaults and missing defaults invent no values', () => {
  assert.deepEqual(defaults({ controlnet_type: 'standard', controlnet_init_from_unet: true, lllite_conditioning_channels: 9, lllite_rank: 7 },
    { controlnet_type: 'lllite', lllite_rank: 3 }), { controlnetType: 'standard', controlnetInitFromUnet: true, llliteConditioningChannels: 9, llliteRank: 7 });
  assert.deepEqual(defaults({}, null), {});
});
