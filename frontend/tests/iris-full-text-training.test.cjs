const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const fixture = process.env.SUSHIUI_IRIS_CAPABILITIES_JSON;
assert.ok(fixture, 'served capabilities fixture is required');
const caps = JSON.parse(fs.readFileSync(fixture, 'utf8'));
const helper = fs.readFileSync(path.resolve(__dirname, '../src/utils/trainingCapabilities.ts'), 'utf8');
const exportsObject = {};
vm.runInNewContext(ts.transpileModule(helper, { compilerOptions: { module: ts.ModuleKind.CommonJS,
  target: ts.ScriptTarget.ES2020 } }).outputText, { exports: exportsObject });
const text = fs.readFileSync(path.resolve(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8');
const source = ts.createSourceFile('TrainingConfig.tsx', text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const reason = method => exportsObject.trainingFeatureUnsupportedReason(caps, 'iris_3b', 'text_encoder_training', method);
let outgoing, adjustment, encoderDefault;
function walk(node) {
  if (ts.isVariableDeclaration(node) && node.name.getText(source) === 'trainTextEncoder') encoderDefault = node.initializer.getText(source);
  if (ts.isPropertyAssignment(node) && node.name.getText(source) === 'train_text_encoder'
      && node.initializer.getText(source).includes('textEncoderTrainingUnsupported')) outgoing = node.initializer.getText(source);
  if (ts.isIfStatement(node) && node.expression.getText(source) === 'textEncoderTrainingUnsupported && params.train_text_encoder') adjustment = node.getText(source);
  ts.forEachChild(node, walk);
}
walk(source);

test('served method capabilities expose Full and LoRA and refuse remaining TE methods', () => {
  assert.equal(reason('full_finetune'), undefined);
  assert.equal(reason('lora'), undefined);
  for (const method of ['relora', 'controlnet']) assert.match(reason(method), /full_finetune/);
});

test('Full advisory explains live encoding and companion assets', () => {
  const advisory = exportsObject.trainingFeatureAdvisory(caps, 'iris_3b', 'text_encoder_training', 'full_finetune');
  assert.equal(advisory.level, 'high_memory');
  assert.match(advisory.reason, /onthefly_gpu/);
  assert.match(exportsObject.trainingFeatureAdvisory(caps, 'iris_3b', 'text_encoder_training', 'lora').reason, /attention\/MLP/);
});

test('actual outgoing property preserves restored Full/LoRA choices and refuses unsupported methods', () => {
  assert.ok(outgoing);
  const evaluate = new Function('textEncoderTrainingUnsupported', 'params', `return (${outgoing});`);
  for (const value of [false, true]) assert.equal(evaluate(reason('full_finetune'), {train_text_encoder:value}), value);
  assert.equal(evaluate(reason('lora'), {train_text_encoder:true}), true);
  assert.equal(evaluate(reason('relora'), {train_text_encoder:true}), false);
});

test('actual method-switch effect preserves Full/LoRA and clears unsupported TE choice', () => {
  assert.ok(adjustment);
  const apply = new Function('textEncoderTrainingUnsupported', 'params', 'updateParam', adjustment);
  const updates = [];
  apply(reason('full_finetune'), {train_text_encoder:true}, (...pair) => updates.push(pair));
  assert.deepEqual(updates, []);
  apply(reason('lora'), {train_text_encoder:true}, (...pair) => updates.push(pair));
  assert.deepEqual(updates, []);
  apply(reason('controlnet'), {train_text_encoder:true}, (...pair) => updates.push(pair));
  assert.deepEqual(updates, [['train_text_encoder', false]]);
});

test('TSX syntax and visible decoder-only guidance stay connected to live TE choice', () => {
  assert.deepEqual(source.parseDiagnostics, []);
  assert.match(text, /isIris3BModel && \(trainingMethod === "full_finetune" \|\| trainingMethod === "lora"\) && trainTextEncoder/);
  assert.match(text, /Encoding runs live each step/);
  assert.match(text, /keep the local tokenizer\/config package/);
  assert.match(text, /checked=\{trainTextEncoder && !textEncoderTrainingUnsupported\}/);
  assert.match(text, /onChange=\{\(e\) => updateParam\("train_text_encoder", e.target.checked\)\}/);
});


test('actual TE fallback consumes the schema default and preserves explicit choices', () => {
  assert.ok(encoderDefault);
  const evaluate = new Function('params', 'schemaTrainingDefaults', `return (${encoderDefault});`);
  assert.equal(evaluate({}, {train_text_encoder:false}), false);
  assert.equal(evaluate({}, null), undefined);
  assert.equal(evaluate({train_text_encoder:true}, {train_text_encoder:false}), true);
  assert.equal(evaluate({train_text_encoder:false}, {train_text_encoder:true}), false);
});
