const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'src/components/training/trainingParams.ts'), 'utf8');
const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
assert.equal((result.diagnostics || []).filter(entry => entry.category === ts.DiagnosticCategory.Error).length, 0);
const moduleValue = { exports: {} };
vm.runInNewContext(result.outputText, { module: moduleValue, exports: moduleValue.exports });
const params = moduleValue.exports;
test('MOSS token budget survives edit and preset restoration', () => {
  assert.ok(params.PARAM_KEYS.includes('moss_image_max_sequence_length'));
  assert.equal(params.presetConfigToParams({ moss_image_max_sequence_length: 512 }).moss_image_max_sequence_length, 512);
});
test('MOSS token budget reaches request pass-through', () => {
  assert.equal(params.passThroughParams({ moss_image_max_sequence_length: 128 }).moss_image_max_sequence_length, 128);
});
test('Training controls and API types declare the MOSS field and architecture gates', () => {
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.match(form, /moss_image_max_sequence_length: params.moss_image_max_sequence_length/);
  assert.match(form, /DEFAULT_PARAMS.moss_image_max_sequence_length/);
  assert.match(api, /moss_image_max_sequence_length\?: number/);
  assert.match(form, /full_finetune_dequantize_int8_base: \(isQwenImage21Model \|\| isMingImageModel \|\| isMossImageModel\)/);
});


test('MOSS checkpoint count preserves zero, partial counts and inherited presets', () => {
  assert.ok(params.PARAM_KEYS.includes('dit_gradient_checkpointing_blocks'));
  for (const value of [0, 2, 42, null]) {
    assert.equal(params.presetConfigToParams({ dit_gradient_checkpointing_blocks: value }).dit_gradient_checkpointing_blocks, value);
    assert.equal(params.passThroughParams({ dit_gradient_checkpointing_blocks: value }).dit_gradient_checkpointing_blocks, value);
  }
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  assert.match(form, /Checkpointed MOSS joint blocks/);
  assert.match(form, /disabled=\{params\.gradient_checkpointing === false\}/);
});


test('served preview choices stay independent of the loaded model sampler list', () => {
  const available=[{id:'euler',name:'Euler'}];
  const options=params.trainingSampleOptions(['euler','heun'],available,'ddim');
  assert.deepEqual(Array.from(options,value=>value.id),['ddim','euler','heun']);
  assert.equal(options[0].unsupported,true);
  assert.equal(options[2].unsupported,false);
  assert.equal(options[2].name,'heun');
  assert.deepEqual(available,[{id:'euler',name:'Euler'}]);
  assert.equal(params.trainingSampleOptions(undefined,available,'euler')[0].name,'Euler');
});
