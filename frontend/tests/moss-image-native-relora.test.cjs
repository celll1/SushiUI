const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'src/utils/trainingRewiring.ts'), 'utf8');
const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
assert.equal((result.diagnostics || []).filter(entry => entry.category === ts.DiagnosticCategory.Error).length, 0);
const moduleValue = { exports: {} };
vm.runInNewContext(result.outputText, { module: moduleValue, exports: moduleValue.exports });
const policy = moduleValue.exports;

test('MOSS ReLoRA and LoRA expose native structure editing and hybrid saving', () => {
  for (const method of ['lora', 'relora', 'full_finetune']) {
    assert.equal(policy.showsTrainingRewiring('moss_image', method), true);
    assert.equal(policy.supportsHybridTraining('moss_image', method), true);
  }
});

test('other architectures and unrelated methods retain their editing boundaries', () => {
  for (const architecture of ['anima', 'ming_image_01', 'qwen_image_21', 'sdxl', '']) {
    assert.equal(policy.showsTrainingRewiring(architecture, 'relora'), false);
    assert.equal(policy.supportsHybridTraining(architecture, 'lora'), false);
    assert.equal(policy.showsTrainingRewiring(architecture, 'full_finetune'), true);
  }
  for (const method of ['controlnet', 'vae_decoder', 'unknown']) {
    assert.equal(policy.showsTrainingRewiring('moss_image', method), false);
    assert.equal(policy.supportsHybridTraining('moss_image', method), false);
  }
});

test('the form keeps model/draft validation and full-only structure transitions', () => {
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  assert.ok(form.includes('showsTrainingRewiring(baseModelArch, trainingMethod)'));
  assert.ok(form.includes('!(rewiringMethodSupported || supportsHybridTraining(baseModelArch, trainingMethod))'));
  assert.ok(form.includes('validatedRewiring?.modelPath !== rewiringModelPath'));
  assert.ok(form.includes('validatedRewiring?.input !== params.dit_rewiring_spec'));
  assert.ok(form.includes("onTransition={trainingMethod === 'full_finetune'"));
  assert.ok(form.includes('new gate/hybrid weights can stay frozen during caption/Qwen-only training'));
});
