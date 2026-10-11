const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const fixture = process.env.SUSHIUI_IRIS_CAPABILITIES_JSON;
const caps = fixture ? JSON.parse(fs.readFileSync(fixture, 'utf8')) : null;
const helper = fs.readFileSync(path.resolve(__dirname, '../src/utils/trainingCapabilities.ts'), 'utf8');
const exportsObject = {};
vm.runInNewContext(ts.transpileModule(helper, { compilerOptions: { module: ts.ModuleKind.CommonJS,
  target: ts.ScriptTarget.ES2020 } }).outputText, { exports: exportsObject });
const text = fs.readFileSync(path.resolve(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8');
const source = ts.createSourceFile('TrainingConfig.tsx', text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
let adjustment;
function find(node) {
  if (ts.isCallExpression(node) && node.expression.getText(source) === 'useEffect'
    && node.arguments[0]?.getText(source).includes('pinnedForRef.current = requiredValues')) {
    assert.equal(adjustment, undefined); adjustment = node.arguments[0].getText(source);
  }
  ts.forEachChild(node, find);
}
find(source); assert.ok(adjustment);
function adjust(params, options = {}) {
  const requiredValues = exportsObject.trainingRequiredValues(caps, 'iris_3b', 'controlnet', params);
  const updates = [];
  const scope = { requiredValues, params, restoringFromYAMLRef: { current: false },
    preservingRestoredRecipe: false, capabilitiesReady: true, pinnedForRef: { current: null },
    updateParam: (name, value) => updates.push([name, value]), setContractAdjusted: callback => callback({}), ...options };
  vm.runInNewContext(ts.transpileModule('(' + adjustment + ')();', {
    compilerOptions: { target: ts.ScriptTarget.ES2020 } }).outputText, scope);
  return JSON.parse(JSON.stringify(updates));
}
for (const mode of ['swap_onthefly', 'onthefly_gpu', 'pre_encoded_cache']) {
  test('served Iris Control schema preserves supported recipe ' + mode, { skip: !caps }, () => {
    const profiles = [
      { blocks_to_swap: 3, num_optimizer_groups: 4, dit_partition_training_enabled: false, qwen_partition_training_enabled: false },
      { blocks_to_swap: 0, num_optimizer_groups: 0, dit_partition_training_enabled: true, qwen_partition_training_enabled: false },
      { blocks_to_swap: 0, num_optimizer_groups: 0, dit_partition_training_enabled: false, qwen_partition_training_enabled: true },
      { dit_partition_training_enabled: true, blocks_to_swap: 1, num_optimizer_groups: 0,
        blockskip_enable: true, blockskip_front: 1, blockskip_back: 0, block_swap_h2d_only: false },
      { dit_partition_training_enabled: false, qwen_partition_training_enabled: true, blocks_to_swap: 1,
        num_optimizer_groups: 0, blockskip_enable: true, blockskip_front: 1, blockskip_back: 0 },
    ];
    for (const profile of profiles) {
      const params = { bucket_strategy: 'resize', crop_augment_enable: false, tread_enable: false,
        torch_compile: 'off', train_vision_encoder: false, latent_encoding_mode: mode, ...profile };
      for (const geometry of ['resize', 'crop', 'random_crop']) {
        assert.deepEqual(adjust({ ...params, bucket_strategy: geometry, crop_augment_enable: true }), []);
      }
      assert.deepEqual(adjust(params), []);
      if (profile.blocks_to_swap > 0 && !profile.blockskip_enable) {
        assert.deepEqual(adjust({ ...params, tread_enable: true }), []);
        assert.deepEqual(adjust({ ...params, block_skip_rate: .35 }), []);
        assert.deepEqual(adjust({ ...params, tread_enable: true, block_skip_rate: .35 }), []);
      }
      if (!profile.blockskip_enable) assert.deepEqual(adjust({ ...params, blocks_to_swap: 0, tread_enable: true, block_skip_rate: .2, torch_compile: "default" }), []);
      const entries = exportsObject.trainingRequiredValues(caps, 'iris_3b', 'controlnet', params);
      for (const key of Object.keys(profile)) assert.equal(entries[key], undefined);
      for (const feature of ['block_swap', 'fused_optimizer_groups', 'folded_blockskip']) {
        assert.equal(exportsObject.trainingFeatureUnsupportedReason(caps, 'iris_3b', feature, 'controlnet'), undefined);
      }
    }
  });
}
test('served Iris Control schema still adjusts invalid geometry and encoding modes', { skip: !caps }, () => {
  const params = { bucket_strategy: 'unknown', crop_augment_enable: true, tread_enable: true,
    torch_compile: 'default', train_vision_encoder: false, latent_encoding_mode: 'unknown' };
  assert.deepEqual(adjust(params), [['bucket_strategy', 'resize'], ['latent_encoding_mode', 'swap_onthefly']]);
});
for (const options of [{ preservingRestoredRecipe: true }, { capabilitiesReady: false },
  { restoringFromYAMLRef: { current: true } }]) {
  test('served Iris Control contract leaves deferred/restored config untouched ' + JSON.stringify(options),
    { skip: !caps }, () => { assert.deepEqual(adjust({ bucket_strategy: 'crop' }, options), []); });
}


test('served Iris Control freezes dense Vision without clearing folded-region swap', { skip: !caps }, () => {
  const params = { bucket_strategy: 'resize', latent_encoding_mode: 'onthefly_gpu',
    train_vision_encoder: true, blocks_to_swap: 1, num_optimizer_groups: 0,
    dit_partition_training_enabled: true, blockskip_enable: true, blockskip_front: 1, blockskip_back: 0 };
  assert.deepEqual(adjust(params), [['train_vision_encoder', false]]);
});
