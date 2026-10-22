const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { stripTypeScriptTypes } = require('node:module');
const source = fs.readFileSync(path.join(__dirname, '../src/components/training/trainingParams.ts'), 'utf8');
const plumbing = import('data:text/javascript;base64,' + Buffer.from(stripTypeScriptTypes(source)).toString('base64'));
const values = { training_enabled: true, mode: 'fixed', fixed_count: 4, halo_tokens: 2,
  split_ratio_min: .4, split_ratio_max: .6, seed: 19, profile: true,
  gradient_checkpointing_blocks: 1, global_adapter_enabled: true, global_rank: 32, global_tokens: 8 };
for (const prefix of ['dit_partition_', 'qwen_partition_']) {
  for (const camel of [false, true]) {
    test(`partition recipe ${prefix} camel=${camel} survives request transport`, async () => {
      const { presetConfigToParams, passThroughParams } = await plumbing;
      const incoming = Object.fromEntries(Object.entries(values).map(([key, value]) => {
        const name = prefix + key;
        return [camel ? name.replace(/_([a-z0-9])/g, (_, char) => char.toUpperCase()) : name, value];
      }));
      const snapshot = JSON.stringify(incoming);
      const result = passThroughParams(presetConfigToParams(incoming));
      for (const [key, value] of Object.entries(values)) assert.equal(result['dit_partition_' + key], value);
      assert.equal(JSON.stringify(incoming), snapshot);
    });
  }
}
test('canonical false and cleared checkpoint prefix win stale aliases', async () => {
  const { presetConfigToParams } = await plumbing;
  const result = presetConfigToParams({dit_partition_training_enabled:false,qwen_partition_training_enabled:true,
    dit_partition_gradient_checkpointing_blocks:null,qwen_partition_gradient_checkpointing_blocks:2,
    dit_partition_global_adapter_enabled:false,qwen_partition_global_adapter_enabled:true});
  assert.equal(result.dit_partition_training_enabled,false);
  assert.equal(result.dit_partition_global_adapter_enabled,false);
  assert.equal(result.dit_partition_gradient_checkpointing_blocks,null);
});
test('legacy null checkpoints clear, nullable legacy placeholders do not enable features', async () => {
  const { presetConfigToParams } = await plumbing;
  const result = presetConfigToParams({qwen_partition_gradient_checkpointing_blocks:null,
    qwen_gradient_checkpointing_blocks:2,qwen_partition_training_enabled:null});
  assert.equal(result.dit_partition_gradient_checkpointing_blocks,null);
  assert.equal(result.dit_gradient_checkpointing_blocks,2);
  assert.equal(result.dit_partition_training_enabled,undefined);
});
