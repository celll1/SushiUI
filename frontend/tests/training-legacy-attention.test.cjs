const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { stripTypeScriptTypes } = require('node:module');
const source = fs.readFileSync(path.join(__dirname, '../src/components/training/trainingParams.ts'), 'utf8');
// Execute the real pure module; no project build or type-check.
const plumbing = import('data:text/javascript;base64,' + Buffer.from(stripTypeScriptTypes(source)).toString('base64'));

for (const backend of [undefined, null]) {
  for (const legacy of [false, true]) {
    test(`legacy ${legacy} restores omitted/null backend ${backend}`, async () => {
      const { presetConfigToParams, passThroughParams } = await plumbing;
      const incoming = { use_flash_attention: legacy, attention_backend: backend };
      const snapshot = JSON.stringify(incoming);
      const restored = presetConfigToParams(incoming);
      assert.equal(restored.attention_backend, legacy ? 'flash' : 'native');
      assert.equal(restored.use_flash_attention, legacy);
      assert.equal(passThroughParams(restored).attention_backend, restored.attention_backend);
      assert.equal(JSON.stringify(incoming), snapshot);
    });
  }
}
for (const backend of ['native', 'normal', 'sdpa', 'none', 'flash', 'tq', 'sage']) {
  for (const legacy of [false, true]) {
    test(`explicit backend ${backend} wins legacy ${legacy}`, async () => {
      const { presetConfigToParams } = await plumbing;
      const restored = presetConfigToParams({ attention_backend: backend, use_flash_attention: legacy });
      assert.equal(restored.attention_backend, backend);
      assert.equal(restored.use_flash_attention, !['native', 'normal', 'sdpa', 'none'].includes(backend));
    });
  }
}
