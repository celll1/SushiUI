const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'src/utils/loopControlNetFlags.ts'), 'utf8');
const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
assert.equal((result.diagnostics || []).filter(entry => entry.category === ts.DiagnosticCategory.Error).length, 0);
const output = { exports: {} };
vm.runInNewContext(result.outputText, { module: output, exports: output.exports });
const { loopConditionSelectorEntries, restoreLoopConditionEntries } = output.exports;
const entry = (overrides) => ({ model_path: '__style_transfer__', strength: 0.4, start_step: 0, end_step: 1000, is_lllite: false, enable_preprocessor: false, is_style_transfer: true, ...overrides });
const plain = value => JSON.parse(JSON.stringify(value));

test('duplicate style paths retain distinct loop flags and advanced options after edit/reorder', () => {
  const a = entry({ use_input_image: false, style_rope_offset: 3, style_late_release: 0.3, style_guidance_scale: 2 });
  const b = entry({ use_input_image: true, style_rope_offset: -2, style_late_release: 0.7, style_guidance_scale: 0.7 });
  const result = plain(restoreLoopConditionEntries([b, { ...a, style_guidance_scale: 3 }]));
  assert.deepEqual(result.map(row => row.useLoopImage), [true, false]);
  assert.deepEqual(result.map(row => [row.style_rope_offset, row.style_late_release, row.style_guidance_scale]), [[-2, 0.7, 0.7], [3, 0.3, 3]]);
  assert.ok(result.every(row => !('use_input_image' in row)));
});

test('deleting one duplicate retains the surviving reference loop flag', () => {
  const result = restoreLoopConditionEntries([entry({ use_input_image: false })]);
  assert.equal(result[0].useLoopImage, false);
});

test('new loop references retain the existing use-loop-image default', () => {
  assert.equal(restoreLoopConditionEntries([entry({})])[0].useLoopImage, true);
});


test('selector edit round-trip preserves every existing style recipe field', () => {
  const original = entry({ useLoopImage: false, style_transfer_type: 'character', style_high_scale_start: 1.03, style_high_scale_end: 0.1, style_low_scale_start: 0.8, style_low_scale_end: 1.2, style_value_mode: 'ref_raw', style_value_adain_strength: 0.4, style_ref_value_mix: 0.7, style_rope_offset: -3, style_late_release: 0.4, style_guidance_scale: 2.5 });
  const selected = loopConditionSelectorEntries([original]);
  assert.equal(selected[0].use_input_image, false);
  assert.ok(!('useLoopImage' in selected[0]));
  const restored = plain(restoreLoopConditionEntries([{ ...selected[0], style_guidance_scale: 3 }]));
  assert.deepEqual(restored[0], { ...original, style_guidance_scale: 3 });
});

test('selector reorder retains loop flags for identical style artifact paths', () => {
  const selected = loopConditionSelectorEntries([entry({ useLoopImage: false }), entry({ useLoopImage: true })]);
  const restored = plain(restoreLoopConditionEntries([selected[1], selected[0]]));
  assert.deepEqual(restored.map(row => row.useLoopImage), [true, false]);
});
