const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

const filename = path.resolve(__dirname, '../src/components/training/metricCatalog.ts');
const compiled = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
}).outputText;
const loaded = new Module(filename, module);
loaded._compile(compiled, filename);
const { PRESETS, describeSeries, resolvePreset, assignAxes } = loaded.exports;

const definition = (family, scale_group) => ({ family, scale_group, range: { kind: 'auto', floor: 0 } });
const defs = {
  anima_mlp_radius_ratio_mean: definition('bounded_diagnostic', 'anima_mlp_radius_ratio'),
  anima_mlp_radius_ratio_max: definition('bounded_diagnostic', 'anima_mlp_radius_ratio'),
  anima_mlp_radius_limit: definition('bounded_diagnostic', 'anima_mlp_radius_ratio'),
  anima_mlp_projected_fraction: { ...definition('bounded_diagnostic', 'unit_interval'), range: { kind: 'fixed', min: 0, max: 1 } },
  anima_mlp_updated_count: definition('count', 'counts'),
  anima_cfg_penalty_loss: definition('loss', 'loss_scale'),
  anima_cfg_cap_loss: definition('loss', 'anima_cfg_cap'),
  anima_cfg_extra_rms_mean: definition('bounded_diagnostic', 'anima_cfg_displacement'),
  anima_cfg_extra_rms_max: definition('bounded_diagnostic', 'anima_cfg_displacement'),
  anima_cfg_rms_limit: definition('bounded_diagnostic', 'anima_cfg_displacement'),
  anima_cfg_pair_count: definition('count', 'counts'),
};
const inventory = [describeSeries('loss'), ...Object.entries(defs).map(([key, def]) => describeSeries(key, def))];
const cases = [
  ['anima-mlp-constraint', 'anima_mlp_radius_ratio', ['anima_mlp_radius_ratio_mean', 'anima_mlp_radius_ratio_max', 'anima_mlp_radius_limit']],
  ['anima-mlp-projection', 'unit_interval', ['anima_mlp_projected_fraction']],
  ['anima-cfg-penalty', 'anima_cfg_cap', ['anima_cfg_penalty_loss', 'anima_cfg_cap_loss']],
  ['anima-cfg-displacement', 'anima_cfg_displacement', ['anima_cfg_extra_rms_mean', 'anima_cfg_extra_rms_max', 'anima_cfg_rms_limit']],
];
for (const [id, right, keys] of cases) {
  test(`${id} compares to loss without dropping a third scale or adding unrelated metrics`, () => {
    const preset = PRESETS.find(p => p.id === id);
    const members = resolvePreset(preset, inventory);
    assert.deepEqual(members.map(d => d.key).sort(), ['loss', ...keys].sort());
    const axes = assignAxes(members, preset);
    assert.equal(axes.left, 'loss_scale');
    assert.equal(axes.right, right);
    assert.deepEqual(axes.refusedKeys, []);
    assert.equal(axes.byKey.loss, 'left');
    if (id === 'anima-cfg-penalty') assert.equal(axes.byKey.anima_cfg_penalty_loss, 'left');
    assert.equal(resolvePreset(preset, [describeSeries('loss')]).some(d => !preset.anchors.includes(d.key)), false);
  });
}

test('historical CFG cap remains selectable before new instrumentation is deployed', () => {
  const preset = PRESETS.find(p => p.id === 'anima-cfg-penalty');
  const members = resolvePreset(preset, [describeSeries('loss'), describeSeries('anima_cfg_cap_loss')]);
  assert.deepEqual(members.map(d => d.key), ['loss', 'anima_cfg_cap_loss']);
  assert.deepEqual(assignAxes(members, preset).refusedKeys, []);
});
