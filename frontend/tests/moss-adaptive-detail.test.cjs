const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const source = fs.readFileSync(path.join(__dirname, '../src/components/common/DiTParameterSummary.tsx'), 'utf8');
const output = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX } });
const exported = { exports: {} };
vm.runInNewContext(output.outputText, { module: exported, exports: exported.exports, require });
const Summary = exported.exports.default;
for (const [name, counts, spec, plan, base, total, added] of [
  ['Native base plus a new adaptive gate', { total: 100, shared: 20 }, { method: 'residual_delta_unet', detail_skip: 'adaptive_parent_v1' }, { detail_skip_parameters: 4 }, 100, 104, 4],
  ['Installed adaptive gate is counted once', { total: 104, shared: 24, topology_parameters: { hybrid: 0, detail_skip: 4 } }, { method: 'residual_delta_unet', detail_skip: 'adaptive_parent_v1' }, { detail_skip_parameters: 4 }, 100, 104, 4],
  ['Replacing hybrid and adaptive regions uses the requested counts', { total: 134, shared: 54, topology_parameters: { hybrid: 30, detail_skip: 4 } }, { method: 'hybrid_unet_ssdit', detail_skip: 'adaptive_parent_v1' }, { hybrid_parameter_counts: { added: 40 }, detail_skip_parameters: 8 }, 100, 148, 48],
  ['Equipped parent IO remains in the base count', { total: 154, shared: 74, topology_parameters: { hybrid: 30, detail_skip: 4 } }, { method: 'hybrid_unet_ssdit', detail_skip: 'adaptive_parent_v1' }, { hybrid_parameter_counts: { added: 40 }, detail_skip_parameters: 8 }, 120, 168, 48],
]) {
  test(name, () => {
    const html = renderToStaticMarkup(React.createElement(Summary, { counts: { ...counts, blocks: [{ stream: 'main', index: 0, count: 80 }] }, spec, plan: { ...plan, blocks: [] } }));
    assert.ok(html.includes(`Base DiT: ${base} parameters / U-Net: ${total} / added: ${added}`), html);
  });
}


test('Adaptive parameter counts wait for the backend preview', () => {
  const html = renderToStaticMarkup(React.createElement(Summary, {
    counts: { total: 104, shared: 24, topology_parameters: { hybrid: 0, detail_skip: 4 }, blocks: [] },
    spec: { method: 'residual_delta_unet', detail_skip: 'adaptive_parent_v1' },
  }));
  assert.ok(html.includes('Base DiT: 100 parameters / U-Net: pending preview / added: pending preview'), html);
});


for (const installed of [false, true]) {
  test(`Teacher preservation and adaptive gains are counted once (installed=${installed})`, () => {
    const html = renderToStaticMarkup(React.createElement(Summary, {
      counts: { total: installed ? 105 : 100, shared: installed ? 25 : 20, blocks: [{ stream: 'main', index: 0, count: 80 }],
        ...(installed ? { topology_parameters: { hybrid: 0, detail_skip: 4, preservation: 1 } } : {}) },
      spec: { method: 'residual_delta_unet', detail_skip: 'adaptive_parent_v1', preserve_output: 'gated_teacher_v1' },
      plan: { blocks: [], detail_skip_parameters: 4, preservation_parameters: 1 },
    }));
    assert.ok(html.includes('Base DiT: 100 parameters / U-Net: 105 / added: 5'), html);
  });
}
