const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const defaults = JSON.parse(fs.readFileSync(process.env.SUSHIUI_MOSS_CACHE_DEFAULTS_JSON, 'utf8'));
const source = fs.readFileSync(path.join(root, 'src/components/common/MossImageCacheControls.tsx'), 'utf8');
function render(value = {}, schema = defaults) {
  const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
  assert.equal((result.diagnostics || []).filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  const m = { exports: {} }, changes = [], nodes = [];
  const jsx = (type, props) => ({ type, props });
  vm.runInNewContext(result.outputText, { module: m, exports: m.exports, require: name => {
    if (name === 'react') return { useId: () => 'cache' };
    if (name === 'react/jsx-runtime') return { jsx, jsxs: jsx, Fragment: 'Fragment' };
    if (name === './NumberInput') return { default: 'NumberInput' };
    throw Error(name);
  } });
  const tree = m.exports.default({ value, defaults: schema, maximumJointBlock: 41, supportsSpectrum: true, supportsFbcache: true, onChange: patch => changes.push(JSON.parse(JSON.stringify(patch))) });
  function visit(node) { if (Array.isArray(node)) return node.forEach(visit); if (!node || typeof node !== 'object') return; nodes.push(node); visit(node.props?.children); }
  visit(tree);
  return { nodes, changes };
}
test('all 17 controls resolve server defaults and branch zero survives editing', () => {
  const spectrum = render({ spectrum_enable: true, spectrum_feature_mode: 'block', spectrum_cache_branch: 0 });
  const fields = spectrum.nodes.filter(x => x.type === 'NumberInput');
  assert.equal(fields.length, 11);
  const branch = fields.find(x => x.props.max === 41);
  assert.equal(branch.props.value, 0); branch.props.onCommit(0);
  assert.deepEqual(spectrum.changes, [{ spectrum_cache_branch: 0 }]);
  const fb = render({ fbcache_enable: true, fbcache_cache_branch: 0 });
  assert.equal(fb.nodes.filter(x => x.type === 'NumberInput').length, 3);
  assert.equal(fb.nodes.find(x => x.type === 'NumberInput' && x.props.max === 41).props.value, 0);
  const plain = render({ spectrum_enable: true });
  const numeric = plain.nodes.filter(x => x.type === 'NumberInput');
  assert.ok(numeric.some(x => x.props.value === defaults.spectrum_w && x.props.defaultValue === defaults.spectrum_w));
});
test('enable transitions select one accelerator', () => {
  const view = render(); const switches = view.nodes.filter(x => x.type === 'input');
  switches[0].props.onChange({ target: { checked: true } });
  switches[1].props.onChange({ target: { checked: true } });
  assert.deepEqual(view.changes, [{ spectrum_enable: true, fbcache_enable: false }, { fbcache_enable: true, spectrum_enable: false }]);
});
test('controls wait for API defaults', () => { const view = render({}, null); assert.equal(view.nodes.filter(x => x.type === 'input').length, 0); assert.match(view.nodes[0].props.children, /Loading/); });
test('all four image paths wire served defaults, preserve branch, and exclude legacy cache controls for MOSS', () => {
  for (const panel of ['Txt2Img', 'Img2Img', 'Inpaint', 'Outpaint']) {
    const text = fs.readFileSync(path.join(root, `src/components/generation/${panel}Panel.tsx`), 'utf8');
    assert.match(text, /<MossImageCacheControls value=\{params\} defaults=\{generationDefaults\?\./);
    assert.match(text, /fbcache_cache_branch/);
    assert.match(text, /supportsSpectrum && \w+ !== "moss_image"/);
    const result = ts.transpileModule(text, { compilerOptions: { jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
    assert.equal(result.diagnostics.filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  }
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.equal(ts.transpileModule(api, { reportDiagnostics: true }).diagnostics.filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  assert.equal((api.match(/if \(paramsWithImages.fbcache_cache_branch !== undefined\) formData.append/g) || []).length, 4);
});
