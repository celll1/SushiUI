const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const caps = JSON.parse(fs.readFileSync(process.env.SUSHIUI_IRIS_CAPABILITIES_JSON, 'utf8'));
function load(file, imports = {}) {
  const exports = {};
  const code = ts.transpileModule(fs.readFileSync(path.resolve(__dirname, file), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  vm.runInNewContext(code, { exports, require(name) {
    assert.ok(Object.hasOwn(imports, name), `Unexpected runtime import: ${name}`);
    return imports[name];
  }});
  return exports;
}
const helpers = load('../src/utils/archConstraints.ts');
const Select = function Select() {};
const component = load('../src/components/generation/QuantizedGemmSelect.tsx', {
  react: { useEffect() {}, useState() { return [null, () => {}]; } },
  'react/jsx-runtime': { jsx(type, props) { return { type, props }; }, jsxs(type, props) { return { type, props }; } },
  '@/components/common/Select': { default: Select },
  '@/contexts/StartupContext': { useStartup() { return { archCapabilities: caps }; } },
  '@/utils/api': helpers,
}).default;
function nodes(node) {
  if (node == null || typeof node !== 'object') return [];
  return [node, ...[].concat(node.props?.children || []).flatMap(nodes)];
}
function text(node) {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node !== 'object') return String(node);
  return [].concat(node.props?.children || []).map(text).join('');
}
test('served Iris capabilities render the selector and explain fixed operators', () => {
  assert.equal(helpers.archSupportsFeature(caps, 'iris_3b', 'quantized_gemm'), true);
  const tree = component({ arch: 'iris_3b', value: null, onChange() {} });
  assert.equal(nodes(tree).filter(n => n.type === Select).length, 1);
  assert.match(text(tree), /ConvRot uses a fixed/);
  assert.match(text(tree), /E5M2 and adapters/);
});
test('Iris saved modes and switching back to default preserve request semantics', () => {
  for (const value of [null, 'w8a8', 'dequant']) {
    const changes = [];
    const tree = component({ arch: 'iris_3b', value, onChange(v) { changes.push(v); } });
    const select = nodes(tree).find(n => n.type === Select);
    assert.equal(select.props.value, value ?? 'default');
    for (const mode of ['w8a8', 'dequant', 'default']) select.props.onChange({ target: { value: mode } });
    assert.equal(JSON.stringify(changes), JSON.stringify(['w8a8', 'dequant', null]));
  }
});
test('unsupported models hide the control and other supported models omit Iris advice', () => {
  assert.equal(component({ arch: 'sdxl', value: 'w8a8', onChange() {} }), null);
  assert.doesNotMatch(text(component({ arch: 'anima', value: null, onChange() {} })), /Iris plain/);
});
