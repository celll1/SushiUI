const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const defaults = JSON.parse(fs.readFileSync(process.env.SUSHIUI_MOSS_DEFAULTS_JSON, 'utf8'));
const source = fs.readFileSync(path.join(root, 'src/components/common/MossImageControls.tsx'), 'utf8');
const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
assert.equal((result.diagnostics || []).filter(entry => entry.category === ts.DiagnosticCategory.Error).length, 0);
const helperModule = { exports: {} };
const helperCode = ts.transpileModule(fs.readFileSync(path.join(root, 'src/utils/mossImageOptions.ts'), 'utf8'),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 } }).outputText;
vm.runInNewContext(helperCode, { module: helperModule, exports: helperModule.exports });
const jsx = (type, props) => ({ type, props });
function controls({ arch = 'moss_image', value, schema = defaults, mode = 'txt2img' } = {}) {
  const submitted = [], errors = [];
  const module = { exports: {} };
  vm.runInNewContext(result.outputText, { module, exports: module.exports, require: name => {
    if (name === 'react/jsx-runtime') return { jsx, jsxs: jsx };
    if (name === 'react') return { useState: () => ['', error => errors.push(error)] };
    if (name === '@/contexts/StartupContext') return { useStartup: () => ({ modelInfo: { type: arch, main_blocks: 42 }, generationDefaults: { [mode]: { moss_image_options: schema } } }) };
    if (name === '@/utils/mossImageOptions') return helperModule.exports;
    throw Error(name);
  } });
  const view = module.exports.default({ value, mode, onChange: value => submitted.push(JSON.parse(JSON.stringify(value))) });
  const inputs = [];
  function visit(node) {
    if (Array.isArray(node)) return node.forEach(visit);
    if (!node || typeof node !== 'object') return;
    if (node.type === 'input') inputs.push(node);
    visit(node.props?.children);
  }
  visit(view);
  return { view, inputs, submitted, errors };
}

test('MOSS controls obtain all defaults from the served schema', () => {
  const { inputs } = controls();
  assert.equal(inputs.length, 8);
  assert.equal(inputs[0].props.defaultValue, defaults.max_sequence_length);
  assert.equal(inputs[1].props.defaultValue, defaults.shift);
  assert.equal(inputs[7].props.checked, defaults.fuse_qkv);
  assert.equal(inputs[5].props.defaultValue, defaults.uncond_skip_layers.join(','));
});
test('MOSS controls retain explicit shift and block choices', () => {
  const { inputs, submitted } = controls();
  inputs[1].props.onBlur({ target: { value: '2.5' } });
  assert.equal(submitted.at(-1).shift, 2.5);
  inputs[5].props.onBlur({ target: { value: '1,22' } });
  assert.deepEqual(submitted.at(-1).uncond_skip_layers, [1,22]);
  inputs[6].props.onBlur({ target: { value: '' } });
  assert.deepEqual(submitted.at(-1).slg_layers, []);
});
test('MOSS controls reject malformed, duplicate and out-of-depth layers', () => {
  const { inputs, submitted, errors } = controls();
  for (const value of ['1.5', '1,1', '42', '-1']) inputs[5].props.onBlur({ target: { value } });
  assert.equal(submitted.length, 0);
  assert.equal(errors.length, 4);
});
test('MOSS controls reject invalid numeric/window updates', () => {
  const { inputs, submitted } = controls({ value: { ...defaults, slg_start: 0.7 } });
  inputs[0].props.onBlur({ target: { value: '0' } });
  inputs[1].props.onBlur({ target: { value: 'NaN' } });
  inputs[4].props.onBlur({ target: { value: '0.2' } });
  assert.equal(submitted.length, 0);
});
test('MOSS controls are hidden for other models and wait for schema data', () => {
  assert.equal(controls({ arch: 'sdxl' }).view, null);
  assert.equal(controls({ schema: null }).inputs.length, 0);
});
for (const panel of ['Txt2Img', 'Img2Img', 'Inpaint', 'Outpaint']) {
  test(`${panel} retains MOSS state and clears it on a known foreign model switch`, () => {
    const body = fs.readFileSync(path.join(root, `src/components/generation/${panel}Panel.tsx`), 'utf8');
    assert.match(body, /moss_image_options: undefined/);
    assert(body.includes(`<MossImageControls mode="${panel.toLowerCase()}" value={params.moss_image_options}`));
    assert.match(body, /modelInfo\.type !== "moss_image"/);
    assert.match(body, /max=\{mossSwapMaximum \?\? currentModelInfo\?\.model_info\?\.generation_block_swap_max \?\? 29\}/);
    assert.match(body, /min=\{mossSwapMaximum === undefined \? 1 : 0\}/);
    assert.match(body, /value=\{params\.blocks_to_swap \?\? 20\}/);
    if (panel !== 'Outpaint') assert.match(body, /moss_image_options: mainParams\.moss_image_options/);
  });
}
test('all four multipart transports serialize MOSS options', () => {
  const body = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.equal(body.split('appendMossImageOptions(formData, paramsWithImages.moss_image_options)').length - 1, 4);
});
test('gallery replay and effective MOSS metadata remain reachable', () => {
  const body = fs.readFileSync(path.join(root, 'src/components/viewer/ImageGrid.tsx'), 'utf8');
  assert.match(body, /target\.moss_image_options/);
  assert.match(body, /selectedImage\.parameters\?\.moss_image_actual/);
});


test('MOSS streaming follows loaded depth and clears stale unsupported mode', () => {
  function normalize(info, initial) {
    let state = initial;
    const module = { exports: {} };
    vm.runInNewContext(result.outputText, { module, exports: module.exports, require: name => {
      if (name === 'react/jsx-runtime') return { jsx, jsxs: jsx };
      if (name === 'react') return { useEffect: effect => effect() };
      if (name === '@/contexts/StartupContext') return {};
      if (name === '@/utils/mossImageOptions') return helperModule.exports;
    throw Error(name);
    } });
    const maximum = module.exports.useMossImageBlockSwap(info, state, update => { state = update(state); });
    return { maximum, state };
  }
  const initial = { blocks_to_swap: 60, enable_block_swap: true, block_swap_h2d_only: true, prompt: 'keep me' };
  const bounded = normalize({ type: 'moss_image', main_blocks: 42 }, initial);
  assert.equal(bounded.maximum, 41);
  assert.equal(bounded.state.blocks_to_swap, 41);
  assert.equal(bounded.state.block_swap_h2d_only, false);
  assert.equal(bounded.state.prompt, initial.prompt);
  assert.equal(initial.blocks_to_swap, 60);
  const single = normalize({ type: 'moss_image', main_blocks: 1 }, initial);
  assert.equal(single.state.enable_block_swap, false);
  assert.equal(single.state.blocks_to_swap, 0);
  for (const info of [undefined, { type: 'sdxl', main_blocks: 42 }, { type: 'moss_image' }]) {
    const untouched = normalize(info, initial);
    assert.equal(untouched.maximum, undefined);
    assert.equal(untouched.state, initial);
  }
  const valid = { blocks_to_swap: 3, enable_block_swap: true };
  assert.equal(normalize({ type: 'moss_image', main_blocks: 42 }, valid).state, valid);
});

test('MOSS QKV checkbox preserves true, false and metadata/form roundtrip', () => {
  for (const flag of [true, false]) {
    const { inputs, submitted } = controls({ value: { fuse_qkv: flag } });
    assert.equal(inputs[7].props.checked, flag);
    inputs[7].props.onChange({ target: { checked: !flag } });
    assert.equal(submitted.at(-1).fuse_qkv, !flag);
    const saved = helperModule.exports.mossImageOptionsFromMetadata({ moss_image_actual: { options: { ...defaults, fuse_qkv: flag } } });
    const sent = new Map();
    helperModule.exports.appendMossImageOptions({ append: (key, value) => sent.set(key, value) }, saved);
    assert.equal(JSON.parse(sent.get('moss_image_options')).fuse_qkv, flag);
  }
  assert.equal(helperModule.exports.readMossImageOptions({ fuse_qkv: 'true' }), undefined);
});
