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

test('served Iris runtime formats match selectable and retained values', () => {
  assert.equal(JSON.stringify(helpers.unetQuantizationOptions(caps, 'iris_3b').map(o => o.value)),
    JSON.stringify(['none', 'fp8_e4m3fn', 'fp8_e5m2', 'int8']));
  for (const value of ['int8', 'fp8_e4m3fn', 'fp8_e5m2']) {
    assert.equal(helpers.normalizeUnetQuantization(caps, 'iris_3b', value), value);
    assert.equal(helpers.archSupportsFeature(caps, 'iris_3b', 'unet_quantization', value), true);
  }
  assert.equal(helpers.archSupportsFeature(caps, 'iris_3b', 'unet_quantization', 'nf4'), false);
  assert.equal(helpers.normalizeUnetQuantization(caps, 'iris_3b', 'nf4'), null);
});
test('all image panels expose the native lifetime notice without mixed-INT8 claims', () => {
  const notice = load('../src/components/generation/IrisRuntimeQuantizationNotice.tsx', {
    'react/jsx-runtime': { jsx(type, props) { return { type, props }; }, jsxs(type, props) { return { type, props }; } },
  }).default;
  for (const value of ['int8', 'fp8_e4m3fn', 'fp8_e5m2']) {
    assert.match(text(notice({ arch: 'iris_3b', value })), /Reload the original model/);
    assert.match(text(notice({ arch: 'iris_3b', value })), /keep their stored format/);
  }
  assert.equal(notice({ arch: 'iris_3b', value: null }), null);
  assert.equal(notice({ arch: 'anima', value: 'int8' }), null);
  for (const panel of ['Txt2ImgPanel', 'Img2ImgPanel', 'InpaintPanel', 'OutpaintPanel']) {
    const file = fs.readFileSync(path.resolve(__dirname, `../src/components/generation/${panel}.tsx`), 'utf8');
    const ast = ts.createSourceFile(panel + '.tsx', file, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    assert.equal(ast.parseDiagnostics.length, 0, panel);
    assert.match(file, /<IrisRuntimeQuantizationNotice/);
    assert.match(file, /<IrisTextEncoderQuantizationSelect/);
    assert.match(file, /textValue=\{params.text_encoder_quantization \?\? null\}/);
    assert.match(file, /!isIrisGeneration && params.unet_quantization === "int8"/);
    assert.match(file, /!isIrisGeneration && params.unet_quantization &&/);
    assert.match(file, /unetQuantizationOptions\(archCapabilities/);
  }
});

test('Iris text FP8 selector uses served capabilities and serializes None', () => {
  const selector = load('../src/components/generation/IrisTextEncoderQuantizationSelect.tsx', {
    '../common/Select': { default: Select },
    '../../utils/archConstraints': helpers,
    'react/jsx-runtime': { jsx(type, props) { return { type, props }; }, jsxs(type, props) { return { type, props }; } },
  }).default;
  const changes = [];
  const tree = selector({ arch: 'iris_3b', capabilities: caps, value: 'fp8_e5m2', onChange(v) { changes.push(v); } });
  assert.equal(tree.props.value, 'fp8_e5m2');
  assert.equal(JSON.stringify(tree.props.options.map(o => o.value)), JSON.stringify(['none','fp8_e4m3fn','fp8_e5m2']));
  for (const value of ['fp8_e4m3fn','fp8_e5m2','none']) tree.props.onChange({ target: { value } });
  assert.equal(JSON.stringify(changes),JSON.stringify(['fp8_e4m3fn','fp8_e5m2',null]));
  assert.equal(selector({arch:'iris_3b',capabilities:null,onChange(){}}),null);
  assert.equal(selector({arch:'anima',capabilities:caps,onChange(){}}),null);
  const notice = load('../src/components/generation/IrisRuntimeQuantizationNotice.tsx', {
    'react/jsx-runtime': { jsx(type, props) { return { type, props }; }, jsxs(type, props) { return { type, props }; } },
  }).default;
  for (const value of ['fp8_e4m3fn','fp8_e5m2']) {
    assert.match(text(notice({arch:'iris_3b',textValue:value})),/Qwen3-VL text encoder FP8/);
    assert.match(text(notice({arch:'iris_3b',textValue:value})),/weight-only dequantized/);
  }
});

test('served Spectrum support reaches all Iris image-panel acceleration paths', () => {
  assert.equal(helpers.archSupportsFeature(caps,'iris_3b','spectrum'),true);
  assert.equal(helpers.archSupportsFeature(caps,'iris_3b','fbcache'),true);
  for (const panel of ['Txt2ImgPanel','Img2ImgPanel','InpaintPanel','OutpaintPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${panel}.tsx`),'utf8');
    assert.match(file,/const supportsSpectrum = archSupportsFeature\(archCapabilities, [^,]+, "spectrum"\)/);
    assert.match(file,/supportsSpectrum &&/);
    assert.match(file,/const supportsFbcache = archSupportsFeature\(archCapabilities, [^,]+, "fbcache"\)/);
    assert.match(file,/supportsFbcache &&/);
    assert.match(file,/spectrum_enable/);
    assert.equal(ts.createSourceFile(panel+'.tsx',file,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  }
});

test('Iris block-swap settings follow loaded execution-unit bounds in all panels', () => {
  assert.equal(helpers.archSupportsFeature(caps,'iris_3b','block_swap'),true);
  for (const [arch,max,enabled,count,wantEnabled,wantCount] of [
    ['iris_3b',27,true,29,true,27], ['iris_3b',2,true,20,true,2],
    ['iris_3b',0,true,20,false,0], ['iris_3b',27,false,20,false,20],
    ['iris_3b',undefined,true,29,true,29], ['anima',2,true,29,true,29],
  ]) {
    const result=helpers.normalizeIrisGenerationSwap(arch,max,enabled,count);
    assert.equal(result.enable_block_swap,wantEnabled);
    assert.equal(result.blocks_to_swap,wantCount);
  }
  for (const panel of ['Txt2ImgPanel','Img2ImgPanel','InpaintPanel','OutpaintPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${panel}.tsx`),'utf8');
    assert.match(file,/normalizeIrisGenerationSwap\(currentModelInfo/);
    assert.match(file,/max=\{mossSwapMaximum \?\? currentModelInfo\?\.model_info\?\.generation_block_swap_max \?\? 29\}/);
    assert.match(file,/generation_block_swap_max !== 0 &&/);
  }
});

test('served Iris style support reaches common selector and all image operation paths', () => {
  assert.equal(helpers.archSupportsFeature(caps,'iris_3b','style_transfer'),true);
  const selector=fs.readFileSync(path.resolve(__dirname,'../src/components/common/ControlNetSelector.tsx'),'utf8');
  assert.match(selector,/conditionalStyleOnly = mingNativeConditioning \|\| irisNativeConditioning/);
  assert.match(selector,/disabled=\{disabled \|\| conditionalStyleOnly \|\| !generationDefaults\?\.style_transfer\}/);
  assert.doesNotMatch(selector,/!irisNativeConditioning && <Button/);
  assert.match(selector,/modelInfo\?\.generation_style_block_max/);
  assert.match(selector,/style_rope_offset: 0/);
  assert.match(selector,/reference pass per active image per evaluation/);
  assert.equal(ts.createSourceFile('ControlNetSelector.tsx',selector,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  const api=fs.readFileSync(path.resolve(__dirname,'../src/utils/api.ts'),'utf8');
  for (const operation of ['txt2img','img2img','inpaint','outpaint']) {
    assert.ok(api.includes(`loadControlNetImages(params.controlnets, "${operation}_controlnet_collapsed")`));
  }
  assert.match(api,/style_rope_offset\?: number/);
});


test('Iris Reference Guide uses served defaults, source reuse and common image transport', () => {
  const file=fs.readFileSync(path.resolve(__dirname,'../src/components/common/ControlNetSelector.tsx'),'utf8');
  assert.match(file,/generationDefaults\?\.reference_guide/);
  assert.match(file,/irisNativeConditioning && cn\.is_reference_guide/);
  assert.match(file,/!hideImageInput && !\(irisNativeConditioning && cn\.use_input_image\)/);
  assert.match(file,/alt="Generation input reference"/);
  assert.match(file,/Reference Guide blends ordered RGB trajectories/);
  assert.match(file,/cn\.is_reference_guide && !mingNativeConditioning && !mossNativeConditioning \? -2/);
  assert.doesNotMatch(file,/Reference Guide, independent Style Guidance/);
  assert.equal(ts.createSourceFile('ControlNetSelector.tsx',file,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
});


test('Iris native RGB loop notice and existing passthrough transport reach both panels', () => {
  const notice=load('../src/components/generation/IrisPixelLoopNotice.tsx', {
    'react/jsx-runtime': { jsx(type,props){return {type,props};},jsxs(type,props){return {type,props};} },
  }).default;
  assert.match(text(notice({arch:'iris_3b'})),/full RGB precision/);
  assert.match(text(notice({arch:'iris_3b'})),/Final step only with Resize Float RGB/);
  assert.equal(notice({arch:'anima'}),null);
  for (const panel of ['Txt2ImgPanel','Img2ImgPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${panel}.tsx`),'utf8');
    assert.match(file,/<IrisPixelLoopNotice arch=\{currentModelInfo\?\.model_info\?\.type\}/);
    assert.match(file,/supportsLatentPassthrough: true/);
    assert.equal(ts.createSourceFile(panel+'.tsx',file,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  }
  const loop=fs.readFileSync(path.resolve(__dirname,'../src/components/generation/LoopGenerationPanel.tsx'),'utf8');
  assert.match(loop,/arch === "iris_3b" \? "Resize Float RGB"/);
  assert.match(loop,/Save RGB at every step/);
  assert.equal(ts.createSourceFile('LoopGenerationPanel.tsx',loop,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  const api=fs.readFileSync(path.resolve(__dirname,'../src/utils/api.ts'),'utf8');
  assert.match(api,/formData\.append\("input_latent_id", effectiveLatentId\)/);
});


test('Iris loop condition preparation preserves native source reuse and style-image fallback', () => {
  const loop=load('../src/utils/loopGenerationInheritance.ts',{});
  const controls=[{model_path:'control',useLoopImage:true,image_base64:'stale'},
    {model_path:'guide',is_reference_guide:true,useLoopImage:true},
    {model_path:'style',is_style_transfer:true,image_base64:'reference'}];
  const original=JSON.stringify(controls);
  const native=loop.prepareIrisLoopConditions('iris_3b',controls);
  assert.equal(native.needsImage,false);
  assert.equal(native.conditions[0].use_input_image,true);
  assert.equal(native.conditions[0].image_base64,undefined);
  assert.equal(native.conditions[1].use_input_image,true);
  assert.equal(native.conditions[2].image_base64,'reference');
  assert.equal(JSON.stringify(controls),original);
  assert.equal(loop.prepareIrisLoopConditions('sdxl',controls).conditions,controls);
  assert.equal(loop.prepareIrisLoopConditions('sdxl',controls).needsImage,true);
  const style=loop.prepareIrisLoopConditions('iris_3b',[{is_style_transfer:true,useLoopImage:true}]);
  assert.equal(style.needsImage,true);
  for (const needsImage of [false,true]) {
    const result=loop.computeLoopDecodeDirective({decodeMode:'final-only',isFinalStep:false,resizeMode:needsImage?'image':'latent',supportsLatentPassthrough:true});
    assert.equal(result.loop_decode,needsImage?'cheap':'none');
    assert.equal(result.skip_gallery,needsImage);
  }
  for (const panel of ['Txt2ImgPanel','Img2ImgPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${panel}.tsx`),'utf8');
    assert.match(file,/firstNeedsImage \? "image" : "latent"/);
    assert.match(file,/nextNeedsImage \? "image" : stepParams\.resize_mode/);
    assert.match(file,/stepParams\.controlnets = preparedConditions\.conditions/);
  }
});


test('loaded Iris axis geometry rounds editing, enqueue and both scale hand-offs', () => {
  const loop=load('../src/utils/loopGenerationInheritance.ts',{});
  for (const dimensions of [{width:4,height:4},{width:16,height:32},{width:32,height:16}]) {
    assert.deepEqual(JSON.parse(JSON.stringify(loop.irisLoopDimensionMultiples('iris_3b',dimensions))),dimensions);
    for (const multiple of [dimensions.width,dimensions.height]) {
      for (const value of [1,72,1031,1024*1.1]) {
        const actual=loop.roundLoopDimension(value,multiple);
        assert.equal(actual%multiple,0);
        assert.equal(actual,Math.max(multiple,Math.round(value/multiple)*multiple));
      }
    }
    loop.validateFrozenIrisLoopGeometry(dimensions,{type:'iris_3b',generation_dimension_multiples:dimensions});
    assert.throws(()=>loop.validateFrozenIrisLoopGeometry(dimensions,{type:'iris_3b',generation_dimension_multiples:{width:dimensions.width*2,height:dimensions.height}}),/Requeue/);
  }
  for (const bad of [undefined,{width:0,height:16},{width:16,height:NaN},{width:Infinity,height:8},{width:4,height:1.5}]) assert.throws(()=>loop.irisLoopDimensionMultiples('iris_3b',bad),/geometry/);
  assert.equal(loop.irisLoopDimensionMultiples('sdxl',undefined),undefined);
  assert.equal(loop.roundLoopDimension(1126.4),1126);
  assert.equal(loop.roundLoopDimension(23.6,16),16);
  for (const bad of [0,-1,NaN,Infinity]) assert.throws(()=>loop.roundLoopDimension(bad,16));
  loop.validateFrozenIrisLoopGeometry(undefined,{type:'sdxl'});
  assert.throws(()=>loop.validateFrozenIrisLoopGeometry({width:16,height:16},{type:'sdxl'}),/Requeue/);
  const component=fs.readFileSync(path.resolve(__dirname,'../src/components/generation/LoopGenerationPanel.tsx'),'utf8');
  assert.doesNotMatch(component,/roundToMultipleOf8/);
  assert.match(component,/step=\{widthStep\}/);
  assert.match(component,/step=\{heightStep\}/);
  assert.match(component,/roundDimension\(raw, field\)/);
  assert.equal(ts.createSourceFile('Loop.tsx',component,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  for (const panel of ['Txt2ImgPanel','Img2ImgPanel','InpaintPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${panel}.tsx`),'utf8');
    assert.match(file,/stepWidth = roundLoopDimension\(stepWidth, dimensionMultiples\.width\)/);
    assert.doesNotMatch(file,/stepWidth = Math.round\(mainParams.width \* \(step.scale/);
    assert.match(file,/dimensionMultiples=\{currentModelInfo/);
    assert.match(file,/loopStepConfig: \{\s+dimensionMultiples,/);
    assert.equal(ts.createSourceFile(panel+'.tsx',file,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  }
  const queue=fs.readFileSync(path.resolve(__dirname,'../src/components/generation/GenerationQueueProcessor.tsx'),'utf8');
  assert.match(queue,/roundLoopDimension\(currentWidth \* scale, nextStepConfig\.dimensionMultiples\?\.width\)/);
  assert.match(queue,/roundLoopDimension\(size\.width \* stepConfig!\.scale!, stepConfig!\.dimensionMultiples\?\.width\)/);
  assert.equal((queue.match(/validateFrozenIrisLoopGeometry\(item\.loopStepConfig/g)||[]).length,2);
  assert.equal(ts.createSourceFile('Queue.tsx',queue,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
});


test('served Iris compile capability and rendered notice reach every image panel', () => {
  assert.equal(helpers.archSupportsFeature(caps,'iris_3b','use_torch_compile'),true);
  assert.equal(helpers.archSupportsFeature(caps,'anima','use_torch_compile'),false);
  const notice=load('../src/components/generation/IrisCompileNotice.tsx',{
    'react/jsx-runtime': {jsx(type,props){return {type,props};},jsxs(type,props){return {type,props};}},
  }).default;
  const message=text(notice());
  assert.match(message,/main and pixel blocks/);
  assert.match(message,/recompilation/);
  assert.match(message,/CUDA graphs are disabled/);
  assert.match(message,/generation warnings/);
  assert.doesNotMatch(message,/1.3|2x faster/);
  for (const name of ['Txt2ImgPanel','Img2ImgPanel','InpaintPanel','OutpaintPanel']) {
    const file=fs.readFileSync(path.resolve(__dirname,`../src/components/generation/${name}.tsx`),'utf8');
    assert.match(file,/import IrisCompileNotice/);
    assert.match(file,/<IrisCompileNotice/);
    assert.match(file,/use_torch_compile: false/);
    assert.match(file,/use_torch_compile: e.target.checked/);
    assert.equal(ts.createSourceFile(name+'.tsx',file,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX).parseDiagnostics.length,0);
  }
  const api=fs.readFileSync(path.resolve(__dirname,'../src/utils/api.ts'),'utf8');
  assert.ok((api.match(/formData.append\("use_torch_compile"/g)||[]).length>=4);
});
