const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const text = fs.readFileSync(path.resolve(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8');
const source = ts.createSourceFile('TrainingConfig.tsx', text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const selects = {};
function find(node) {
  if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'select') {
    for (const prop of node.openingElement.attributes.properties) {
      if (ts.isJsxAttribute(prop) && prop.name.getText(source) === 'value' && prop.initializer?.expression) {
        const name = prop.initializer.expression.getText(source);
        if (['controlnetType', 'conditioningMode'].includes(name)) selects[name] = node.getText(source);
      }
    }
  }
  ts.forEachChild(node, find);
}
find(source);
function render(name, iris, mode = 'preprocessor') {
  assert.ok(selects[name]); const updates = [];
  const scope = { exports: {}, controlnetType: 'lllite', conditioningMode: mode, isIris3BModel: iris, isMossImageModel: false,
    updateParam: (...args) => updates.push(args), require: () => ({ jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) }) };
  const compiled = ts.transpileModule('exports.tree = ' + selects[name] + ';', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
  assert.deepEqual(compiled.diagnostics, []); vm.runInNewContext(compiled.outputText, scope);
  return { tree: scope.exports.tree, updates };
}
test('Iris type choices expose native Standard and LLLite', () => {
  const { tree } = render('controlnetType', true, 'outpaint');
  const options = tree.props.children;
  assert.equal(options[0].props.disabled, false); assert.equal(options[1].props.disabled, false);
  assert.match(options[0].props.children, /Native Iris Standard DiT/);
  assert.match(options[1].props.children.join(''), /Native Iris LLLite/);
});
test('Iris selecting outpaint preserves its four-channel LLLite', () => {
  const h = render('conditioningMode', true); h.tree.props.onChange({ target: { value: 'outpaint' } });
  assert.deepEqual(JSON.parse(JSON.stringify(h.updates)), [['conditioning_mode', 'outpaint'], ['condition_preprocessors', []]]);
});
test('legacy selecting outpaint keeps the required Standard transition', () => {
  const h = render('conditioningMode', false); h.tree.props.onChange({ target: { value: 'outpaint' } });
  assert.deepEqual(h.updates, [['conditioning_mode', 'outpaint'], ['controlnet_type', 'standard']]);
  assert.equal(render('controlnetType', false, 'outpaint').tree.props.children[1].props.disabled, true);
});
test('Iris conditioning choice describes both paired references and source processing', () => {
  const h = render('conditioningMode', true);
  assert.equal(h.tree.props.children[0].props.children, 'Paired reference / source preprocessing');
});

function defaults(params, schemaTrainingDefaults) {
  const wanted = ['controlnetType', 'controlnetInitFromUnet', 'llliteConditioningChannels', 'llliteRank'];
  const declarations = [];
  function visit(node) {
    if (ts.isVariableDeclaration(node) && wanted.includes(node.name.getText(source))) declarations.push('const ' + node.getText(source) + ';');
    ts.forEachChild(node, visit);
  }
  visit(source); assert.equal(declarations.length, wanted.length);
  const scope = { params, schemaTrainingDefaults, exports: {} };
  const compiled = ts.transpileModule(declarations.join('\n') + '\nexports.result = { ' + wanted.join(',') + ' };', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }, reportDiagnostics: true });
  assert.deepEqual(compiled.diagnostics, []); vm.runInNewContext(compiled.outputText, scope);
  return JSON.parse(JSON.stringify(scope.exports.result));
}
test('control and dimension fallback values come from schema defaults', () => {
  assert.deepEqual(defaults({}, { controlnet_type: 'lllite', controlnet_init_from_unet: false, lllite_conditioning_channels: 5, lllite_rank: 3 }),
    { controlnetType: 'lllite', controlnetInitFromUnet: false, llliteConditioningChannels: 5, llliteRank: 3 });
});
test('restored values survive schema defaults and missing defaults invent no values', () => {
  assert.deepEqual(defaults({ controlnet_type: 'standard', controlnet_init_from_unet: true, lllite_conditioning_channels: 9, lllite_rank: 7 },
    { controlnet_type: 'lllite', lllite_rank: 3 }), { controlnetType: 'standard', controlnetInitFromUnet: true, llliteConditioningChannels: 9, llliteRank: 7 });
  assert.deepEqual(defaults({}, null), {});
});

let processorEffect;
function findEffect(node) {
  if (ts.isCallExpression(node) && node.expression.getText(source) === 'useEffect' && node.arguments[0]?.getText(source).includes('getAvailablePreprocessors')) processorEffect = node.arguments[0].getText(source);
  ts.forEachChild(node, findEffect);
}
findEffect(source); assert.ok(processorEffect);
function processorLookup(iris = true, ready = true) {
  let resolve, reject; const pending = new Promise((yes, no) => { resolve = yes; reject = no; });
  const names = [], errors = []; let calls = 0;
  const scope = { exports: {}, isIris3BModel: iris, isMossImageModel: false, capabilitiesReady: ready,
    getAvailablePreprocessors: () => { calls++; return pending; },
    setNativeConditionProcessors: value => names.push(JSON.parse(JSON.stringify(value))),
    setNativeConditionProcessorError: value => errors.push(value) };
  const compiled = ts.transpileModule('exports.cleanup = (' + processorEffect + ')();', { compilerOptions: { target: ts.ScriptTarget.ES2020 } });
  vm.runInNewContext(compiled.outputText, scope);
  return { names, errors, resolve, reject, cleanup: scope.exports.cleanup, get calls() { return calls; } };
}
const flushLookup = () => new Promise(resolve => setImmediate(resolve));
test('native processor choices come from the backend inventory', async () => {
  const h = processorLookup(); h.resolve({ preprocessors: [{ id: 'canny' }, { id: 'scribble_pidinet' }] }); await flushLookup();
  assert.deepEqual(h.names, [['canny', 'scribble_pidinet']]); assert.deepEqual(h.errors, [null]);
});
test('processor lookup waits for backend capabilities and native architecture', () => {
  assert.equal(processorLookup(false).calls, 0); assert.equal(processorLookup(true, false).calls, 0);
});
test('processor lookup failure is visible', async () => {
  const h = processorLookup(); h.reject(new Error('backend unavailable')); await flushLookup(); assert.match(h.errors[1], /backend unavailable/);
});
test('late lookup result and error cannot update after unmount', async () => {
  const success = processorLookup(); success.cleanup(); success.resolve({ preprocessors: [{ id: 'canny' }] }); await flushLookup(); assert.deepEqual(success.names, []);
  const failure = processorLookup(); failure.cleanup(); failure.reject(new Error('late')); await flushLookup(); assert.deepEqual(failure.errors, [null]);
});


test('native Standard selection submits its public type without changing conditioning', () => {
  const h = render('controlnetType', true, 'outpaint');
  h.tree.props.onChange({ target: { value: 'standard' } });
  assert.deepEqual(h.updates, [['controlnet_type', 'standard']]);
});


let conditionDimensions;
function findConditionDimensions(node) {
  if (ts.isJsxExpression(node) && node.expression?.getText(source).includes('controlnetType === "lllite" || isIris3BModel')) conditionDimensions = node.expression.getText(source);
  ts.forEachChild(node, findConditionDimensions);
}
findConditionDimensions(source); assert.ok(conditionDimensions);
function dimensions(kind) {
  const updates = []; const scope = { exports: {}, controlnetType: kind, isIris3BModel: true,
    llliteConditioningChannels: 5, llliteRank: 3, schemaTrainingDefaults: { lllite_conditioning_channels: 5, lllite_rank: 3 },
    updateParam: (...args) => updates.push(args), require: () => ({ jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) }) };
  const compiled = ts.transpileModule('exports.tree = ' + conditionDimensions + ';', { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2020 } });
  vm.runInNewContext(compiled.outputText, scope);
  function nodes(tree) { if (!tree || typeof tree !== 'object') return []; if (Array.isArray(tree)) return tree.flatMap(nodes); return [tree, ...nodes(tree.props?.children)]; }
  return { inputs: nodes(scope.exports.tree).filter(node => node.type === 'input'), updates };
}
test('native Standard exposes encoder width and omits the low-rank field', () => {
  const standard = dimensions('standard'); assert.equal(standard.inputs.length, 1); assert.equal(standard.inputs[0].props.value, 5);
  standard.inputs[0].props.onChange({ target: { value: '9' } }); assert.deepEqual(standard.updates, [['lllite_conditioning_channels', 9]]);
  const lowrank = dimensions('lllite'); assert.equal(lowrank.inputs.length, 2); assert.equal(lowrank.inputs[1].props.value, 3);
});


function blockSwapHelp(method, kind) {
  let paragraph;
  function scan(node) {
    if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'p'
        && node.getText(source).includes('Counts trunk blocks followed by Pixel-head blocks')) paragraph = node.getText(source);
    ts.forEachChild(node, scan);
  }
  scan(source); assert.ok(paragraph);
  const scope = { exports: {}, trainingMethod: method, controlnetType: kind,
    require: () => ({ jsx: (type, props) => ({ type, props }), jsxs: (type, props) => ({ type, props }) }) };
  const compiled = ts.transpileModule('exports.tree = ' + paragraph + ';', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
  assert.deepEqual(compiled.diagnostics, []); vm.runInNewContext(compiled.outputText, scope);
  return JSON.stringify(scope.exports.tree);
}

test('Iris Standard control swap help requires grouped or fused branch updates', () => {
  const help = blockSwapHelp('controlnet', 'standard');
  assert.match(help, /streams both the frozen base and its independent branch/);
  assert.match(help, /choose optimizer groups or a fused-backward optimizer/);
});
test('Iris LLLite swap help explains resident optimizer parameters', () => {
  assert.match(blockSwapHelp('controlnet', 'lllite'), /regular optimizers can use zero groups/);
});
test('Iris non-control swap help retains the fused update requirement', () => {
  const help = blockSwapHelp('full_finetune', 'standard');
  assert.match(help, /A fused optimizer update path is required/);
  assert.doesNotMatch(help, /Standard streams both/);
});

let geometryNotice;
function findGeometryNotice(node) {
  if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === 'div'
    && node.getText(source).startsWith('<div className={`text-xs rounded p-2 border ${isIris3BModel || outpaintGeometryAligned')) geometryNotice = node.getText(source);
  ts.forEachChild(node, findGeometryNotice);
}
findGeometryNotice(source); assert.ok(geometryNotice);
function geometryHelp(iris) {
  const scope = { exports: {}, isIris3BModel: iris, isMossImageModel: false, outpaintGeometryAligned: false, bucketStrategy: 'crop', params: { crop_augment_enable: true },
    require: () => ({ jsx: (tag, props) => ({ tag, props }), jsxs: (tag, props) => ({ tag, props }) }) };
  vm.runInNewContext(ts.transpileModule('exports.result = (' + geometryNotice + ');', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }
  }).outputText, scope);
  return scope.exports.result;
}
test('Iris outpaint help admits native Standard/LLLite crop geometry', () => {
  const result = geometryHelp(true);
  assert.match(result.props.className, /border-gray/);
  assert.match(JSON.stringify(result), /exact transformed target RGB/);
  assert.doesNotMatch(JSON.stringify(result), /will fail training at startup/);
});
test('legacy outpaint help keeps crop alignment restriction', () => {
  const result = geometryHelp(false);
  assert.match(result.props.className, /border-yellow/);
  assert.match(JSON.stringify(result), /will fail training at startup/);
});

let treadGate, treadInput;
function findTread(node) {
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken
    && node.getText(source).startsWith('!tokenRoutingUnsupported &&')
    && ts.isParenthesizedExpression(node.right) && ts.isJsxElement(node.right.expression)) treadGate = node.left.getText(source);
  if (ts.isJsxSelfClosingElement(node) && node.tagName.getText(source) === 'input'
    && node.getText(source).includes('checked={Boolean(params.tread_enable')) treadInput = node.getText(source);
  ts.forEachChild(node, findTread);
}
findTread(source); assert.ok(treadGate); assert.ok(treadInput);
for (const [method, iris, unsupported, expected] of [
  ['controlnet', true, false, true], ['controlnet', false, false, false],
  ['lora', true, false, true], ['full_finetune', true, false, true],
  ['controlnet', true, true, false], ['relora', true, false, false],
]) {
  test(`TREAD visibility ${method} Iris=${iris} refused=${unsupported}`, () => {
    assert.equal(vm.runInNewContext(treadGate, { trainingMethod: method, isIris3BModel: iris, isMossImageModel: false,
      tokenRoutingUnsupported: unsupported }), expected);
  });
}
test('Iris Control TREAD toggle persists its checked value', () => {
  const updates = []; const scope = { exports: {}, params: { tread_enable: false },
    schemaTrainingDefaults: { tread_enable: false }, updateParam: (...args) => updates.push(args),
    require: () => ({ jsx: (tag, props) => ({ tag, props }) }) };
  vm.runInNewContext(ts.transpileModule('exports.result = (' + treadInput + ');', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX }
  }).outputText, scope);
  assert.equal(Boolean(scope.exports.result.props.disabled), false);
  scope.exports.result.props.onChange({ target: { checked: true } });
  assert.deepEqual(updates, [['tread_enable', true]]);
});

let depthGate;
function findDepth(node) {
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken
    && node.getText(source).startsWith('!stochasticDepthUnsupported &&')
    && ts.isParenthesizedExpression(node.right) && ts.isJsxElement(node.right.expression)) depthGate = node.left.getText(source);
  ts.forEachChild(node, findDepth);
}
findDepth(source); assert.ok(depthGate);
for (const [method, iris, unsupported, expected] of [
  ['controlnet', true, false, true], ['controlnet', false, false, false],
  ['lora', true, false, true], ['full_finetune', true, false, true],
  ['controlnet', true, true, false], ['relora', true, false, false],
]) {
  test(`Stochastic depth visibility ${method} Iris=${iris} refused=${unsupported}`, () => {
    assert.equal(vm.runInNewContext(depthGate, { trainingMethod: method, isIris3BModel: iris, isMossImageModel: false,
      stochasticDepthUnsupported: unsupported }), expected);
  });
}

let foldedGate;
function findFolded(node) {
  if (ts.isBinaryExpression(node) && node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken
    && node.getText(source).startsWith('!foldedBlockskipUnsupported &&')
    && ts.isParenthesizedExpression(node.right) && ts.isJsxElement(node.right.expression)) foldedGate = node.left.getText(source);
  ts.forEachChild(node, findFolded);
}
findFolded(source); assert.ok(foldedGate);
for (const [method, iris, unsupported, expected] of [
  ['controlnet', true, false, true], ['controlnet', false, false, false],
  ['lora', true, false, true], ['full_finetune', true, false, true],
  ['controlnet', true, true, false], ['relora', true, false, false],
]) {
  test(`Folded BlockSkip visibility ${method} Iris=${iris} refused=${unsupported}`, () => {
    assert.equal(vm.runInNewContext(foldedGate, { trainingMethod: method, isIris3BModel: iris, isMossImageModel: false,
      foldedBlockskipUnsupported: unsupported }), expected);
  });
}
