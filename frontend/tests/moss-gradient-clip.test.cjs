const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '../src/components/training');
const source = ts.createSourceFile('TrainingConfig.tsx', fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const variables = ['gradClipFactor','gradClipWarmup','gradProbe','gradSpikeFactor'];
const keys = ['fused_grad_clip_factor','fused_grad_clip_warmup_steps','per_parameter_grad_probe','grad_spike_log_factor'];
const definitions = {};
const controls = {};
function identifiers(node) {
  const result = new Set();
  function walk(part) { if (ts.isIdentifier(part)) result.add(part.text); ts.forEachChild(part,walk); }
  walk(node); return result;
}
function walk(node) {
  if (ts.isVariableDeclaration(node) && variables.includes(node.name.getText(source))) definitions[node.name.getText(source)] = node.initializer.getText(source);
  if ((ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) && node.tagName.getText(source)==='input') {
    const attrs = Object.fromEntries(node.attributes.properties.filter(ts.isJsxAttribute).map(attr=>[attr.name.text,attr.initializer]));
    const binding = attrs.value || attrs.checked;
    if (binding && ts.isJsxExpression(binding)) {
      const variable = variables.find(name=>identifiers(binding.expression).has(name));
      if (variable) controls[variable] = attrs;
    }
  }
  ts.forEachChild(node,walk);
}
walk(source);
const defaultsSource=ts.createSourceFile('definitions.tsx',fs.readFileSync(path.join(root,'trainingConfigDefinitions.tsx'),'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
let initialExpression;
function findDefaults(node) {
  if(ts.isVariableDeclaration(node) && node.name.getText(defaultsSource)==='DEFAULT_PARAMS') initialExpression=node.initializer.getText(defaultsSource);
  ts.forEachChild(node,findDefaults);
}
findDefaults(defaultsSource);assert.ok(initialExpression);
const initialContext={};
vm.runInNewContext(compile(`result=${initialExpression};`),initialContext);
const initialParams=initialContext.result;
function compile(text) { return ts.transpileModule(text,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2020}}).outputText; }
function evaluate(variable, params, defaults, event, action) {
  const attrs=controls[variable];assert.ok(attrs,variable);
  const body = variables.map(name=>`const ${name}=${definitions[name]};`).join('\n');
  const commits=[];
  const context={params:{...params},trainingDefaults:defaults,event,updateParam:(key,value)=>{context.params[key]=value;commits.push([key,value]);}};
  const expression=attr=>attrs[attr]?.expression?.getText(source);
  const value=expression('value') || expression('checked');
  vm.runInNewContext(compile(body+`\nresult={value:(${value}),disabled:(${expression('disabled')})};`+(action?`\n(${expression(action)})(event);`:'')),context);
  return {result:context.result,params:context.params,commits};
}
const served={fused_grad_clip_factor:.25,fused_grad_clip_warmup_steps:37,per_parameter_grad_probe:true,grad_spike_log_factor:2.5};
for (const [index,variable] of variables.entries()) {
  test(`${variable} waits for served defaults`,()=>{
    const {result}=evaluate(variable,initialParams,null);
    assert.equal(result.disabled,true);assert.equal(result.value,index===2?false:'');
  });
  test(`${variable} uses custom served defaults`,()=>{
    const {result}=evaluate(variable,{},served);
    assert.equal(result.disabled,false);assert.equal(result.value,served[keys[index]]);
  });
  test(`${variable} preserves restored falsy values`,()=>{
    const explicit=index===2?false:index===1?1:0;
    const {result}=evaluate(variable,{[keys[index]]:explicit},served);
    assert.equal(result.value,explicit);assert.equal(result.disabled,false);
  });
  if (index!==2) test(`${variable} clearing returns to served default`,()=>{
    const changed=evaluate(variable,{[keys[index]]:17},served,{target:{value:''}},'onBlur');
    assert.deepEqual(changed.commits,[[keys[index],undefined]]);
    assert.equal(evaluate(variable,changed.params,served).result.value,served[keys[index]]);
  });
}
test('probe can commit false against a true served default',()=>{
  const changed=evaluate('gradProbe',{},served,{target:{checked:false}},'onChange');
  assert.deepEqual(changed.commits,[['per_parameter_grad_probe',false]]);
  assert.equal(evaluate('gradProbe',changed.params,served).result.value,false);
});
test('clip warmup matches the API positive range',()=>assert.equal(controls.gradClipWarmup.min.text,'1'));
test('all four options survive preset and request transport',()=>{
  const context={exports:{}};
  vm.runInNewContext(compile(fs.readFileSync(path.join(root,'trainingParams.ts'),'utf8')),context);
  const values={fused_grad_clip_factor:0,fused_grad_clip_warmup_steps:1,per_parameter_grad_probe:false,grad_spike_log_factor:0};
  for (const output of [context.exports.presetConfigToParams(values),context.exports.passThroughParams(values)]) {
    for (const key of keys) assert.equal(output[key],values[key]);
  }
});
