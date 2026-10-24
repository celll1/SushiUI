const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

function load(relative, stubs={}) {
  const filename=path.resolve(__dirname,'../src',relative);
  const compiled=ts.transpileModule(fs.readFileSync(filename,'utf8'),{compilerOptions:{
    module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2020,jsx:ts.JsxEmit.ReactJSX}}).outputText;
  const m=new Module(filename,module);m.filename=filename;m.paths=Module._nodeModulePaths(path.dirname(filename));
  const base=m.require.bind(m);
  m.require=id=>Object.hasOwn(stubs,id)?stubs[id]:base(id);
  m._compile(compiled,filename);
  return m.exports;
}

test('CNN epsilon retains numeric/null values across request and presets',()=>{
  const helpers=load('components/training/trainingParams.ts');
  for (const value of [1e-12,1e-10,null]) {
    const restored=helpers.presetConfigToParams({multiscale_optimizer_epsilon:value});
    assert.equal(restored.multiscale_optimizer_epsilon,value);
    assert.equal(helpers.passThroughParams(restored).multiscale_optimizer_epsilon,value);
  }
  assert.equal(helpers.presetConfigToParams({multiscaleOptimizerEpsilon:'1e-12'}).multiscale_optimizer_epsilon,1e-12);
  assert.equal(helpers.presetConfigToParams({multiscale_optimizer_epsilon:''}).multiscale_optimizer_epsilon,null);
  assert.equal(helpers.passThroughParams({}).multiscale_optimizer_epsilon,undefined);
});

test('CNN epsilon toggle restores inherited epsilon and clears explicitly',()=>{
  const Component=load('components/training/MultiscaleEpsilonInput.tsx',{'../common/NumberInput':{default:()=>null}}).default;
  const changes=[];
  const off=Component({value:null,inheritedEpsilon:1e-8,onChange:v=>changes.push(v)});
  const checkbox=off.props.children[0].props.children[0];
  assert.equal(checkbox.props.checked,false);
  checkbox.props.onChange({target:{checked:true}});
  const on=Component({value:1e-12,inheritedEpsilon:1e-8,onChange:v=>changes.push(v)});
  on.props.children[0].props.children[0].props.onChange({target:{checked:false}});
  const number=on.props.children[1];
  assert.equal(number.props.value,1e-12);
  number.props.onCommit(1e-10);
  number.props.onCommit(Infinity);
  assert.deepEqual(changes,[1e-8,null,1e-10]);
});


test('unsupported mode still permits clearing an existing epsilon override',()=>{
  const Component=load('components/training/MultiscaleEpsilonInput.tsx',{'../common/NumberInput':{default:()=>null}}).default;
  const changes=[];
  const tree=Component({value:1e-12,inheritedEpsilon:1e-8,supported:false,onChange:v=>changes.push(v)});
  const checkbox=tree.props.children[0].props.children[0];
  assert.equal(checkbox.props.disabled,false);
  assert.equal(tree.props.children[1].props.disabled,true);
  checkbox.props.onChange({target:{checked:false}});
  assert.deepEqual(changes,[null]);
});

test('unsupported mode cannot enable a new override',()=>{
  const Component=load('components/training/MultiscaleEpsilonInput.tsx',{'../common/NumberInput':{default:()=>null}}).default;
  const tree=Component({value:null,inheritedEpsilon:1e-8,supported:false,onChange:()=>{throw Error('must remain off');}});
  assert.equal(tree.props.children[0].props.children[0].props.disabled,true);
});
