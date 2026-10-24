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

test('coarse scale survives preset/request and explicit null clearing',()=>{
  const helpers=load('components/training/trainingParams.ts');
  for(const value of [.01,1,null]){
    assert.equal(helpers.passThroughParams(helpers.presetConfigToParams({multiscale_coarse_scale:value})).multiscale_coarse_scale,value);
  }
});
test('coarse scale toggle uses API default, validates and remains clearable',()=>{
  const C=load('components/training/MultiscaleCoarseScaleInput.tsx',{'../common/NumberInput':{default:()=>null}}).default;
  const changes=[]; const args={initialScale:.5,supported:true,onChange:v=>changes.push(v)};
  C({...args,value:null}).props.children[0].props.children[0].props.onChange({target:{checked:true}});
  const on=C({...args,value:.01});on.props.children[1].props.onCommit(.02);
  for(const value of [Infinity,NaN,0,1.1])on.props.children[1].props.onCommit(value);
  const unsupported=C({...args,value:.01,supported:false});
  assert.equal(unsupported.props.children[0].props.children[0].props.disabled,false);
  unsupported.props.children[0].props.children[0].props.onChange({target:{checked:false}});
  assert.equal(C({...args,value:null,supported:false}).props.children[0].props.children[0].props.disabled,true);
  assert.equal(C({...args,value:null,initialScale:null}).props.children[0].props.children[0].props.disabled,true);
  assert.deepEqual(changes,[.5,.02,null]);
});
