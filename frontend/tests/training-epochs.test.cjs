const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');
const filename = path.resolve(__dirname,'../src/utils/trainingEpochs.ts');
const code = ts.transpileModule(fs.readFileSync(filename,'utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2020}}).outputText;
const instance = new Module(filename,module); instance._compile(code,filename);
const {epochLabel,boundaryLabel,mergeEpochBoundaries,coincidentResume} = instance.exports;

test('dataset reset increments display epoch but retains the local budget',()=>{
  assert.equal(epochLabel({display_epoch:2,dataset_epoch:1,dataset_segment:2,step:101},1,20),'2 · Dataset 2: 1 / 20');
  assert.equal(epochLabel(null,1,20),'1 / 20');
  assert.equal(epochLabel(null,null,20),null);
});
test('repeated local epoch numbers remain distinct and server evidence wins',()=>{
  const one={epoch:0,step:100,segment:2,kind:'dataset_reset',next_epoch:2,display_epoch:1};
  const two={epoch:0,step:200,segment:3,kind:'dataset_reset',next_epoch:3,display_epoch:2};
  assert.deepEqual(mergeEpochBoundaries([one,two],[{...one,next_epoch:99}]),[one,two]);
  assert.equal(boundaryLabel(one),'E1→E2 · data');
  assert.equal(boundaryLabel({epoch:0,step:10}),'E1');
});
test('exact and adjacent-pixel resume lines preserve a wide epoch stroke at true step',()=>{
  const toX=s=>s/100;
  assert.equal(coincidentResume(100,[{step:100}],toX),true);
  assert.equal(coincidentResume(100,[{step:101}],toX),true);
  assert.equal(coincidentResume(100,[{step:1000}],toX),false);
  assert.equal(coincidentResume(100,[],toX),false);
});

test('authoritative boundaries replace incomplete live locations within a segment',()=>{
  const event={epoch:0,step:10,segment:1,kind:'epoch'};
  assert.deepEqual(mergeEpochBoundaries([event],[{...event,step:8}]),[event]);
  assert.equal(instance.exports.liveEpochBoundary(1,20,{display_epoch:2,dataset_epoch:1,dataset_segment:2,step:10}).display_epoch,3);
});
test('actual SVG keeps both colors, both labels and shared tooltip at a coincident step',()=>{
  const React=require('react'), {renderToStaticMarkup}=require('react-dom/server');
  const file=path.resolve(__dirname,'../src/components/training/TrainingChartMarkers.tsx');
  const compiled=ts.transpileModule(fs.readFileSync(file,'utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2020,jsx:ts.JsxEmit.ReactJSX}}).outputText;
  const component=new Module(file,module);component.paths=Module._nodeModulePaths(path.dirname(file));
  const original=component.require.bind(component);
  component.require=id=>id==='@/utils/trainingEpochs'?instance.exports:original(id);
  component._compile(compiled,file);
  const html=renderToStaticMarkup(React.createElement(component.exports.default,{epochs:[{epoch:0,step:90,display_epoch:1,next_epoch:2,kind:'dataset_reset'}],resumes:[{resume_seq:17,step:90}],toX:s=>s,top:10,height:100,left:0,right:100}));
  assert.match(html,/stroke="#67e8f9" stroke-width="5"/);
  assert.match(html,/stroke="#f59e0b" stroke-width="1.5"/);
  assert.match(html,/E1→E2 · data/);assert.match(html,/>R17<\/text>/);
  assert.match(html,/text-anchor="end"/);
  assert.match(html,/<title>E1→E2 · data · Resume 17 · step 90<\/title>/);
  assert.equal((html.match(/x1="90"/g)||[]).length,2);
});
