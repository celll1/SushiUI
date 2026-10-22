const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');const vm=require('node:vm');const ts=require('typescript');
const root=path.resolve(__dirname,'../src/components/training');
const compile=(name)=>ts.transpileModule(fs.readFileSync(path.join(root,name),'utf8'),{compilerOptions:{module:ts.ModuleKind.CommonJS,jsx:ts.JsxEmit.ReactJSX}}).outputText;
const helpers={exports:{}};vm.runInNewContext(compile('checkpointDownloads.ts'),helpers);
const {checkpointFilename,checkpointDownloadUrl}=helpers.exports;
const row={filename:'run_step_000004.safetensors',evaluation:{weight_mode:'evaluation_x',path:'inference/run_step_000004',filename:'run_step_000004.zip'}};
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function mount(snapshot,request,runId=1,checkpoints=['run_step_000004.safetensors']) {
  const effects=[],states=[],retries=[],opens=[];let index=0;
  const react={useEffect:fn=>effects.push(fn),useState:init=>index++===0?[snapshot??init,value=>states.push(value)]:[0,value=>retries.push(typeof value==='function'?value(0):value)]};
  const scope={exports:{},AbortController,window:{open:(...args)=>opens.push(args)},require:name=>{
    if(name==='react')return react;if(name==='lucide-react')return {Download:()=>null,FileText:()=>null};
    if(name==='@/utils/api')return {listTrainingCheckpoints:request};if(name==='./checkpointDownloads')return helpers.exports;
    if(name==='react/jsx-runtime')return require('react/jsx-runtime');throw Error(name);
  }};
  vm.runInNewContext(compile('CheckpointList.tsx'),scope);
  const tree=scope.exports.default({runId,checkpoints});const nodes=[];
  function walk(node){if(!node||typeof node!=='object')return;if(Array.isArray(node)){node.forEach(walk);return;}nodes.push(node);walk(node.props?.children);}walk(tree);
  return {effects,states,retries,opens,nodes};
}
function text(node){if(node==null||typeof node==='boolean')return '';if(typeof node==='string'||typeof node==='number')return String(node);if(Array.isArray(node))return node.map(text).join('');return text(node.props?.children);}
function buttons(m){return m.nodes.filter(n=>n.type==='button');}

test('download URLs inherit server training default and encode Unicode filenames',()=>{
  assert.equal(checkpointFilename('M:\\training\\日本語_step_4.safetensors'),'日本語_step_4.safetensors');
  assert.equal(checkpointFilename('/training/run_step_4.safetensors'),'run_step_4.safetensors');
  const url=checkpointDownloadUrl(7,'日本語_step_4.safetensors');assert.ok(!url.includes('?'));assert.ok(url.includes(encodeURIComponent('日本語_step_4.safetensors')));
  assert.ok(checkpointDownloadUrl(7,'x.safetensors','evaluation').endsWith('?variant=evaluation'));
});
test('actual UI distinguishes training and inference downloads and uses isolated tabs',()=>{
  const m=mount({runId:1,entries:[row],error:false},async()=>[]);
  assert.deepEqual(buttons(m).map(text),['Training weights','Inference weights']);
  buttons(m)[0].props.onClick();buttons(m)[1].props.onClick();
  assert.equal(m.opens[0][0],'/api/training/runs/1/checkpoints/run_step_000004.safetensors');
  assert.ok(m.opens[1][0].endsWith('?variant=evaluation'));assert.equal(m.opens[1][2],'noopener,noreferrer');
  assert.ok(m.nodes.some(n=>text(n)==='Step 4'));
});
test('ordinary checkpoints retain original download without inference button',()=>{
  const m=mount({runId:1,entries:[{...row,evaluation:null}],error:false},async()=>[]);
  assert.deepEqual(buttons(m).map(text),['Download']);
});
test('new run cannot show previous run inference entries with same filename',()=>{
  const m=mount({runId:1,entries:[row],error:false},async()=>[],2);
  assert.deepEqual(buttons(m).map(text),['Download']);
});
test('metadata fetch passes AbortSignal and publishes complete server entries',async()=>{
  const calls=[];const m=mount(undefined,async(id,signal)=>{calls.push([id,signal]);return [row];});
  const cleanup=m.effects[0]();await flush();
  assert.equal(calls[0][0],1);assert.ok(calls[0][1] instanceof AbortSignal);assert.equal(m.states.at(-1).entries[0],row);
  cleanup();assert.equal(calls[0][1].aborted,true);
});
test('cancelled stale response cannot update state after unmount or run change',async()=>{
  let resolve;const m=mount(undefined,()=>new Promise(r=>resolve=r));const cleanup=m.effects[0]();cleanup();resolve([row]);await flush();
  assert.equal(m.states.length,1);assert.equal(m.states[0].entries.length,0);
});
test('request error is visible and retry remains available',async()=>{
  const m=mount(undefined,async()=>{throw Error('offline');});m.effects[0]();await flush();assert.equal(m.states.at(-1).error,true);
  const failed=mount(m.states.at(-1),async()=>[]);assert.ok(failed.nodes.some(n=>text(n).includes('Inference download information unavailable')));
  buttons(failed).find(n=>text(n)==='Retry').props.onClick();assert.deepEqual(failed.retries,[1]);
});
test('empty checkpoint list does not request metadata and keeps hook cleanup',()=>{
  let called=false;const m=mount(undefined,()=>{called=true;},1,[]);const cleanup=m.effects[0]();assert.equal(called,false);cleanup();
});
