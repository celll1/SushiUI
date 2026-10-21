const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root,'src/utils/mossMaterialization.ts'),'utf8');
const compiled = ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
assert.equal((compiled.diagnostics||[]).filter(d=>d.category===ts.DiagnosticCategory.Error).length,0);
const moduleValue={exports:{}};
vm.runInNewContext(compiled.outputText,{module:moduleValue,exports:moduleValue.exports});
const helpers=moduleValue.exports;

test('materialization draft uses fetched defaults and nullable checkpoint',()=>{
 const defaults={checkpoint:null,cpu_threads:7};
 const draft=helpers.mossMaterializationDraft(defaults);
 assert.equal(draft.checkpoint,'');assert.equal(draft.threads,'7');
 assert.equal(JSON.stringify(helpers.mossMaterializationRequest(draft).request),JSON.stringify(defaults));
 assert.equal(helpers.mossMaterializationRequest({checkpoint:' run_step_000002.safetensors.index.json ',threads:'4'}).request.checkpoint,'run_step_000002.safetensors.index.json');
});
for(const checkpoint of ['../source','folder/model','C:source','folder\\model']) test(`reject materialization path ${checkpoint}`,()=>{
 assert.equal(helpers.mossMaterializationRequest({checkpoint,threads:'1'}).request,null);
});
for(const threads of ['', '0','65','1.5','NaN','Infinity']) test(`reject materialization thread count ${threads}`,()=>{
 assert.equal(helpers.mossMaterializationRequest({checkpoint:'',threads}).request,null);
});
for(const state of ['queued','running','cancelling','unknown']) test(`materialization ${state} retains mutation guard`,()=>{
 assert.equal(helpers.mossMaterializationBusy({state,process_live:false}),true);
});
for(const state of ['completed','failed','cancelled']) test(`materialization ${state} releases only after worker exit`,()=>{
 assert.equal(helpers.mossMaterializationBusy({state,process_live:true}),true);
 assert.equal(helpers.mossMaterializationBusy({state,process_live:null}),true);
 assert.equal(helpers.mossMaterializationBusy({state,process_live:false}),false);
});
test('materialization controls preserve uncertain submit, stale responses and cancellation identity',()=>{
 const ui=fs.readFileSync(path.join(root,'src/components/training/MossMaterializationControls.tsx'),'utf8');
 assert.match(ui,/statusSequence/);assert.match(ui,/generation.current === epoch/);
 assert.match(ui,/setStatus\(\{ state: "unknown", process_live: null \}\)/);
 assert.match(ui,/cancelMossMaterialization\(runId, jobId\)/);
 assert.match(ui,/fetchMossMaterializationDefaults/);assert.match(ui,/fresh optimizer and run state/);
 assert.match(ui,/frozen FP8 Full complements/);
 assert.match(ui,/FP8 function hashes and ownership are validated/);
 assert.match(ui,/Schedule-Free selects the verified published evaluation weights/);
 const monitor=fs.readFileSync(path.join(root,'src/components/training/TrainingMonitor.tsx'),'utf8');
 assert.match(monitor,/disabled=\{materializationBusy \|\| nativeIOBusy/);
 assert.match(monitor,/onBusyChange=\{setMaterializationBusy\}/);
});
