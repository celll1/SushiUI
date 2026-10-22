const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '../src/components/training');
const helperSource = fs.readFileSync(path.join(root, 'learningRateSettings.ts'), 'utf8');
const compiled = ts.transpileModule(helperSource, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
assert.deepEqual((compiled.diagnostics || []).filter(d => d.category === ts.DiagnosticCategory.Error), []);
const moduleValue = {exports:{}};
vm.runInNewContext(compiled.outputText, {exports:moduleValue.exports,module:moduleValue});
const api = moduleValue.exports;
const defaults = {learning_rate:.0001,total_steps:24,gradient_accumulation_steps:3,lr_scheduler:'wsd',lr_warmup_steps:6,
 lr_decay_start_ratio:.6,lr_floor_ratio:.15,lr_decay_start_step:12,lr_decay_steps:9,lr_decay_shape:'linear',
 lr_cycle_steps:9,lr_cycle_peak_decay:.8,lr_group_schedules:null,lr_layer_decay:.75,rewarmup_on_optimizer_reset:false};
const plain = value => JSON.parse(JSON.stringify(value));

test('LR values wait for schema data and accept changed defaults without embedded fallbacks',()=>{
 assert.equal(api.resolveLearningRateSettings({},null),undefined);
 assert.equal(api.resolveLearningRateSettings({lr_scheduler:'cosine'},null),undefined);
 const resolved=api.resolveLearningRateSettings({},defaults);
 for(const key of api.LR_SETTING_KEYS)assert.deepEqual(plain(resolved[key]),defaults[key]);
 const definitions=ts.createSourceFile('definitions.tsx',fs.readFileSync(path.join(root,'trainingConfigDefinitions.tsx'),'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
 let initial;
 function walk(node){if(ts.isVariableDeclaration(node)&&node.name.getText(definitions)==='DEFAULT_PARAMS')initial=node.initializer;ts.forEachChild(node,walk);}
 walk(definitions);assert.ok(initial);
 const keys=new Set(initial.properties.map(p=>p.name?.getText(definitions).replaceAll('"','')));
 for(const key of ['learning_rate',...api.LR_SETTING_KEYS])assert.equal(keys.has(key),false,key);
});

test('explicit zero, false, null and uniform depth win over schema defaults',()=>{
 const input={lr_warmup_steps:0,lr_floor_ratio:0,lr_decay_start_step:0,lr_group_schedules:null,lr_layer_decay:1,rewarmup_on_optimizer_reset:false};
 const resolved=api.resolveLearningRateSettings(input,{...defaults,lr_group_schedules:{unet:'cosine'},rewarmup_on_optimizer_reset:true});
 for(const [key,value] of Object.entries(input))assert.deepEqual(plain(resolved[key]),value);
 for(const [key,value] of Object.entries(defaults))if(key!=='learning_rate'&&!['total_steps','gradient_accumulation_steps'].includes(key)){
  if(typeof value==='number')assert.equal(api.resolveLearningRateSettings({[key]:NaN},defaults),undefined);
 }
});

test('default arrival preserves only actual LR overrides and cannot mutate the input',()=>{
 const previous={lr_floor_ratio:0,lr_group_schedules:null,rewarmup_on_optimizer_reset:false,learning_rate:.0002,run_name:'typing'};
 const merged=api.preserveLearningRateOverrides(defaults,previous);
 for(const key of ['lr_floor_ratio','lr_group_schedules','rewarmup_on_optimizer_reset','learning_rate'])assert.deepEqual(plain(merged[key]),previous[key]);
 assert.equal(merged.run_name,undefined);assert.equal(defaults.learning_rate,.0001);
 assert.equal(api.preserveLearningRateOverrides(defaults,{}).lr_floor_ratio,.15);
});

test('base LR follows schema until a local draft exists and keeps scientific input intact',()=>{
 assert.equal(api.learningRateText(null,{},null),'');
 assert.equal(api.learningRateText(null,{},defaults),'0.0001');
 assert.equal(api.learningRateText(null,{learning_rate:.0003},defaults),'0.0003');
 for(const draft of ['','1e-','1e-5'])assert.equal(api.learningRateText(draft,{},defaults),draft);
});

for(const text of ['',' ','1e-','1e','Infinity','NaN','0','-1','1e9999','0x10','1foo']){
 test(`incomplete or non-positive base LR is not submitted: ${JSON.stringify(text)}`,()=>assert.equal(api.parseLearningRate(text),undefined));
}
for(const [text,value] of [['1e-4',.0001],[' 2.5E-3 ',.0025],['.5',.5],['1.',1],['+0.01',.01]]){
 test(`complete decimal LR parses: ${text}`,()=>assert.equal(api.parseLearningRate(text),value));
}

test('component overrides expose every applicable detailed control under a constant run',()=>{
 const settings=api.resolveLearningRateSettings({lr_scheduler:'constant',lr_group_schedules:{adapter:'wsd',text_encoder:'cosine_with_restarts',controlnet:'plateau_cosine_floor'}},defaults);
 assert.equal(api.hasLearningRateDecay(settings),true);
 for(const name of ['wsd','cosine_with_restarts','plateau_cosine_floor'])assert.equal(api.usesLearningRateSchedule(settings,name),true);
 const constant=api.resolveLearningRateSettings({lr_scheduler:'constant',lr_group_schedules:null},defaults);
 assert.equal(api.hasLearningRateDecay(constant),false);
});

test('preview queries deduplicate curves, preserve zeros and defer sampling resolution to the API',()=>{
 const input={lr_scheduler:'constant',lr_floor_ratio:0,lr_group_schedules:{adapter:'wsd',text_encoder:'wsd',controlnet:'cosine'}};
 const settings=api.resolveLearningRateSettings(input,defaults);
 const queries=api.learningRatePreviewQueries(settings,{},defaults,'lora');
 assert.equal(queries.length,3);assert.equal(queries[1].label,'adapter, text_encoder');
 for(const row of queries){assert.equal(row.query.total_steps,24);assert.equal(row.query.gradient_accumulation_steps,3);
  assert.equal(row.query.lr_floor_ratio,0);assert.equal(row.query.n_points,undefined);assert.equal(row.query.lr_group_schedules,undefined);}
 assert.equal(api.learningRatePreviewQueries(settings,{},null,'lora').length,0);
 assert.equal(api.learningRatePreviewQueries(settings,{},defaults,'relora').length,0);
 assert.equal(api.learningRatePreviewQueries(undefined,{},defaults,'lora').length,0);
});

const form=fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8');
const tree=ts.createSourceFile('TrainingConfig.tsx',form,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
let effect;
function find(node){if(ts.isCallExpression(node)&&node.expression.getText(tree)==='useEffect'&&node.arguments[0]?.getText(tree).includes('getLrSchedulePreview'))effect=node.arguments[0].getText(tree);ts.forEachChild(node,find);}
find(tree);assert.ok(effect);
const effectCode=ts.transpileModule('module.exports='+effect,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
function effectRig(rows,editRunId=null,restoredEditRunId=null){
 const timers=[];const calls=[];const events=[];const pending=[];const mod={exports:{}};
 const context={module:mod,lrPreviewKey:JSON.stringify(rows),editRunId,restoredEditRunId,
  setLrPreview:x=>events.push(['preview',x]),setLrPreviewCurves:x=>events.push(['curves',plain(x)]),setLrPreviewError:x=>events.push(['error',x]),
  setTimeout:fn=>{timers.push(fn);return timers.length;},clearTimeout:id=>{timers[id-1]=null;},
  getLrSchedulePreview:query=>{calls.push(query);return new Promise((resolve,reject)=>pending.push({resolve,reject}));}};
 vm.runInNewContext(effectCode,context);
 return {cleanup:mod.exports(),timers,calls,events,pending};
}
async function settle(){await new Promise(resolve=>setImmediate(resolve));}

test('preview waits for defaults and edit restoration, and clears obsolete curves',()=>{
 for(const rig of [effectRig([]),effectRig([{label:'Run',query:{}}],7,null)]){
  assert.equal(rig.timers.length,0);assert.deepEqual(rig.events,[['preview',null],['curves',[]],['error',null]]);
 }
});

test('preview cleanup cancels a pending timer and ignores late results',async()=>{
 const row={label:'Run',query:{lr_scheduler:'cosine'}};
 const before=effectRig([row]);before.cleanup();assert.equal(before.timers[0],null);assert.equal(before.calls.length,0);
 const rig=effectRig([row]);rig.timers[0]();rig.cleanup();rig.pending[0].resolve({points:[[0,1]]});await settle();
 assert.equal(rig.events.length,3);
});

test('preview publishes all component curves together and reports current failures',async()=>{
 const rows=[{label:'Run',query:{lr_scheduler:'constant'}},{label:'adapter',query:{lr_scheduler:'wsd'}}];
 const rig=effectRig(rows,7,7);rig.timers[0]();rig.pending[1].resolve({points:[[0,1]]});await settle();assert.equal(rig.events.length,3);
 rig.pending[0].resolve({points:[[0,0]]});await settle();assert.equal(rig.events[3][0],'curves');assert.equal(rig.events[3][1].length,2);
 const failed=effectRig(rows);failed.timers[0]();failed.pending[0].reject({response:{data:{detail:'bad schedule'}}});await settle();
 assert.deepEqual(failed.events.at(-1),['error','bad schedule']);failed.cleanup();failed.pending[1].resolve({});
});

test('form uses strict payload parsing and exposes MOSS adapter and Control schedules',()=>{
 assert.ok(form.includes('learning_rate: parseLearningRate(localLrText)'));
 assert.ok(form.includes('const lrInputError = learningRateInputError(localLrText,'));
 assert.ok(form.includes('setError(lrInputError)'));
 assert.ok(!form.includes('parseFloat(localLrText)'));
 assert.ok(form.includes('...(isMossImageModel ? ["adapter", "controlnet"] : [])'));
 for(const name of ['wsd','cosine_with_restarts','plateau_cosine_floor'])assert.ok(form.includes(`usesLearningRateSchedule(lrSettings, "${name}")`));
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(d=>d.category===ts.DiagnosticCategory.Error),[]);
});

test('checked-in HTTP witness is generated by the current frontend settings code',()=>{
 const fixture=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/learning-rate-preview.json'),'utf8'));
 assert.equal(fixture.cases.length,21);
 for(const entry of fixture.cases){
  const settings=api.resolveLearningRateSettings(entry.params,fixture.defaults);
  assert.deepEqual(plain(api.learningRatePreviewQueries(settings,entry.params,fixture.defaults,entry.method)),entry.requests,entry.name);
 }
 assert.equal(api.parseLearningRate(api.learningRateText(null,{},fixture.defaults)),fixture.defaults.learning_rate);
});

test('late component-preview failures cannot replace the current preview state',async()=>{
 const rig=effectRig([{label:'Run',query:{lr_scheduler:'cosine'}}]);rig.timers[0]();rig.cleanup();
 rig.pending[0].reject({response:{data:{detail:'obsolete failure'}}});await settle();assert.equal(rig.events.length,3);
});

test('component rates distinguish inheritance, explicit zero and invalid drafts',()=>{
 assert.equal(api.parseComponentLearningRate(''),null);assert.equal(api.parseComponentLearningRate('  '),null);
 assert.equal(api.parseComponentLearningRate('0'),0);assert.equal(api.parseComponentLearningRate('1e-4'),.0001);
 for(const text of ['1e-','Infinity','-1','1foo'])assert.equal(api.parseComponentLearningRate(text),undefined);
 assert.equal(api.learningRateInputError('1e-4',[['Control',''],['Qwen','0']]),null);
 assert.ok(api.learningRateInputError('1e-4',[['Qwen','1e-']]).startsWith('Qwen'));
 assert.ok(api.learningRateInputError('1e-',[]).startsWith('Learning Rate'));
 for(const variable of ['localUnetLrText','localTextEncoderLrText','localTextEncoder1LrText','localTextEncoder2LrText','localImageEncoderLrText','localVisionEncoderLrText']){
  assert.ok(form.includes(`parseComponentLearningRate(${variable})`));
 }
});

test('an invalid LR draft cannot be persisted as a preset',async()=>{
 let save;
 function walk(node){if(ts.isVariableDeclaration(node)&&node.name.getText(tree)==='handleSavePreset')save=node.initializer.getText(tree);ts.forEachChild(node,walk);}walk(tree);
 const mod={exports:{}};const alerts=[];
 vm.runInNewContext(ts.transpileModule('module.exports='+save,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText,
  {module:mod,isMossImageModel:false,lrInputError:'Qwen rate incomplete',alert:value=>alerts.push(value)});
 await mod.exports();assert.deepEqual(alerts,['Qwen rate incomplete']);
});

test('MOSS presets accept frozen reference encoders and guard mutable Qwen',async()=>{
 let save;
 function walk(node){if(ts.isVariableDeclaration(node)&&node.name.getText(tree)==='handleSavePreset')save=node.initializer.getText(tree);ts.forEachChild(node,walk);}walk(tree);
 const code=ts.transpileModule('module.exports='+save,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 for(const mode of ['swap_onthefly','pre_encoded_cache','cpu_prefetch']){
  for(const mutable of [false,true]){
   const mod={exports:{}},alerts=[],errors=[];
   vm.runInNewContext(code,{module:mod,isMossImageModel:true,useReferenceImages:true,textEncodingMode:mode,
    effectiveTrainTextEncoder:mutable,trainImageEncoder:false,trainVisionEncoder:false,lrInputError:'rate incomplete',
    alert:value=>alerts.push(value),setError:value=>errors.push(value)});
   await mod.exports();
   assert.equal(errors.length,mutable?1:0);assert.equal(alerts.length,mutable?0:1);
  }
 }
});