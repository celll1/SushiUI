const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const ts=require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root=path.resolve(__dirname,'../src/components/training');
const source=fs.readFileSync(path.join(root,'cropAugmentationSettings.ts'),'utf8');
const compiled=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
assert.deepEqual((compiled.diagnostics||[]).filter(d=>d.category===ts.DiagnosticCategory.Error),[]);
const moduleValue={exports:{}};
vm.runInNewContext(compiled.outputText,{exports:moduleValue.exports,module:moduleValue});
const api=moduleValue.exports;
const plain=value=>JSON.parse(JSON.stringify(value));
const defaults={crop_augment_enable:false,crop_full_image_prob:.61,crop_max_bucket_prob:.43,
 crop_min_area_ratio:.31,crop_min_short_side_px:128,crop_aspect_mode:'source',crop_position_mode:'corner',
 crop_smaller_bucket_mode:'base_res',crop_smaller_scale_range:[.4,.8],full_crop_position_mode:'center',crop_microcond_mode:'kohya',crop_plan_seed:5};
test('crop controls wait for the schema and follow changed defaults',()=>{
 assert.equal(api.resolveCropAugmentationSettings({},null),undefined);
 assert.deepEqual(plain(api.resolveCropAugmentationSettings({},defaults)),defaults);
 for(const key of api.CROP_SETTING_KEYS){const missing={...defaults};delete missing[key];assert.equal(api.resolveCropAugmentationSettings({},missing),undefined,key);}
});
test('explicit zero and false survive; optional range null resolves through schema',()=>{
 const result=api.resolveCropAugmentationSettings({crop_augment_enable:false,crop_full_image_prob:0,crop_plan_seed:0,crop_smaller_scale_range:null},defaults);
 assert.equal(result.crop_full_image_prob,0);assert.equal(result.crop_plan_seed,0);assert.equal(result.crop_augment_enable,false);
 assert.deepEqual(plain(result.crop_smaller_scale_range),defaults.crop_smaller_scale_range);
 assert.equal(api.resolveCropAugmentationSettings({crop_full_image_prob:NaN},defaults),undefined);
});
test('late schema preserves a restored crop and its bucket grid without preseed shadowing',()=>{
 const base={...defaults,enable_bucketing:false,base_resolutions:[512]};
 const previous={crop_augment_enable:true,crop_plan_seed:0,enable_bucketing:true,base_resolutions:[768,1024],bucket_strategy:'crop',multi_resolution_mode:'cycle'};
 const result=api.preserveCropAugmentationOverrides(base,previous);
 for(const [key,value] of Object.entries(previous))assert.deepEqual(plain(result[key]),value);
 assert.equal(base.enable_bucketing,false);
 assert.equal(api.preserveCropAugmentationOverrides(base,{enable_bucketing:true}),base);
});
test('form exposes crop to MOSS, enables aligned Control crops and uses resolved settings',()=>{
 const form=fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8');
 assert.match(form,/\(isSDXLModel\(baseModelPath\) \|\| isMossImageModel \|\| isIris3BModel\) && cropSettings/);
 assert.doesNotMatch(form,/disabled=\{isMossImageModel && trainingMethod === "controlnet" && !cropSettings.crop_augment_enable\}/);
 assert.match(form,/MOSS has no SDXL time_ids/);
 assert.match(form,/Priority entries and repetition retain the same epoch crop plan/);
 assert.match(form,/Epoch crop augmentation aligns both target and known-region conditioning/);
 assert.match(form,/crop_smaller_scale_range: cropSettings\?\.crop_smaller_scale_range \?\? params.crop_smaller_scale_range/);
 assert.doesNotMatch(form,/crop_smaller_scale_range: params.crop_smaller_scale_range \?\? \[/);
 for(const key of api.CROP_SETTING_KEYS.filter(k=>k!=='crop_microcond_mode'))assert.ok(form.includes('cropSettings.'+key),key);
});

test('crop defaults are owned by the API schema rather than DEFAULT_PARAMS',()=>{
 const file=ts.createSourceFile('definitions.tsx',fs.readFileSync(path.join(root,'trainingConfigDefinitions.tsx'),'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
 let initial;
 function walk(node){if(ts.isVariableDeclaration(node)&&node.name.getText(file)==='DEFAULT_PARAMS')initial=node.initializer;ts.forEachChild(node,walk);}
 walk(file);assert.ok(initial);
 const keys=new Set(initial.properties.map(p=>p.name?.getText(file).replaceAll('"','')));
 for(const key of api.CROP_SETTING_KEYS)assert.equal(keys.has(key),false,key);
});

test('curriculum settings wait for schema and follow changed defaults',()=>{
 const defaults={res_curriculum_enable:false,res_curriculum_warmup_steps:31,res_curriculum_warmup_scale:.7};
 assert.equal(api.resolveResolutionCurriculumSettings({},null),undefined);
 assert.deepEqual(plain(api.resolveResolutionCurriculumSettings({},defaults)),defaults);
 assert.equal(api.resolveResolutionCurriculumSettings({res_curriculum_warmup_scale:NaN},defaults),undefined);
});
test('curriculum preserves explicit false and zero through late defaults and restores its grid',()=>{
 const defaults={res_curriculum_enable:true,res_curriculum_warmup_steps:31,res_curriculum_warmup_scale:.7};
 const previous={res_curriculum_enable:false,res_curriculum_warmup_steps:0,res_curriculum_warmup_scale:.5,base_resolutions:[256,512],enable_bucketing:true};
 const merged=api.preserveResolutionCurriculumOverrides(defaults,previous);
 for(const [key,value] of Object.entries(previous))assert.deepEqual(plain(merged[key]),value);
 assert.equal(api.preserveResolutionCurriculumOverrides(defaults,{}),defaults);
 assert.equal(api.preserveResolutionCurriculumOverrides(defaults,{res_curriculum_warmup_steps:0}).res_curriculum_warmup_steps,0);
 assert.equal(api.resolveResolutionCurriculumSettings(previous,defaults).res_curriculum_warmup_steps,0);
});
test('curriculum fields no longer duplicate API defaults in DEFAULT_PARAMS',()=>{
 const file=ts.createSourceFile('definitions.tsx',fs.readFileSync(path.join(root,'trainingConfigDefinitions.tsx'),'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
 let initial;
 function walk(node){if(ts.isVariableDeclaration(node)&&node.name.getText(file)==='DEFAULT_PARAMS')initial=node.initializer;ts.forEachChild(node,walk);}
 walk(file);assert.ok(initial);
 const keys=new Set(initial.properties.map(p=>p.name?.getText(file).replaceAll('"','')));
 for(const key of api.CURRICULUM_SETTING_KEYS)assert.equal(keys.has(key),false,key);
});
test('form displays resolved curriculum and describes cumulative crop warmup steps',()=>{
 const form=fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8');
 assert.match(form,/preserveResolutionCurriculumOverrides\(preserveCropAugmentationOverrides/);
 for(const key of api.CURRICULUM_SETTING_KEYS)assert.ok(form.includes('curriculumSettings.'+key),key);
 assert.match(form,/MOSS epoch crops count actual warmup batches/);
 assert.match(form,/Resolution warmup switches crop grids at complete epoch boundaries/);
});

test('curriculum form remains valid TSX syntax',()=>{
 const form=fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8');
 const result=ts.transpileModule(form,{fileName:'TrainingConfig.tsx',compilerOptions:{jsx:ts.JsxEmit.Preserve,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((result.diagnostics||[]).filter(d=>d.category===ts.DiagnosticCategory.Error),[]);
});
