const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'src/components/training/trainingParams.ts'), 'utf8');
const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
assert.equal((result.diagnostics || []).filter(entry => entry.category === ts.DiagnosticCategory.Error).length, 0);
const moduleValue = { exports: {} };
vm.runInNewContext(result.outputText, { module: moduleValue, exports: moduleValue.exports });
const params = moduleValue.exports;
test('MOSS token budget survives edit and preset restoration', () => {
  assert.ok(params.PARAM_KEYS.includes('moss_image_max_sequence_length'));
  assert.equal(params.presetConfigToParams({ moss_image_max_sequence_length: 512 }).moss_image_max_sequence_length, 512);
});
test('MOSS token budget reaches request pass-through', () => {
  assert.equal(params.passThroughParams({ moss_image_max_sequence_length: 128 }).moss_image_max_sequence_length, 128);
});
test('Training controls and API types declare the MOSS field and architecture gates', () => {
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.match(form, /moss_image_max_sequence_length: params.moss_image_max_sequence_length/);
  assert.match(form, /DEFAULT_PARAMS.moss_image_max_sequence_length/);
  assert.match(api, /moss_image_max_sequence_length\?: number/);
  assert.match(form, /full_finetune_dequantize_int8_base: \(\(isQwenImage21Model \|\| isMingImageModel \|\| isMossImageModel \|\| isIris3BModel\)/);
});


test('MOSS checkpoint count preserves zero, partial counts and inherited presets', () => {
  assert.ok(params.PARAM_KEYS.includes('dit_gradient_checkpointing_blocks'));
  for (const value of [0, 2, 42, null]) {
    assert.equal(params.presetConfigToParams({ dit_gradient_checkpointing_blocks: value }).dit_gradient_checkpointing_blocks, value);
    assert.equal(params.passThroughParams({ dit_gradient_checkpointing_blocks: value }).dit_gradient_checkpointing_blocks, value);
  }
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  assert.match(form, /Checkpointed MOSS joint blocks/);
  assert.match(form, /disabled=\{params\.gradient_checkpointing === false\}/);
});


test('served preview choices stay independent of the loaded model sampler list', () => {
  const available=[{id:'euler',name:'Euler'}];
  const options=params.trainingSampleOptions(['euler','heun','lms','dpm2','dpm2_a','ddim','ddpm','pndm'],available,'unsupported');
  assert.deepEqual(Array.from(options,value=>value.id),['unsupported','euler','heun','lms','dpm2','dpm2_a','ddim','ddpm','pndm']);
  assert.equal(options[0].unsupported,true);
  assert.equal(options[2].unsupported,false);
  assert.equal(options[2].name,'heun');
  assert.equal(options[3].unsupported,false);
  assert.equal(options[3].name,'lms');
  assert.equal(options[4].unsupported,false);
  assert.equal(options[4].name,'dpm2');
  assert.equal(options[5].unsupported,false);
  assert.equal(options[5].name,'dpm2_a');
  assert.equal(options[6].name,'ddim');
  assert.equal(options[7].name,'ddpm');
  assert.equal(options[8].name,'pndm');
  assert.ok(options.slice(6).every(option=>option.unsupported===false));
  assert.deepEqual(available,[{id:'euler',name:'Euler'}]);
  assert.equal(params.trainingSampleOptions(undefined,available,'euler')[0].name,'Euler');
});


const capabilityModule = { exports: {} };
const capabilitySource = fs.readFileSync(path.join(root, 'src/utils/trainingCapabilities.ts'), 'utf8');
vm.runInNewContext(ts.transpileModule(capabilitySource, {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText,
  {module:capabilityModule,exports:capabilityModule.exports});
const capsHelpers=capabilityModule.exports;
test('MOSS offered algorithms follow served training transfer support',()=>{
  const caps={adapter_families:{moss_image:{trainable:['lora','loha','lokr'],training_block_swap_bare_parameters:true},
    krea2:{trainable:['lora','loha','lokr'],training_block_swap_bare_parameters:false}}};
  const choices=(arch,method,blocks)=>Array.from(capsHelpers.trainableAdapterAlgorithmsForRun(caps,arch,method,blocks));
  assert.deepEqual(choices('moss_image','lora',3),['lora','loha','lokr']);
  assert.deepEqual(choices('krea2','lora',3),['lora']);
  assert.deepEqual(choices('krea2','lora',0),['lora','loha','lokr']);
  for(const method of ['full_finetune','relora','controlnet'])assert.deepEqual(choices('moss_image',method,3),['lora']);
  assert.deepEqual(choices('unknown','lora',3),['lora']);
  assert.deepEqual(Array.from(capsHelpers.trainableAdapterAlgorithmsForRun(null,'moss_image','lora',3)),['lora']);
  assert.equal(capsHelpers.trainingAdapterBlockSwapSupported(caps,'moss_image'),true);
  assert.equal(capsHelpers.trainingAdapterBlockSwapSupported(caps,'unknown'),false);
});


test('MOSS DoRA is a separate served axis and documents its floating-base requirement',()=>{
  const caps={adapter_families:{moss_image:{trainable:['lora','loha','lokr','dora'],training_block_swap_bare_parameters:true}}};
  assert.equal(capsHelpers.weightDecomposeTrainable(caps,'moss_image','lora'),true);
  assert.equal(capsHelpers.weightDecomposeTrainable(caps,'moss_image','loha'),false);
  assert.equal(capsHelpers.weightDecomposeTrainable(null,'moss_image','lora'),false);
  assert.equal(capsHelpers.weightDecomposeTrainable(caps,'unknown','lora'),false);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/DoRA requires a floating base checkpoint/);
});

test('MOSS detailed guidance follows the served allowlist and offers SNR adaptation',()=>{
  const keys=['sample_cfg_schedule_type','sample_cfg_schedule_min','sample_cfg_schedule_max','sample_cfg_schedule_power','sample_cfg_rescale_snr_alpha','sample_dynamic_threshold_percentile','sample_dynamic_threshold_mimic_scale'];
  const caps={training_sample_supported_params:{moss_image:keys}};
  for(const key of keys)assert.equal(capsHelpers.trainingSampleParameterSupported(caps,'moss_image',key),true);
  assert.equal(capsHelpers.trainingSampleParameterSupported(caps,'moss_image','sample_nag_enable'),false);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/trainingSampleArch,\s*'sample_cfg_rescale_snr_alpha'\) \? \['snr_based'\]/);
  assert.match(form,/Minimum velocity clamp/);
});

test('MOSS NAG preview controls follow the served capability list',()=>{
 const keys=['sample_nag_enable','sample_nag_scale','sample_nag_tau','sample_nag_alpha','sample_nag_sigma_end','sample_nag_negative_prompt'];
 const caps={training_sample_supported_params:{moss_image:keys}};
 for(const key of keys)assert.equal(capsHelpers.trainingSampleParameterSupported(caps,'moss_image',key),true);
 const control=fs.readFileSync(path.join(root,'src/components/common/MossImageControls.tsx'),'utf8');
 assert.match(control,/noise\/signal scale/);
 assert.match(control,/0.75/);
});


test('MOSS regularization toggles keep none/snr/energy/both in sync through restoration and transport',()=>{
  let kind=null;
  kind=params.toggleMossRegularization(kind,'snr',true);assert.equal(kind,'snr');
  kind=params.toggleMossRegularization(kind,'energy',true);assert.equal(kind,'both');
  kind=params.toggleMossRegularization(kind,'snr',false);assert.equal(kind,'energy');
  kind=params.toggleMossRegularization(kind,'energy',false);assert.equal(kind,null);
  assert.equal(params.toggleMossRegularization(' BOTH ','energy',false),'snr');
  for(const value of [null,'none','snr','energy','both']){
    const input={regularization_type:value,snr_regularization_weight:0,energy_regularization_weight:.13,energy_normalize_by_pixels:false};
    const restored=params.presetConfigToParams(input);
    assert.equal(restored.regularization_type,value);
    const transported=params.passThroughParams(restored);
    for(const [key,expected] of Object.entries(input))if(key!=="regularization_type")assert.equal(transported[key],expected,key);
  }
});


test('MOSS debug and paired-diagnostic presets preserve disabled cadence and pixel mode',()=>{
  const input={debug_latents:true,debug_latents_every:0,qwen_debug_latent_view:'pixel',convergence_diagnostics_enable:true,convergence_diagnostics_interval:0};
  const restored=params.presetConfigToParams(input),transported=params.passThroughParams(restored);
  for(const [key,value] of Object.entries(input))assert.equal(transported[key],value,key);
});

test('MOSS REPA presets and transport retain all eleven controls and zero values',()=>{
  const input={repa_enable:true,repa_encoder_source:'siglip2',repa_tagger_model_dir:'tagger',repa_siglip2_repo:'local/teacher',repa_align_depth:0,repa_weight:0,repa_proj_lr_factor:0,repa_encoder_resolution:0,repa_target_source:'pixel',repa_latent_stem_path:'',repa_profile_steps:0};
  const restored=params.presetConfigToParams(input),transported=params.passThroughParams(restored);
  for(const [key,value] of Object.entries(input)){
    assert.ok(params.PARAM_KEYS.includes(key),key);
    assert.equal(restored[key],value,key);
    assert.equal(transported[key],value,key);
  }
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/MOSS aligns the selected joint block/);
  const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
  assert.equal(compiled.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
});

test('MOSS Control preprocessing survives presets and phase rendering is declared',()=>{
  for(const mode of ['on_the_fly','pre_generate']){
    const input={condition_preprocessors:['canny','lineart_standard'],condition_cache_mode:mode};
    const restored=params.presetConfigToParams(input);
    assert.deepEqual(Array.from(restored.condition_preprocessors),input.condition_preprocessors);
    assert.equal(restored.condition_cache_mode,mode);
  }
  for(const name of ['TrainingConfig','TrainingMonitor']){
    const form=fs.readFileSync(path.join(root,`src/components/training/${name}.tsx`),'utf8');
    const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
    assert.equal(compiled.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
    if(name==='TrainingConfig'){
      assert.match(form,/MOSS preprocessors run on CPU/);
      assert.match(form,/condition_preprocessors: trainingMethod === "controlnet"/);
      assert.match(form,/condition_cache_mode: trainingMethod === "controlnet"/);
    }
    else assert.match(form,/condition_cache/);
  }
});

test('MOSS training depth fields survive presets and request pass-through with zeros',()=>{
  const input={tread_enable:true,tread_drop_ratio:0,tread_start_block:0,tread_end_block:1,block_skip_rate:0,block_skip_protect_start:0,block_skip_protect_end:2};
  const transported=params.passThroughParams(params.presetConfigToParams(input));
  for(const [key,value] of Object.entries(input))assert.equal(transported[key],value,key);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/MOSS training depth/);
  const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
  assert.equal(compiled.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
});

test('PNG sample format survives edit, preset and request transport',()=>{
  const restored=params.presetConfigToParams({sample_image_format:'png'});
  assert.equal(restored.sample_image_format,'png');
  assert.equal(params.passThroughParams(restored).sample_image_format,'png');
  for(const name of ['TrainingConfig','LiveSampleSettings']){
    const form=fs.readFileSync(path.join(root,`src/components/training/${name}.tsx`),'utf8');
    const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
    assert.equal(compiled.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
  }
});

test('MOSS folded BlockSkip fields retain zero spans through presets and requests',()=>{
  const input={blockskip_enable:true,blockskip_front:0,blockskip_back:1};
  const restored=params.presetConfigToParams(input),transported=params.passThroughParams(restored);
  for(const [key,value] of Object.entries(input))assert.equal(transported[key],value,key);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/DiT-BlockSkip two-pass training/);
  const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
  assert.equal(compiled.diagnostics.filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
});

test('Common refiner controls retain native MOSS Full attach and continuation requests', () => {
  const values = { latent_refiner: 'inherit', latent_refiner_profile: 'image_p2_l4',
    latent_refiner_width: 9, latent_refiner_resize_policy: 'truncate',
    latent_refiner_training_mode: 'base_only', latent_refiner_lr_factor: 0.3 };
  for (const [key, value] of Object.entries(values)) {
    assert.ok(params.PARAM_KEYS.includes(key));
    assert.equal(params.presetConfigToParams(values)[key], value);
    assert.equal(params.passThroughParams(values)[key], value);
  }
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  assert.match(form, /commonRefinerAdvisory && trainingMethod === "full_finetune"/);
  assert.match(form, /commonRefinerUnsupported/);
  assert.match(form, /params.latent_refiner \?\? commonRefinerDefaults\?\.latent_refiner/);
});

test('MOSS outpaint feather survives presets, edits and explicit request construction', () => {
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  for (const key of ['outpaint_edge_feather_min_px', 'outpaint_edge_feather_max_px']) {
    assert.ok(params.PARAM_KEYS.includes(key));
    assert.equal(params.presetConfigToParams({ [key]: 3.5 })[key], 3.5);
    assert.match(form, new RegExp(key + ': trainingMethod === "controlnet"'));
    assert.ok(api.includes(key + '?: number'));
  }
  assert.ok(form.includes('mode === "outpaint" && controlnetType === "lllite" && !(isIris3BModel || isMossImageModel)'));
});

test('MOSS outpaint UI syntax and generation feather transport remain connected', () => {
  for (const filename of ['src/components/training/TrainingConfig.tsx', 'src/components/generation/OutpaintPanel.tsx']) {
    const text = fs.readFileSync(path.join(root, filename), 'utf8');
    const compiled = ts.transpileModule(text, {compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
    assert.deepEqual((compiled.diagnostics || []).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
  }
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.ok(api.includes('formData.append("outpaint_controlnet_edge_feather_px", String(paramsWithImages.outpaint_controlnet_edge_feather_px))'));
});

test('MOSS refiner REPA/NAG combination survives presets and explains mode ownership',()=>{
  const values={latent_refiner:'inherit',latent_refiner_training_mode:'joint',repa_enable:true,sample_nag_enable:true,sample_nag_scale:4};
  const restored=params.presetConfigToParams(values);
  for(const [key,value] of Object.entries(values))assert.equal(restored[key],value);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('With REPA, select Joint or Base only'));
  const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
  assert.deepEqual((compiled.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});


test('MOSS TE-only preset preserves ownership and independent learning rate', () => {
  const input={train_unet:false,train_adapter:false,train_text_encoder:true,text_encoder_lr:0.0003};
  const preset=params.presetConfigToParams(input);
  for (const [key,value] of Object.entries(input)) assert.equal(preset[key],value);
  const request=params.passThroughParams(input);
  for (const key of ['train_unet','train_adapter','train_text_encoder']) assert.equal(request[key],input[key]);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.match(form,/text_encoder_lr: parseComponentLearningRate\(localTextEncoderLrText\)/);
  const selector=fs.readFileSync(path.join(root,'src/components/common/LoRASelector.tsx'),'utf8');
  assert.match(selector,/modelInfo\?\.type === "moss_image" && lora.apply_to_text_encoder/);
});


test('MOSS Full inference export is submitted and manually reachable',()=>{
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  const monitor=fs.readFileSync(path.join(root,'src/components/training/TrainingMonitor.tsx'),'utf8');
  assert.ok(form.includes('training_export_format: (isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune"'));
  assert.ok(form.includes('{(isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && trainingMethod === "full_finetune" && ('));
  assert.ok(monitor.includes('["qwen_image_21", "ming_image_01", "iris_3b", "moss_image"].includes(sampleQueue?.architecture'));
  const restored=params.presetConfigToParams({training_export_format:'int8_convrot'});
  assert.equal(restored.training_export_format,'int8_convrot');
});


test('MOSS concept options survive edit, presets and request transport',()=>{
  const concept={enabled:true,category:'artist',include:['name'],exclude:['other'],focus_batches:2,
    min_items_per_concept:1,local_swap_window:2,background_placement:'spread',background_interval:3,
    replay_interval:2,caption_aliases:{name:['artist name']},match_natural_language:true,
    batch_multiplier:2,batch_multiplier_mode:'uniform_int',batch_multiplier_min:2,batch_multiplier_max:3};
  assert.deepEqual(params.presetConfigToParams({concept_batch_order:concept}).concept_batch_order,concept);
  assert.deepEqual(params.passThroughParams({concept_batch_order:concept}).concept_batch_order,concept);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('unsupportedTrainingFeature("concept_batch_order")'));
  assert.ok(form.includes('requestData.concept_batch_order = { ...conceptOrder! }'));
});


test('MOSS per-MNT CFG uses served defaults and survives presets',()=>{
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('params.cfg_uncond_drop_per_mnt ?? DEFAULT_PARAMS.cfg_uncond_drop_per_mnt'));
  for(const value of [false,true]){
    const restored=params.presetConfigToParams({cfg_uncond_drop_rate:.5,cfg_uncond_drop_per_mnt:value});
    assert.equal(restored.cfg_uncond_drop_per_mnt,value);
  }
});


test('MOSS ReLoRA accumulation setting survives preset and request transport',()=>{
  for(const value of [1,2,3]){
    assert.equal(params.presetConfigToParams({gradient_accumulation_steps:value}).gradient_accumulation_steps,value);
    assert.equal(params.passThroughParams({gradient_accumulation_steps:value}).gradient_accumulation_steps,value);
  }
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('Accumulated gradients merge at the first successful optimizer update'));
});


test('MOSS partition options retain presets and guard unsupported global-summary methods',()=>{
  const values={dit_partition_training_enabled:true,dit_partition_mode:'fixed',dit_partition_fixed_count:4,
    dit_partition_halo_tokens:1,dit_partition_seed:37,dit_partition_profile:true,dit_partition_full_frame_max_tokens:64,
    dit_partition_split_ratio_min:.3,dit_partition_split_ratio_max:.7,dit_partition_gradient_checkpointing_blocks:2};
  const restored=params.presetConfigToParams(values),request=params.passThroughParams(values);
  for(const [key,value] of Object.entries(values)){assert.equal(restored[key],value);assert.equal(request[key],value);}
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('isAnimaModel(baseModelPath) || isMossImageModel'));
  assert.ok(form.includes('MOSS counts the active parent-grid H × W tokens'));
  assert.ok(form.includes('MOSS global summaries require Full, LoRA, FP32 ReLoRA or Control training with a native or calibrated target-native codec.'));
  assert.ok(form.includes('max={isMingImageModel || isMossImageModel ? undefined'));
  assert.ok(form.includes('step={isMossImageModel ? 1 : 2}'));
});


test('MOSS sigma-null option survives preset and request transport and is exposed by the objective editor',()=>{
  const values={qwen_cfg_null_sigma_schedule:true,cfg_uncond_drop_rate:.4,cfg_uncond_drop_per_mnt:true,
    guidance_loss_weight:.3,guidance_loss_mix_mode:'stochastic',guidance_loss_weight_schedule:'high_noise_smoothstep',
    guidance_loss_high_noise_weight:.9};
  const restored=params.presetConfigToParams(values),request=params.passThroughParams(values);
  for(const [key,value] of Object.entries(values)){assert.equal(restored[key],value);if(key!=="cfg_uncond_drop_rate")assert.equal(request[key],value);}
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  const objective=fs.readFileSync(path.join(root,'src/components/training/TrainingObjective.tsx'),'utf8');
  assert.ok(form.includes('? { cfg_uncond_drop_rate: params.cfg_uncond_drop_rate }'));
  assert.ok(objective.includes('arch === "moss_image"'));
  assert.ok(form.includes('qwen_cfg_null_sigma_schedule: (isQwenImage21Model || isMingImageModel || isMossImageModel)'));
});


test('MOSS full-KV query chunks survive presets and request transport and have visible controls',()=>{
  for(const count of [0,3,512]){
    assert.equal(params.presetConfigToParams({qwen_full_kv_query_chunk_tokens:count}).qwen_full_kv_query_chunk_tokens,count);
    assert.equal(params.passThroughParams({qwen_full_kv_query_chunk_tokens:count}).qwen_full_kv_query_chunk_tokens,count);
  }
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('{(isQwenImage21Model || isMingImageModel || isMossImageModel || isIris3BModel) && ('));
  assert.ok(form.includes('MOSS applies this to caption and joint attention.'));
  assert.ok(form.includes('params.qwen_full_kv_query_chunk_tokens ?? schemaTrainingDefaults?.qwen_full_kv_query_chunk_tokens'));
});


test('MOSS native Full global summaries retain all controls and explain full-frame restoration',()=>{
  const values={dit_partition_global_adapter_enabled:true,dit_partition_global_rank:4,dit_partition_global_tokens:3};
  for(const [key,value] of Object.entries(values)){
    assert.equal(params.presetConfigToParams(values)[key],value);
    assert.equal(params.passThroughParams(values)[key],value);
  }
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('(!isMossImageModel || trainingMethod === "full_finetune" || trainingMethod === "lora" || trainingMethod === "relora" || trainingMethod === "controlnet")'));
  assert.ok(form.includes('MOSS trains summaries in full-frame or tiled execution and saves FP32 summaries in Full checkpoints'));
});


test('MOSS LoRA global summaries expose source-bound strength and window semantics',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('trainingMethod !== "full_finetune" && trainingMethod !== "lora"'));
 assert.ok(form.includes('Generation applies the LoRA summary difference with its strength/window'));
});


test('MOSS ReLoRA global summaries keep state across factor merges',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('trainingMethod !== "lora" && trainingMethod !== "relora"'));
 assert.ok(form.includes('ReLoRA keeps summary weights and optimizer state through factor merges.'));
});


test('MOSS Control global summaries retain frozen DiT and expose GLOBAL weights',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const control=fs.readFileSync(path.join(root,'src/components/common/ControlNetSelector.tsx'),'utf8');
 assert.ok(form.includes('!trainUnet && !(isMossImageModel && trainingMethod === "controlnet")'));
 assert.ok(form.includes('Control follows strength/window/spatial gate with a GLOBAL weight.'));
 assert.ok(control.includes('layers.includes("GLOBAL")'));
});


test('MOSS U-Net partitions explain aligned cores and equipped parent grids',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Native codec and residual/gated/hybrid U-Nets are supported'));
 assert.ok(form.includes('U-Net cores and halos align to cumulative downsampling and parent ratios'));
 assert.ok(form.includes('including equipped spatial parent grids'));
 assert.ok(form.includes('active parent-grid H × W tokens'));
 assert.ok(form.includes('Calibrated target-native codecs also support partitions and summaries'));
 assert.ok(form.includes('New codec swaps require Full training; LoRA/ReLoRA/Control inherit a calibrated source.'));
 assert.ok(form.includes('Full training can refine the stitched prediction and features once across the complete canvas'));
 assert.ok(form.includes('all three refiner modes are supported.'));
});


test('MOSS Full structure transitions retain explicit flattening through presets and requests',()=>{
 const values={dit_structure_transition:true,dit_rewiring_mode:'configure',dit_rewiring_spec:null};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const restored=convert(values);
  for(const [key,value] of Object.entries(values)) assert.equal(restored[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const editor=fs.readFileSync(path.join(root,'src/components/training/DiTRewiringEditor.tsx'),'utf8');
 assert.ok(form.includes("onTransition={trainingMethod === 'full_finetune'"));
 assert.ok(form.includes('dit_structure_transition: undefined, resume_from_checkpoint: null'));
 assert.ok(editor.includes('transition === true'));
});


test('MOSS partition/refiner controls retain existing schema defaults and all three modes',()=>{
 const values={dit_partition_training_enabled:true,dit_partition_global_adapter_enabled:true,latent_refiner:'attach',latent_refiner_width:6,bundle_vae:true};
 for(const mode of ['joint','refiner_only','base_only']){
  const input={...values,latent_refiner_training_mode:mode};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
  }
 }
});


test('MOSS native flat partition depth controls survive presets and requests',()=>{
 const input={dit_partition_training_enabled:true,tread_enable:true,tread_drop_ratio:.5,tread_start_block:0,tread_end_block:2,
  block_skip_rate:.25,block_skip_protect_start:0,block_skip_protect_end:3,blockskip_enable:false,blockskip_front:1,blockskip_back:1};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Native flat grids support TREAD, stochastic depth and folded BlockSkip with per-tile replay plans'));
 assert.ok(form.includes('U-Net folded BlockSkip keeps dense teacher values and live dense structural gradients'));
});


test('MOSS Full refiner/depth modes retain request and preset transport',()=>{
 for(const mode of ['joint','refiner_only','base_only']){
  const input={latent_refiner:'attach',latent_refiner_width:6,latent_refiner_training_mode:mode,
   tread_enable:true,tread_drop_ratio:.5,tread_start_block:0,tread_end_block:2,dit_partition_training_enabled:true};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
  }
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Full local refiners support flat-grid depth plans in all three update modes'));
});


test('MOSS U-Net stochastic controls survive presets and requests',()=>{
 const input={dit_rewiring_mode:'inherit',block_skip_rate:.25,block_skip_protect_start:2,block_skip_protect_end:3,
  dit_partition_training_enabled:true,dit_partition_global_adapter_enabled:true};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('U-Net supports stochastic depth with a shared block mask across resolutions and teacher replay'));
 const section=form.split('MOSS training depth</h3>')[1].split('Quality and speed gains are unverified.')[0];
 assert.ok(section.includes('params.blockskip_enable'));
 assert.equal(section.includes('trainingMethod !== "relora"'),false);
});


test('MOSS U-Net routing controls survive presets and requests',()=>{
 const input={dit_rewiring_mode:'inherit',tread_enable:true,tread_drop_ratio:.5,tread_start_block:0,tread_end_block:2,
  block_skip_rate:.25,block_skip_protect_start:2,block_skip_protect_end:3,dit_partition_training_enabled:true};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('TREAD supports U-Net grids; pooling, upsampling and learned structural operators keep the full grid'));
 assert.ok(form.includes('U-Net folded BlockSkip keeps dense teacher values and live dense structural gradients'));
});


test('MOSS U-Net folded controls retain request and preset transport',()=>{
 const input={dit_rewiring_mode:'configure',blockskip_enable:true,
  blockskip_front:6,blockskip_back:6,dit_partition_training_enabled:true};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.deepEqual(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('identity joint-block surrogate gradients and live dense structural gradients'));
});


test('MOSS frozen block streaming retains controls and method-specific UI state',()=>{
 const input={blocks_to_swap:3,block_swap_h2d_only:true,block_swap_ring_size:1,
  gradient_checkpointing:true,gradient_accumulation_steps:3,use_ema:true,dit_partition_training_enabled:true};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.deepEqual(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const tree=ts.createSourceFile('TrainingConfig.tsx',form,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
 const expressions={};
 const visit=node=>{
  if(ts.isVariableDeclaration(node)&&node.initializer&&['mossFrozenBlockSwapAllowed'].includes(node.name.getText(tree)))
   expressions[node.name.getText(tree)]=node.initializer.getText(tree);
  ts.forEachChild(node,visit);
 };
 visit(tree);
 const allowed=(architecture,method,choice,fullRefiner=false)=>{
  const scope={isMossImageModel:architecture,trainingMethod:method,mossRefinerChoice:choice,mossFrozenRefiner:fullRefiner};
  return vm.runInNewContext(expressions.mossFrozenBlockSwapAllowed,scope);
 };
 assert.equal(allowed(true,'lora','off'),true);
 assert.equal(allowed(true,'controlnet','off'),true);
 assert.equal(allowed(true,'full_finetune','inherit',true),true);
 assert.equal(allowed(true,'full_finetune','inherit',false),false);
 for(const method of ['lora','controlnet'])assert.equal(allowed(true,method,'inherit'),true);
 assert.equal(allowed(true,'relora','inherit'),false);
 assert.equal(allowed(true,'relora','off'),false);
 assert.equal(allowed(false,'lora','off'),false);
 assert.ok(form.includes('LoRA/Control can combine partitions with H2D-only Block Swap'));
});


test('MOSS Full/ReLoRA partition streaming retains existing controls and explains host costs',()=>{
 const input={blocks_to_swap:3,block_swap_h2d_only:false,dit_partition_training_enabled:true,
  gradient_checkpointing:true,gradient_accumulation_steps:3,use_ema:true};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.deepEqual(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Full partitions use CPU weight/gradient masters with AdamW or Adafactor'));
 assert.ok(form.includes('ReLoRA partitions keep factors resident and refresh CPU merges'));
 assert.ok(form.includes('Host RAM and gradient transfer costs increase'));
});


test('MOSS depth and refiner controls survive conventional streaming round trips',()=>{
 const input={blocks_to_swap:3,block_swap_h2d_only:false,dit_partition_training_enabled:true,
  tread_enable:true,tread_start_block:0,tread_end_block:2,block_skip_rate:.25,
  latent_refiner:'attach',latent_refiner_width:6,latent_refiner_training_mode:'refiner_only'};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.deepEqual(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Partition and full-frame streaming support TREAD, stochastic depth and folded BlockSkip'));
 assert.ok(form.includes('Full also supports all refiner update modes'));
});


test('MOSS conventional streaming keeps the global clipping advisory accurate',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const gradClippingIgnoredReason:');
 const end=form.indexOf('})();',start)+5;
 assert.ok(start>=0 && end>start);
 const compiled=ts.transpileModule(form.slice(start,end)+';module.exports=gradClippingIgnoredReason;',
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 const evaluate=(trainingMethod,input,isMossImageModel=true)=>{
  const module={exports:{}};
  vm.runInNewContext(compiled,{module,params:input,trainingDefaults:{},optimizer:'adafactor',
   blocksToSwap:3,numOptimizerGroups:0,trainingMethod,isMossImageModel,
   maxGradNorm:input.max_grad_norm ?? 1,irisConventionalAdafactor:false,
   isSenseNovaModel:()=>false,baseModelPath:'base'});
  return module.exports;
 };
 for(const method of ['full_finetune','relora']){
  for(const input of [{dit_partition_training_enabled:true},{gradient_accumulation_steps:3},{use_ema:true},
   {tread_enable:true},{blockskip_enable:true},{block_skip_rate:.2},{latent_refiner:'attach'}])
   assert.equal(evaluate(method,input),undefined);
 }
 for(const method of ['lora','controlnet'])assert.equal(evaluate(method,{block_swap_h2d_only:true}),undefined);
 assert.match(evaluate('lora',{block_swap_h2d_only:false}),/Block Swap/);
 assert.match(evaluate('full_finetune',{dit_partition_training_enabled:true},false),/Block Swap/);
});


test('MOSS global summaries remain selectable and survive full-frame restoration',()=>{
 const input={dit_partition_training_enabled:false,dit_partition_global_adapter_enabled:true,
  dit_partition_global_rank:4,dit_partition_global_tokens:2,blocks_to_swap:3,optimizer:'adamw'};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const value=convert(input);for(const [key,wanted] of Object.entries(input))assert.deepEqual(value[key],wanted);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('(params.dit_partition_training_enabled || isMossImageModel) && ('));
 assert.ok(form.includes('MOSS global summaries support full-frame or tiled training'));
 assert.ok(form.includes('(!isMossImageModel && !params.dit_partition_training_enabled)'));
});

test('MOSS ConvRot modes and cache geometry survive preset and request round trips',()=>{
 for(const mode of ['auto','dequant','transient_bf16','cached_bf16','prefetch_bf16']){
  const input={qwen_convrot_training_forward:mode,qwen_convrot_backward_cache_blocks:3,qwen_convrot_backward_prefetch_depth:1};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
  }
 }
});

test('MOSS ConvRot controls allow resetting stale method overrides',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const convrotTrainingForward =');
 const end=form.indexOf(';',form.indexOf('const showConvRotTrainingControls',start))+1;
 const compiled=ts.transpileModule(form.slice(start,end)+';module.exports=showConvRotTrainingControls;',
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 const evaluate=(trainingMethod,mode,arch='moss',baseModelPath='base',mossFrozenRefiner=false)=>{
  const module={exports:{}};vm.runInNewContext(compiled,{module,trainingMethod,baseModelPath,mossFrozenRefiner,
   params:mode===undefined?{}:{qwen_convrot_training_forward:mode},trainingDefaults:{qwen_convrot_training_forward:'auto'},
   isMossImageModel:arch==='moss',isMingImageModel:arch==='ming',isQwenImage21Model:arch==='qwen'});return module.exports;
 };
 assert.equal(evaluate('lora',undefined),true);
 assert.equal(evaluate('controlnet','auto'),true);
 assert.equal(evaluate('full_finetune','auto','moss','base',true),true);
 for(const method of ['full_finetune','relora']){
  assert.equal(evaluate(method,'auto'),false);assert.equal(evaluate(method,'cached_bf16'),true);
 }
 assert.equal(evaluate('lora','auto','ming'),true);
 assert.equal(evaluate('lora','auto','qwen'),false);
 assert.equal(evaluate('lora','auto','qwen','INT8_CONVROT.safetensors'),true);
});

test('MOSS cache geometry follows explicit prefetch selection',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const expression=form.match(/\{(showConvRotTrainingControls && [^\n]+convrotTrainingForward === "prefetch_bf16"[^\n]+) \? \(/)[1];
 const evaluate=(convrotTrainingForward,isMossImageModel,trainingMethod='lora',mossFrozenRefiner=false)=>vm.runInNewContext(expression,
  {showConvRotTrainingControls:true,trainingMethod,convrotTrainingForward,isMossImageModel,mossFrozenRefiner});
 assert.equal(evaluate('auto',true),false);assert.equal(evaluate('prefetch_bf16',true),true);
 assert.equal(evaluate('prefetch_bf16',true,'controlnet'),true);
 assert.equal(evaluate('prefetch_bf16',true,'full_finetune',true),true);
 assert.equal(evaluate('prefetch_bf16',true,'full_finetune'),false);
 assert.equal(evaluate('prefetch_bf16',false,'controlnet'),false);
 assert.equal(evaluate('prefetch_bf16',true,'relora'),false);assert.equal(evaluate('auto',false),true);
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});

test('MOSS compile settings retain schema defaults and all documented modes',()=>{
 const modes=['off','default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs'];
 for(const mode of modes)for(const dynamic of [null,false,true]){
  const input={torch_compile:mode,torch_compile_dynamic:dynamic};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);assert.equal(output.torch_compile,mode);assert.equal(output.torch_compile_dynamic,dynamic);
  }
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('const trainingCompileMode = params.torch_compile ?? schemaTrainingDefaults?.torch_compile'));
 assert.ok(form.includes('value={trainingCompileMode ?? ""}'));
 for(const mode of modes.slice(1))assert.ok(form.includes(`<option value="${mode}">`));
 assert.ok(form.includes('streamed modes disable CUDA graphs for reused slots'));
 const result=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((result.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});


test('Compile dynamic defaults preserve explicit Auto overrides',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const trainingCompileDynamic =');const end=form.indexOf(';',start)+1;
 const compiled=ts.transpileModule(form.slice(start,end)+';module.exports=trainingCompileDynamic;',
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 for(const [input,expected] of [[{},false],[{torch_compile_dynamic:null},null],[{torch_compile_dynamic:true},true]]){
  const module={exports:{}};vm.runInNewContext(compiled,{module,params:input,schemaTrainingDefaults:{torch_compile_dynamic:false}});
  assert.equal(module.exports,expected);
 }
});

test('MOSS optimizer partitions preserve request fields and schema defaults',()=>{
 const input={num_optimizer_groups:3,blocks_to_swap:3,block_swap_ring_size:2,optimizer:'adamw',gradient_accumulation_steps:1,use_ema:false};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const numOptimizerGroups =');const end=form.indexOf(';',start)+1;
 const compiled=form.slice(start,end)+';module.exports=numOptimizerGroups;';
 for(const [input,wanted] of [[{},4],[{num_optimizer_groups:0},0],[{num_optimizer_groups:3},3]]){
  const module={exports:{}};vm.runInNewContext(ts.transpileModule(compiled,{compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText,{module,params:input,schemaTrainingDefaults:{num_optimizer_groups:4}});assert.equal(module.exports,wanted);
 }
 assert.ok(form.includes('preserving caption/Qwen rates and schedules'));
 assert.ok(form.includes('Every MNT backward updates weights'));
});

test('MOSS stale optimizer groups can be disabled after Block Swap is cleared',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const condition=form.match(/\{(!fusedGroupsUnsupported && \(blocksToSwap > 0 \|\| \(\(baseModelArch === "iris_3b" \|\| isMossImageModel\) && numOptimizerGroups !== undefined && numOptimizerGroups > 0\)\)) && \(/)[1];
 const show=(blocksToSwap,numOptimizerGroups,isMossImageModel=true)=>vm.runInNewContext(condition,
  {blocksToSwap,numOptimizerGroups,isMossImageModel,baseModelArch:isMossImageModel?"moss_image":"anima",fusedGroupsUnsupported:false});
 assert.equal(show(0,3),true);assert.equal(show(0,0),false);assert.equal(show(0,3,false),false);assert.equal(show(3,0),true);
 assert.ok(form.includes('updateParam("num_optimizer_groups", 0)} className="text-xs underline">Disable optimizer groups'));
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});

test('MOSS compile and eager-refiner modes survive request and preset restoration',()=>{
 for(const mode of ['joint','refiner_only','base_only']){
  const input={torch_compile:'default',torch_compile_dynamic:false,latent_refiner:'inherit',
   latent_refiner_training_mode:mode,latent_refiner_width:128,bundle_vae:true};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
  }
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('Local refiners stay eager in joint, refiner-only and base-only modes'));
 assert.ok(form.includes('complete-canvas refinement after partition assembly'));
 assert.ok(form.includes('streamed modes disable CUDA graphs for reused slots'));
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});


test('MOSS compile modes remain selectable and round-trip for every training method',()=>{
 for(const method of ['lora','relora','full_finetune','controlnet']){
  const input={training_method:method,torch_compile:'default',torch_compile_dynamic:true};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);assert.equal(output.torch_compile,'default');assert.equal(output.torch_compile_dynamic,true);
  }
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('resident or streamed LoRA, ReLoRA, Full and Control training'));
 assert.ok(form.includes('Qwen and Control branches stay eager'));
 assert.ok(!form.includes('disabled={isMossImageModel && trainingMethod !== "full_finetune"}'));
});

test('MOSS CPU checkpoint flags preserve all request and preset combinations',()=>{
 for(const method of ['lora','relora','full_finetune','controlnet'])for(const cpu of [false,true])for(const pinned of [false,true]){
  const input={training_method:method,gradient_checkpointing:true,cpu_offload_checkpointing:cpu,async_cpu_offload_checkpointing:pinned};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);assert.equal(output.cpu_offload_checkpointing,cpu);assert.equal(output.async_cpu_offload_checkpointing,pinned);
  }
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 for(const key of ['cpu_offload_checkpointing','async_cpu_offload_checkpointing']){
  const checked=`Boolean(params.${key} ?? trainingDefaults?.${key})`;
  assert.ok(form.includes(`checked={${checked}}`));
  for(const [value,defaultValue,wanted] of [[undefined,undefined,false],[undefined,true,true],[false,true,false],[true,false,true]]){
   assert.equal(vm.runInNewContext(checked,{params:{[key]:value},trainingDefaults:{[key]:defaultValue}}),wanted);
  }
  assert.ok(form.includes(`updateParam("${key}", event.target.checked)`));
 }
 assert.ok(form.includes('async mode takes precedence'));
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});


test('MOSS stale CPU checkpoint offload remains clearable after disabling checkpointing',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 for(const key of ['cpu_offload_checkpointing','async_cpu_offload_checkpointing']){
  const expression=`params.gradient_checkpointing === false && !params.${key}`;
  assert.ok(form.includes(`disabled={${expression}}`));
  for(const [checkpointing,enabled,wanted] of [[false,false,true],[false,true,false],[true,false,false],[true,true,false]]){
   assert.equal(vm.runInNewContext(expression,{params:{gradient_checkpointing:checkpointing,[key]:enabled}}),wanted);
  }
 }
});


test('MOSS async checkpoint budget follows the schema and survives preset restoration',()=>{
 for(const budget of [64,2048,16384]){
  const input={async_cpu_offload_checkpointing:true,activation_offload_pinned_budget_mb:budget};
  for(const convert of [params.presetConfigToParams,params.passThroughParams])assert.equal(convert(input).activation_offload_pinned_budget_mb,budget);
 }
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const activationPinnedBudgetMb =');const end=form.indexOf(';',start)+1;
 const code=ts.transpileModule(form.slice(start,end)+';module.exports=activationPinnedBudgetMb;',
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 for(const [input,defaults,wanted] of [[{},64,64],[{activation_offload_pinned_budget_mb:128},64,128],[{},undefined,undefined]]){
  const module={exports:{}};vm.runInNewContext(code,{module,params:input,trainingDefaults:{activation_offload_pinned_budget_mb:defaults}});assert.equal(module.exports,wanted);
 }
 assert.ok(form.includes('Shared pinned arena budget (MB)'));
 assert.ok(form.includes('shared with async activation dispatch'));
 const syntax=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
 assert.deepEqual((syntax.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});

test('activation dispatcher controls read schema defaults and preserve explicit overrides',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const cases=[
  ['activationDispatchEnable','activation_dispatch_enable',true,false],
  ['activationDispatchAllowBatchReduction','activation_dispatch_allow_batch_reduction',false,true],
  ['activationDispatchMarginGb','activation_dispatch_margin_gb',2.5,0],
  ['activationTransferMode','activation_offload_transfer_mode','async','sync'],
 ];
 for(const [variable,key,defaultValue,explicit] of cases){
  const start=form.indexOf(`const ${variable} =`);assert.ok(start>=0);
  const statement=form.slice(start,form.indexOf(';',start)+1);
  const code=ts.transpileModule(statement+`;module.exports=${variable};`,
   {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
  for(const [input,defaults,wanted] of [[{},undefined,undefined],[{},defaultValue,defaultValue],[{[key]:explicit},defaultValue,explicit]]){
   const module={exports:{}};vm.runInNewContext(code,{module,params:input,trainingDefaults:{[key]:defaults}});assert.equal(module.exports,wanted);
  }
 }
 assert.ok(form.includes('checked={Boolean(activationDispatchEnable)}'));
 assert.ok(form.includes('disabled={activationDispatchAllowBatchReduction === undefined}'));
 assert.ok(form.includes('disabled={activationTransferMode === undefined}'));
 assert.ok(form.includes('{activationTransferMode === "async" && ('));
 assert.ok(!form.includes('updateParam("activation_dispatch_margin_gb", 1.0)'));
 for(const method of ['lora','full_finetune','relora','controlnet'])for(const mode of ['sync','async'])for(const allow of [false,true]){
  const input={training_method:method,activation_dispatch_enable:true,activation_offload_transfer_mode:mode,
   activation_dispatch_allow_batch_reduction:allow,activation_dispatch_margin_gb:0};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);for(const [key,value] of Object.entries(input))if(key!=='training_method')assert.equal(output[key],value);
  }
 }
});

test('MOSS Control depth LR explains paired blocks and uses schema defaults',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const start=form.indexOf('const lrLayerDecay =');const end=form.indexOf(';',start)+1;
 const code=ts.transpileModule(form.slice(start,end)+';module.exports=lrLayerDecay;',
  {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021}}).outputText;
 for(const [input,defaults,wanted] of [[{},undefined,undefined],[{},.75,.75],[{lr_layer_decay:1},.75,1]]){
  const module={exports:{}};vm.runInNewContext(code,{module,params:input,trainingDefaults:{lr_layer_decay:defaults}});assert.equal(module.exports,wanted);
 }
 assert.ok(form.includes('defaultValue={trainingDefaults?.lr_layer_decay as number | undefined}'));
 assert.ok(form.includes('lrLayerDecay !== undefined'));
 assert.ok(form.includes('Control residual blocks follow the matching DiT depth'));
 assert.ok(form.includes('older unmapped Control states need a fresh run'));
 for(const method of ['lora','full_finetune','relora','controlnet']){
  const input={training_method:method,lr_layer_decay:.5,lr_group_schedules:{controlnet:'cosine',text_encoder:'linear'}};
  for(const convert of [params.presetConfigToParams,params.passThroughParams]){
   const output=convert(input);assert.equal(output.lr_layer_decay,.5);assert.deepEqual(output.lr_group_schedules,input.lr_group_schedules);
  }
 }
});


test('MOSS frozen FP8 selection and explicit clearing survive presets and request transport', () => {
  assert.ok(params.PARAM_KEYS.includes('fp8_base_dtype'));
  for (const value of [null, 'fp8_e4m3fn', 'fp8_e5m2']) {
    assert.equal(params.presetConfigToParams({ fp8_base_dtype: value }).fp8_base_dtype, value);
    assert.equal(params.passThroughParams({ fp8_base_dtype: value }).fp8_base_dtype, value);
  }
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  assert.ok(form.includes('Frozen DiT FP8 weights (adapters / partial Full / ReLoRA)'));
  assert.ok(form.includes('trainingDefaults?.fp8_base_dtype'));
  assert.ok(form.includes('disabled={(trainingMethod === "lora" && weightDecompose && !mossControlText) || !trainingDefaults}'));
  assert.ok(form.includes('updateParam("fp8_base_dtype", null)'));
  const api = fs.readFileSync(path.join(root, 'src/utils/api.ts'), 'utf8');
  assert.ok(api.includes('fp8_base_dtype?: string | null;'));
});


test('MOSS native codec layout and learning-rate factors survive edit and requests', () => {
  for (const policy of ['auto','target','legacy']) {
    const input={vae_swap_channel_policy:policy,vae_swap_io_lr_factor:7,vae_swap_bridge_lr_factor:3};
    for (const convert of [params.presetConfigToParams,params.passThroughParams]) {
      const output=convert(input);assert.equal(output.vae_swap_channel_policy,policy);
      assert.equal(output.vae_swap_io_lr_factor,7);assert.equal(output.vae_swap_bridge_lr_factor,3);
    }
  }
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  assert.ok(form.includes('Target VAE channels'));
  assert.ok(form.includes('Fresh swaps use the target VAE channel count'));
  assert.ok(form.includes('(baseModelArch === "anima" || isMossImageModel) && (["vae_swap_io_lr_factor", "vae_swap_bridge_lr_factor"]'));
});


test('MOSS H2D-only selection inherits the served default and preserves an explicit false', () => {
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  const checked=form.match(/checked=\{(Boolean\(params\.block_swap_h2d_only[^\n]+)\}/)[1];
  for (const [input,served,wanted] of [[{},true,true],[{},false,false],[{block_swap_h2d_only:false},true,false],[{block_swap_h2d_only:true},false,true]]) {
    assert.equal(vm.runInNewContext(checked,{params:input,trainingDefaults:{block_swap_h2d_only:served}}),wanted);
  }
  assert.ok(form.includes('H2D-only keeps LoRA/Control adapters resident'));
  assert.ok(form.includes('Full/ReLoRA support conventional host-gradient or merge-refresh streaming'));
  assert.ok(form.includes('Full needs a frozen component, skipped blocks or refiner-only mode.'));
});

test('MOSS Control exposes depth transforms and preserves their saved settings',()=>{
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 const before=form.split('MOSS training depth</h3>')[0].slice(-400);
 assert.equal(before.includes('trainingMethod !== "controlnet"'),false);
 assert.ok(form.includes('Control keeps spatial residuals dense before each routed DiT block'));
 const input={blockskip_enable:true,blockskip_front:1,blockskip_back:1,
  tread_enable:false,tread_drop_ratio:0,block_skip_rate:0};
 for(const convert of [params.presetConfigToParams,params.passThroughParams]){
  const output=convert(input);for(const [key,value] of Object.entries(input))assert.equal(output[key],value);
 }
});


test('MOSS optimizer warmstart path survives presets and is gated to explicit Full requests',()=>{
 const input={moss_optimizer_warmstart_path:'C:/run/moss_optimizer_seed.pt'};
 for(const convert of [params.presetConfigToParams,params.passThroughParams])assert.equal(convert(input).moss_optimizer_warmstart_path,input.moss_optimizer_warmstart_path);
 const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
 assert.ok(form.includes('moss_optimizer_warmstart_path: isMossImageModel && trainingMethod === "full_finetune"'));
 assert.ok(form.includes('params.moss_optimizer_warmstart_path ?? DEFAULT_PARAMS.moss_optimizer_warmstart_path'));
 assert.ok(form.includes('Normal resume uses its saved optimizer and does not need this file'));
});

test('MOSS Control path can be pasted outside the registry and restored for edit', () => {
  const form = fs.readFileSync(path.join(root, 'src/components/training/TrainingConfig.tsx'), 'utf8');
  const parsed = ts.createSourceFile('TrainingConfig.tsx', form, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const candidates = [];
  function walk(node) {
    if (ts.isJsxElement(node) && node.openingElement.tagName.getText(parsed) === 'div' && node.getText(parsed).includes('Pretrained ControlNet (optional)')) candidates.push(node.getText(parsed));
    ts.forEachChild(node, walk);
  }
  walk(parsed);candidates.sort((a,b)=>a.length-b.length);assert.ok(candidates.length);
  const code = `export function Field({isMossImageModel,controlnetPretrainedPath,availableControlNets,updateParam}:any){return (${candidates[0]});}`;
  const built = ts.transpileModule(code, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX }, reportDiagnostics: true });
  assert.equal((built.diagnostics || []).filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
  const mod={exports:{}};
  vm.runInNewContext(built.outputText,{exports:mod.exports,module:mod,require:name=>{assert.equal(name,'react/jsx-runtime');return {jsx:(type,props)=>({type,props}),jsxs:(type,props)=>({type,props})};}});
  const values=[],custom='M:/runs/converted/moss_image_adapter.safetensors';
  const render=(moss=true,available=[])=>mod.exports.Field({isMossImageModel:moss,controlnetPretrainedPath:custom,availableControlNets:available,updateParam:(...a)=>values.push(a)});
  const nodes=(node,out=[])=>{if(!node||typeof node!=='object')return out;if(Array.isArray(node)){node.forEach(x=>nodes(x,out));return out;}out.push(node);nodes(node.props?.children,out);return out;};
  const view=nodes(render());const input=view.find(x=>x.props?.['aria-label']==='MOSS Control initialization path');
  assert.equal(input.props.value,custom);input.props.onChange({target:{value:'M:/new/seed.safetensors'}});
  assert.deepEqual(values,[['controlnet_pretrained_path','M:/new/seed.safetensors']]);
  assert.equal(view.filter(x=>x.type==='option'&&x.props.value===custom).length,1);
  assert.equal(nodes(render(true,[{path:custom,name:'registered'}])).filter(x=>x.type==='option'&&x.props.value===custom).length,1);
  assert.equal(nodes(render(false)).some(x=>x.props?.['aria-label']==='MOSS Control initialization path'),false);
  assert.equal(params.presetConfigToParams({controlnet_pretrained_path:custom}).controlnet_pretrained_path,custom);
  assert.equal(params.passThroughParams({controlnet_pretrained_path:custom}).controlnet_pretrained_path,undefined);
  assert.match(form,/controlnet_pretrained_path: trainingMethod === "controlnet" && params.controlnet_pretrained_path \? params.controlnet_pretrained_path : undefined/);
  assert.match(form,/optimizerや学習位置は引き継ぎません/);
});


test('MOSS weights-only adapter initialization preserves edits and method-gated input', () => {
  const key='moss_adapter_initialization_path',seed='M:/runs/converted/moss_image_adapter.safetensors';
  assert.equal(params.presetConfigToParams({[key]:seed})[key],seed);
  assert.equal(params.passThroughParams({[key]:seed})[key],seed);
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  const parsed=ts.createSourceFile('TrainingConfig.tsx',form,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
  const candidates=[];
  function walk(node) {
    if(ts.isJsxExpression(node)&&node.expression&&node.getText(parsed).includes('MOSS adapter initialization (optional local path)')) candidates.push(node.expression.getText(parsed));
    ts.forEachChild(node,walk);
  }
  walk(parsed);candidates.sort((a,b)=>a.length-b.length);assert.ok(candidates.length);
  const source=`export function Field({isMossImageModel,trainingMethod,params,DEFAULT_PARAMS,updateParam}:any){return (${candidates[0]});}`;
  const built=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021,jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
  assert.equal((built.diagnostics||[]).filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
  const mod={exports:{}};
  vm.runInNewContext(built.outputText,{exports:mod.exports,module:mod,require:name=>{assert.equal(name,'react/jsx-runtime');return {jsx:(type,props)=>({type,props}),jsxs:(type,props)=>({type,props})};}});
  const nodes=(node,out=[])=>{if(!node||typeof node!=='object')return out;if(Array.isArray(node)){node.forEach(x=>nodes(x,out));return out;}out.push(node);nodes(node.props?.children,out);return out;};
  const changes=[];
  const render=(moss,method,value=seed)=>mod.exports.Field({isMossImageModel:moss,trainingMethod:method,params:{[key]:value},DEFAULT_PARAMS:{[key]:'server-default'},updateParam:(...args)=>changes.push(args)});
  for(const method of ['lora','relora']) {
    const input=nodes(render(true,method)).find(x=>x.type==='input');
    assert.equal(input.props.value,seed);input.props.onChange({target:{value:'M:/new/seed.safetensors'}});
    assert.equal(nodes(render(true,method,null)).find(x=>x.type==='input').props.value,'server-default');
  }
  assert.deepEqual(changes,[[key,'M:/new/seed.safetensors'],[key,'M:/new/seed.safetensors']]);
  for(const method of ['full_finetune','controlnet','vae_decoder'])assert.equal(render(true,method),false);
  assert.equal(render(false,'lora'),false);
  assert.match(form,/moss_adapter_initialization_path: isMossImageModel && \(trainingMethod === "lora" \|\| trainingMethod === "relora"\)/);
});


test('MOSS ordinary LoRA can explicitly inherit saved FP32 materialization without widening other architectures', () => {
  const form=fs.readFileSync(path.join(root,'src/components/training/TrainingConfig.tsx'),'utf8');
  const parsed=ts.createSourceFile('TrainingConfig.tsx',form,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
  const candidates=[];let request;
  function walk(node) {
    if(ts.isJsxExpression(node)&&node.expression&&node.getText(parsed).includes('Allow explicit quantized-base dequantization')) candidates.push(node.expression.getText(parsed));
    if(ts.isPropertyAssignment(node)&&node.name.getText(parsed)==='full_finetune_dequantize_int8_base')request=node.initializer.getText(parsed);
    ts.forEachChild(node,walk);
  }
  walk(parsed);candidates.sort((a,b)=>a.length-b.length);assert.ok(candidates.length&&request);
  const source=`export function Field({isQwenImage21Model,isMingImageModel,isMossImageModel,isIris3BModel=false,trainingMethod,params,DEFAULT_PARAMS,updateParam}:any){return (${candidates[0]});}
export function Request({isQwenImage21Model,isMingImageModel,isMossImageModel,isIris3BModel=false,trainingMethod,params}:any){return (${request});}`;
  const built=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2021,jsx:ts.JsxEmit.ReactJSX},reportDiagnostics:true});
  assert.equal((built.diagnostics||[]).filter(x=>x.category===ts.DiagnosticCategory.Error).length,0);
  const mod={exports:{}};
  vm.runInNewContext(built.outputText,{exports:mod.exports,module:mod,require:name=>{assert.equal(name,'react/jsx-runtime');return {jsx:(type,props)=>({type,props}),jsxs:(type,props)=>({type,props})};}});
  const nodes=(node,out=[])=>{if(!node||typeof node!=='object')return out;if(Array.isArray(node)){node.forEach(x=>nodes(x,out));return out;}out.push(node);nodes(node.props?.children,out);return out;};
  const changes=[];
  for(const method of ['lora','relora','full_finetune']) {
    const context={isMossImageModel:true,trainingMethod:method,params:{full_finetune_dequantize_int8_base:true},DEFAULT_PARAMS:{full_finetune_dequantize_int8_base:false},updateParam:(...args)=>changes.push(args)};
    const input=nodes(mod.exports.Field(context)).find(x=>x.type==='input');
    assert.equal(input.props.checked,true);input.props.onChange({target:{checked:false}});
    assert.equal(mod.exports.Request(context),true);
  }
  assert.deepEqual(changes,Array(3).fill(['full_finetune_dequantize_int8_base',false]));
  for(const selected of [{isQwenImage21Model:true},{isMingImageModel:true},{}]) {
    const arch={isQwenImage21Model:false,isMingImageModel:false,isMossImageModel:false,...selected};
    assert.equal(mod.exports.Field({...arch,trainingMethod:'lora'}),false);
    assert.equal(mod.exports.Request({...arch,trainingMethod:'lora',params:{full_finetune_dequantize_int8_base:true}}),undefined);
  }
  for(const method of ['controlnet','vae_decoder'])assert.equal(mod.exports.Request({isMossImageModel:true,trainingMethod:method,params:{full_finetune_dequantize_int8_base:true}}),undefined);
  assert.match(form,/initializer or resume; it requires FP32/);
});
