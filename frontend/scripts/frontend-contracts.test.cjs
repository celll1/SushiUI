const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

const sourceRoot = path.resolve(__dirname, '../src');
const imageParameterArchitectures = require('../tests/fixtures/image-parameter-architectures.json');
const generationPolicyFixture = require('../tests/fixtures/generation-parameter-architectures.json');
function imageModelGet(type = 'anima', policy = imageParameterArchitectures) {
  return async url => {
    assert.equal(url, '/models/current');
    return {data: {loaded: true, model_info: {type, image_parameter_architectures: policy,
      generation_parameter_architectures: {...generationPolicyFixture.policy, image: policy}}}};
  };
}

test('image requests use the loaded architecture and omit foreign defaults on all four routes', async () => {
  let arch = 'anima';
  const sent = [], client = {get: url => imageModelGet(arch)(url),
    interceptors: {request: {use() {}}, response: {use() {}}},
    async post(url, form) { sent.push(form); return {data: {success: true}}; }};
  const api = load('utils/api.ts', {axios: {default: {create: () => client}}, './websocket': {},
    './attentionSettings': {resolveSparseAttention: x => x ?? '', resolveGlobalAttentionType: x => x ?? 'normal',
      resolveGlobalAttentionImpl: x => x ?? 'conduit'}, './trainingCapabilities': {}});
  const image = new Blob(['fixture']);
  const params = {prompt: 'a lantern', cfg_scale: 0, cross_attention_kv_cache: false,
    ...Object.fromEntries(Object.keys(imageParameterArchitectures).map(key => [key, false])),
    text_encoder_quantization: 'int8',
    moss_image_options: {slg_scale: 0}, anima_partition: {mode: 'auto', halo_tokens: 16, max_target_tokens: 4096},
    qwen_image_21_partition: {mode: 'off'}, ming_image_01_partition: {mode: 'off'}, sd_partition: {mode: 'off'}};
  const before = structuredClone(params);
  for (arch of generationPolicyFixture.architectures.image) {
    for (const name of ['generateTxt2Img', 'generateImg2Img', 'generateInpaint', 'generateOutpaint']) {
      await api[name](params, image, image);
      const form = sent.at(-1);
      for (const [key, owners] of Object.entries(imageParameterArchitectures)) {
        assert.equal(form.has(key), owners.includes(arch), `${arch}/${name}/${key}`);
      }
      assert.equal(form.get('cfg_scale'), '0');
      assert.equal(form.get('cross_attention_kv_cache'), ['sd15','sdxl','anima'].includes(arch) ? 'false' : null);
      assert.deepEqual(params, before);
    }
  }
  arch = 'anima';
  await api.generateTxt2Img({...params, moss_image_options: {invalid: true}});
  assert.equal(sent.at(-1).has('moss_image_options'), false);
  client.get = async () => {throw new Error('model lookup failed');};
  const count = sent.length;
  await assert.rejects(api.generateTxt2Img(params), /model lookup failed/);
  assert.equal(sent.length, count);
});

test('all 20 architectures preserve explicit scalars and defer omitted defaults in their generation transports', async () => {
  let arch = 'anima';
  const sent = [], client = {get: url => imageModelGet(arch)(url),
    interceptors: {request: {use() {}}, response: {use() {}}},
    async post(url, body) {sent.push({url, body}); return {data: {success: true}};}};
  const api = load('utils/api.ts', {axios: {default: {create: () => client}}, './websocket': {},
    './attentionSettings': {resolveSparseAttention: x => x ?? '', resolveGlobalAttentionType: x => x ?? 'normal',
      resolveGlobalAttentionImpl: x => x ?? 'conduit', resolveGlobalAttentionMethod: x => x ?? 'normal'}, './trainingCapabilities': {}});
  const image = new Blob(['synthetic']), methods = {
    image: ['generateTxt2Img','generateImg2Img','generateInpaint','generateOutpaint'],
    video: ['generateTxt2Vid','generateImg2Vid','generateRef2Vid','generateOutpaintVideo','generateInpaintVideo'],
    audio: ['generateTxt2Aud','generateAud2Aud','generateOutpaintAudio'],
  };
  for (const [modality, architectures] of Object.entries(generationPolicyFixture.architectures)) for (arch of architectures) {
    for (const method of methods[modality]) {
      const invoke = p => method === 'generateRef2Vid' ? api[method](p, {images:[],videos:[],audios:[]})
        : method === 'generateOutpaintVideo' ? api[method](p, image, undefined, [])
        : api[method](p, image, image);
      const payload = () => sent.at(-1).body instanceof FormData ? Object.fromEntries(sent.at(-1).body.entries())
        : JSON.parse(JSON.stringify(sent.at(-1).body));
      await invoke({prompt: 'synthetic'});
      for (const key of ['steps','cfg_scale','num_inference_steps','inference_steps','audio_duration','width','height','seed'])
        assert.equal(Object.hasOwn(payload(),key), false, `${arch}/${method}/omitted ${key}`);
      const p = {prompt:'synthetic', seed:0, ancestral_seed:0, steps:9, cfg_scale:0, denoising_strength:0, mask_blur:0,
        timestep_shift:2.4, cfg_norm:'channel', original_size_w:0, original_size_h:0, original_size_scale:1.3,
        num_inference_steps:20, guidance_scale:0, inference_steps:8, shift:2.2, audio_duration:60,
        h3_attention_temporal_radius:0, fuse_output_proj:false, yue2_nar_kv_cache:false,
        yue2_cot:'full', yue2_abc_max_tokens:42, temperature:.8, flow_guidance_scale:1.7};
      const before=structuredClone(p);await invoke(p);const out=payload();
      assert.equal(String(out.seed),'0');assert.deepEqual(p,before);
      for (const [key, owners] of Object.entries(generationPolicyFixture.policy[modality])) {
        if (!owners.includes(arch)) assert.equal(Object.hasOwn(out,key),false,`${arch}/${method}/foreign ${key}`);
      }
      if (modality==='image') {
        assert.equal(out.steps,'9'); assert.equal(out.cfg_scale,'0');
        if(method!=='generateTxt2Img')assert.equal(out.denoising_strength,'0');
        if(['generateInpaint','generateOutpaint'].includes(method))assert.equal(out.mask_blur,'0');
        if(arch==='sdxl')assert.equal(out.original_size_scale,'1.3');
        if(['anima','sensenova'].includes(arch))assert.equal(out.timestep_shift,'2.4');
      } else if (modality==='audio' && arch==='yue2' && method==='generateTxt2Aud') {
        assert.equal(out.yue2_nar_kv_cache,false);assert.equal(out.guidance_scale,0);
      }
    }
  }
});

test('ACE Music reference fields reach aud2aud and audio outpaint only when set, and the phrase builder posts its form', async () => {
  const sent = [], client = {get: imageModelGet('ace_music'), interceptors: {request: {use() {}}, response: {use() {}}},
    async post(url, body) {sent.push({url, body: Object.fromEntries(body.entries())}); return {data: {score: 'X:1'}};}};
  const api = load('utils/api.ts', {axios: {default: {create: () => client}}, './websocket': {},
    './attentionSettings': {resolveSparseAttention: x => x ?? '', resolveGlobalAttentionType: x => x ?? 'normal',
      resolveGlobalAttentionImpl: x => x ?? 'conduit', resolveGlobalAttentionMethod: x => x ?? 'normal'}, './trainingCapabilities': {}});
  const song = new Blob(['synthetic']);
  for (const method of ['generateAud2Aud', 'generateOutpaintAudio']) {
    await api[method]({prompt: '', ace_music_reference_strength: 8, ace_music_reference_start_sec: 0,
      ace_music_reference_seconds: 4}, song);
    assert.equal(sent.at(-1).body.ace_music_reference_strength, '8', method);
    assert.equal(sent.at(-1).body.ace_music_reference_start_sec, '0', method);
    assert.equal(sent.at(-1).body.ace_music_reference_seconds, '4', method);
    await api[method]({prompt: '', ace_music_edit_lyrics: '[Outro]'}, song);
    assert.equal(sent.at(-1).body.ace_music_edit_lyrics, '[Outro]', method);
    await api[method]({prompt: '', ace_music_edit_lyrics: ''}, song);
    assert.equal(Object.hasOwn(sent.at(-1).body, 'ace_music_edit_lyrics'), false, method);
    await api[method]({prompt: '', ace_music_reference_start_sec: null, ace_music_reference_seconds: null}, song);
    assert.equal(Object.hasOwn(sent.at(-1).body, 'ace_music_reference_start_sec'), false, method);
    assert.equal(Object.hasOwn(sent.at(-1).body, 'ace_music_reference_seconds'), false, method);
    const guide = {ace_music_guide_strength: 0.4, ace_music_guide_span: 0.3, ace_music_guide_start_sec: 0,
      ace_music_guide_seconds: 4, ace_music_guide_image_id: 1235, ace_music_render_mode: 'whole'};
    await api[method]({prompt: '', ...guide}, song);
    for (const [key, value] of Object.entries(guide)) assert.equal(sent.at(-1).body[key], String(value), `${method} ${key}`);
    await api[method]({prompt: '', ace_music_guide_strength: 0, ace_music_guide_start_sec: null,
      ace_music_guide_seconds: null, ace_music_guide_image_id: null}, song);
    assert.equal(sent.at(-1).body.ace_music_guide_strength, '0', method);
    for (const key of ['ace_music_guide_span', 'ace_music_guide_start_sec', 'ace_music_guide_seconds', 'ace_music_guide_image_id']) {
      assert.equal(Object.hasOwn(sent.at(-1).body, key), false, `${method} ${key}`);
    }
  }
  const {aceMusicGuideOptional} = load('components/generation/AceMusicGuideControls.tsx', {'react/jsx-runtime': {},
    '../common/Input': {}, '../common/Select': {}, '../common/Slider': {}, '@/utils/api': {}});
  const optional = {ace_music_guide_start_sec: 0, ace_music_guide_seconds: null, ace_music_guide_image_id: 7};
  assert.deepEqual(aceMusicGuideOptional({...optional, ace_music_guide_strength: 0}), {});
  assert.deepEqual(aceMusicGuideOptional({...optional, ace_music_guide_strength: 0.4}),
    {ace_music_guide_start_sec: 0, ace_music_guide_image_id: 7});
  await api.buildAceMusicReferenceScore({target_audio: song, at_sec: 12.5, mode: 'replace', level: 'skeleton',
    transpose: false, source_image_id: 7, source_start_sec: null, source_end_sec: 20, reference_bpm: undefined});
  const {url, body} = sent.at(-1);
  assert.equal(url, '/audio/ace-music/reference-score');
  assert.deepEqual(Object.keys(body).sort(), ['at_sec', 'level', 'mode', 'source_end_sec', 'source_image_id', 'target_audio', 'transpose']);
  assert.deepEqual([body.at_sec, body.mode, body.level, body.transpose, body.source_image_id], ['12.5', 'replace', 'skeleton', 'false', '7']);
});

test('the queued Inpaint selector preserves model, sampler and preview settings through the real multipart transport', async () => {
  const name=path.join(sourceRoot,'components/generation/GenerationQueueProcessor.tsx');
  const source=ts.createSourceFile(name,fs.readFileSync(name,'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
  let initializer;
  const visit=n=>{if(ts.isVariableDeclaration(n)&&n.name.getText(source)==='apiParams')initializer=n.initializer;ts.forEachChild(n,visit);};
  visit(source);assert(initializer);
  const pick=new Function('p',`return (${initializer.getText(source)});`);
  const p={prompt:'synthetic',moss_image_options:{slg_scale:0},ancestral_seed:0,img2img_fix_steps:false,
    attention_impl:'diffusers',prompt_chunking_mode:'native',max_prompt_chunks:0,
    fbcache_cache_branch:1,use_torch_compile:true,preview_predicted_x0:false,preview_decoder:'taesd'};
  const picked=pick(p);
  for(const key of Object.keys(p))assert.deepEqual(picked[key],p[key],key);
  const sent=[],client={get:imageModelGet('moss_image'),interceptors:{request:{use(){}},response:{use(){}}},
    async post(url,body){sent.push(body);return{data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './attentionSettings':{resolveSparseAttention:x=>x??'',resolveGlobalAttentionType:x=>x??'normal',resolveGlobalAttentionImpl:x=>x??'conduit'},'./trainingCapabilities':{}});
  const image=new Blob(['synthetic']);await api.generateInpaint(picked,image,image);
  const form=sent.at(-1);
  for(const [key,value]of Object.entries(p))assert.equal(form.get(key),typeof value==='object'?JSON.stringify(value):String(value),key);
  for(const panel of ['Txt2ImgPanel','Img2ImgPanel','InpaintPanel']){
    const code=fs.readFileSync(path.join(sourceRoot,`components/generation/${panel}.tsx`),'utf8');
    assert(code.includes('attention_impl: mainParams.attention_impl'));
    assert(code.includes('sparse_attention: mainParams.sparse_attention'));
  }
});

test('Anima partition preview uses the model halo/alignment and exposes an impossible ceiling', () => {
  const {partitionPreview, area} = load('utils/qwenPartition.ts');
  assert.throws(() => partitionPreview({mode: 'auto', halo_tokens: 80, max_target_tokens: 4096}, 92, 52, 2), /4784/);
  const plan = partitionPreview({mode: 'manual', halo_tokens: 80, max_target_tokens: 4096,
    layout: {axis: 'y', ratio: .5, first: null, second: null}}, 92, 52, 2);
  assert.equal(plan.regions.length, 2);
  assert.deepEqual(plan.regions.map(r => area(r.input)), [4784, 4784]);
  const jsx = (type, props) => ({type, props}), text = node => Array.isArray(node) ? node.map(text).join('')
    : node && typeof node === 'object' ? text(node.props?.children) : String(node ?? '');
  const modelInfo = {anima_partition_geometry: {pixel_token_stride: 16, grid_multiple: 2,
    minimum_halo_tokens: 80, token_multiplier: 1, global_adapter: true, execution: 'local'}};
  const Component = load('components/common/QwenPartitionControls.tsx', {
    react: {useState: value => [value, () => {}], useRef: () => ({current: null})},
    'react/jsx-runtime': {jsx, jsxs: jsx}, '@/contexts/StartupContext': {useStartup: () => ({modelInfo})},
    '@/utils/qwenPartition': {partitionPreview, area},
  }).default;
  const value = {mode: 'auto', halo_tokens: 16, max_target_tokens: 4096};
  const render = () => text(Component({architecture: 'anima', value,
    onChange: () => assert.fail('must not alter settings'), width: 832, height: 1472}));
  const rendered = render();
  assert.match(rendered, /Effective halo: 80/); assert.match(rendered, /4784/);
  Object.assign(modelInfo.anima_partition_geometry, {execution: 'stagewise_v1', minimum_halo_tokens: 0, global_adapter: false});
  const stagewise = render();
  assert.match(stagewise, /Fine-stage halo: 16/);
  assert.match(stagewise, /2 regions/);
  assert.match(stagewise, /largest input 3224 target tokens/);
  assert.match(stagewise, /Halo \(spatial patch tokens\)/);
  assert.equal(value.halo_tokens, 16);
});

test('initial CFG controls use served defaults and allow disabling incompatible saved settings', () => {
  const changes=[],jsx=(type,props)=>({type,props});
  const walk=(node,out=[])=>{if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;};
  const defaults={cfg_initial_update_enabled:false,cfg_initial_update_max_rms:.031,cfg_initial_update_sigma_min:.82,sampler:'euler'};
  const component=load('components/generation/AdvancedCfgControls.tsx',{
    '@/contexts/StartupContext':{useStartup:()=>({generationDefaults:{txt2img:defaults},modelInfo:{type:'anima'}})},
    '@/utils/api':{},'react/jsx-runtime':{jsx,jsxs:jsx},
  }).InitialCfgControls;
  let nodes=walk(component({values:{},onChange:p=>changes.push(p)}));
  let box=nodes.find(n=>n.type==='input'&&n.props.type==='checkbox');
  assert.equal(box.props.checked,false);assert.equal(box.props.disabled,false);
  box.props.onChange({target:{checked:true}});
  assert.deepEqual(changes[0],{cfg_initial_update_enabled:true,cfg_initial_update_max_rms:.031,cfg_initial_update_sigma_min:.82});
  nodes=walk(component({values:{cfg_initial_update_enabled:true,sampler:'heun'},onChange:p=>changes.push(p)}));
  box=nodes.find(n=>n.type==='input'&&n.props.type==='checkbox');
  assert.equal(box.props.disabled,false);box.props.onChange({target:{checked:false}});
  assert.equal(changes.at(-1).cfg_initial_update_enabled,false);
});

test('all four image transports preserve the initial CFG contract and omit unset defaults', async () => {
  const sent=[],client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push({url,form});return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},
    './websocket':{wsClient:{isConnected:()=>false}},'./attentionSettings':{
      resolveGlobalAttentionType:v=>v??'normal',resolveSparseAttention:v=>v??'',resolveGlobalAttentionImpl:v=>v??'conduit',resolveGlobalAttentionMethod:v=>v??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  for(const enabled of [undefined,false,true]){
    const p={prompt:'a lantern',cfg_initial_update_enabled:enabled,
      cfg_initial_update_max_rms:enabled===undefined?undefined:.031,cfg_initial_update_sigma_min:enabled===undefined?undefined:0};
    for(const [name,args] of [['generateTxt2Img',[p]],['generateImg2Img',[p,image]],['generateInpaint',[p,image,image]],['generateOutpaint',[p,image]]]){
      await api[name](...args);
      const form=sent.at(-1).form;
      for(const key of ['cfg_initial_update_enabled','cfg_initial_update_max_rms','cfg_initial_update_sigma_min'])
        assert.equal(form.get(key),p[key]===undefined?null:String(p[key]));
    }
  }
});

function partitionFixture() {
  return {patch_height:8,patch_width:16,regions:[
    {core:{top:0,left:0,bottom:8,right:8}}, {core:{top:0,left:8,bottom:8,right:16}}]};
}

test('partition composition follows served architecture capabilities and serialized loop settings', () => {
  const {imagePartitionMode,unavailablePartitionConditions}=load('utils/partitionOverlay.ts');
  const cfg={mode:'auto',max_target_tokens:512,halo_tokens:0};
  for(const [arch,key] of [['sd15','sd_partition'],['sdxl','sd_partition'],['anima','anima_partition'],
    ['qwen_image_21','qwen_image_21_partition'],['ming_image_01','ming_image_01_partition']]) {
    assert.equal(imagePartitionMode({},arch,{[key]:cfg}),'auto');
    assert.equal(imagePartitionMode({[key]:JSON.stringify({...cfg,mode:'off'})},arch,{[key]:cfg}),'off');
  }
  const entries=[{}, {is_reference_guide:true}, {is_style_transfer:true},{}];
  assert.deepEqual(unavailablePartitionConditions(entries,{controlnet:false,reference_guide:true,style_transfer:true}),['controlnet']);
  assert.deepEqual(unavailablePartitionConditions(entries,{controlnet:true,reference_guide:true,style_transfer:true}),[]);
  assert.deepEqual(unavailablePartitionConditions([{is_lllite:true}],{controlnet:true,reference_guide:true,style_transfer:true}),['lllite']);
  assert.deepEqual(unavailablePartitionConditions([{is_lllite:true}],{controlnet:true,reference_guide:true,style_transfer:true,lllite:true}),[]);
});

test('executed partition geometry validates coverage and draws internal cores without duplicate halo lines', () => {
  const {animaPartitionLayout,partitionLines,containedImageRect,partitionResultParameters}=load('utils/partitionOverlay.ts');
  const actual=partitionFixture(),parameters={anima_partition_actual:actual};
  assert.deepEqual(animaPartitionLayout(JSON.stringify(parameters)),actual);
  assert.deepEqual(partitionLines(actual),[[8,0,8,8]]);
  assert.deepEqual(containedImageRect(500,500,400,200),{left:0,top:125,width:500,height:250});
  assert.deepEqual(containedImageRect(800,400,200,400),{left:300,top:0,width:200,height:400});
  for(const value of [null,{},'{bad', {mode:'auto',max_target_tokens:64}, {...actual,patch_height:NaN},
    {...actual,regions:[actual.regions[0],actual.regions[0]]}, {...actual,regions:[actual.regions[0]]}])
    assert.equal(animaPartitionLayout(value),null);
  const empty={anima_partition_actual:null,sd_partition_actual:null,qwen_image_21_partition_actual:null,ming_image_01_partition_actual:null,partition_actual:null};
  assert.deepEqual(partitionResultParameters({image:{parameters:JSON.stringify(parameters)}}),{...empty,...parameters,partition_actual:actual});
  assert.deepEqual(partitionResultParameters({image:{parameters:{}}}),empty);
  for(const key of ['sd_partition_actual','qwen_image_21_partition_actual','ming_image_01_partition_actual']) {
    const result=partitionResultParameters({image:{parameters:{[key]:actual}}});
    assert.deepEqual(animaPartitionLayout(result),actual);
  }
  const tJunction={patch_height:8,patch_width:16,regions:[actual.regions[0],
    {core:{top:0,left:8,bottom:4,right:16}}, {core:{top:4,left:8,bottom:8,right:16}}]};
  assert.deepEqual(partitionLines(animaPartitionLayout(tJunction)),[[8,0,8,8],[8,4,16,4]]);
});

test('partition toggles synchronize preview and enlarged views and follow contained image geometry', () => {
  const {hookHarness}=require('./test-hook-harness.cjs');
  const previous={window:global.window,localStorage:global.localStorage,ResizeObserver:global.ResizeObserver};
  global.window=new EventTarget();const storage=new Map();
  global.localStorage={getItem:key=>storage.get(key)??null,setItem:(key,value)=>storage.set(key,value)};
  global.ResizeObserver=class {observe(){} disconnect(){}};
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}
    if(node&&typeof node==='object'){result.push(node);walk(node.props?.children,result);}return result;};
  const create=()=>hookHarness(react=>load('components/common/PartitionImage.tsx',{react,
    'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/partitionOverlay':load('utils/partitionOverlay.ts')}).default);
  const pane=create(),viewer=create();let loaded=0;
  const props={src:'fixture://rectangle',partition:partitionFixture(),onLoad:()=>loaded++};
  const render=h=>walk(h.render(props));
  const mount=h=>{const nodes=render(h),img=nodes.find(n=>n.type==='img');
    img.props.ref.current={naturalWidth:400,naturalHeight:200,
      getBoundingClientRect:()=>({left:10,top:20,width:500,height:500}),
      parentElement:{getBoundingClientRect:()=>({left:10,top:20}),clientLeft:0,clientTop:0,scrollLeft:0,scrollTop:0}};
    img.props.onLoad({});};
  try {
    mount(pane);mount(viewer);assert.equal(loaded,2);
    let nodes=render(pane);assert.equal(nodes.find(n=>n.type==='svg').props.style.top,125);
    assert.equal(nodes.find(n=>n.type==='svg').props.style.height,250);
    const button=nodes.find(n=>n.type==='button');assert.equal(button.props['aria-pressed'],true);
    assert.equal(button.props['data-image-viewer-interactive'],'true');
    button.props.onClick({stopPropagation(){}});
    for(const h of [pane,viewer]){nodes=render(h);assert(!nodes.some(n=>n.type==='svg'));
      assert.equal(nodes.find(n=>n.type==='button').props['aria-pressed'],false);}
    props.partition=null;assert(!render(pane).some(n=>n.type==='button'));
  } finally {pane.unmount();viewer.unmount();Object.assign(global,previous);}
});

test('queue progress clears partition geometry between loop items and on explicit full-canvas fallback', () => {
  const {hookHarness}=require('./test-hook-harness.cjs'),helper=load('utils/generationIdentity.ts');
  let progress,lifecycle;const jsx=(type,props)=>({type,props});
  const h=hookHarness(react=>{
    react.createContext=()=>({Provider:'provider'});
    return load('contexts/GenerationQueueContext.tsx',{react,'react/jsx-runtime':{jsx,jsxs:jsx},
      '@/contexts/StartupContext':{useStartup:()=>({modelInfo:queuedIdentityInfo()})},'@/utils/generationIdentity':helper,
      '@/utils/attentionSettings':{resolveSparseAttention:x=>x??''},...queueContextStubs(),
      '@/utils/websocket':{wsClient:{...queueWsStub(),subscribe(callback){progress=callback;},
        subscribeToGenerationEvents(callback){lifecycle=callback;}}}}).GenerationQueueProvider;
  });
  const value=()=>h.render({children:null}).props.value,oldLog=console.log;console.log=()=>{};
  try {
    for(const step of [0,1])value().addToQueue({type:'txt2img',panel:'txt2img',params:{prompt:'fixture'},loopGroupId:'g',loopStepIndex:step});
    value().startNextInQueue();value();
    const send=geometry=>{progress(1,2,'step','preview',undefined,undefined,geometry);return value().progressSnapshot;};
    assert.deepEqual(send(partitionFixture()).partitionActual,partitionFixture());
    assert.deepEqual(send(undefined).partitionActual,partitionFixture());
    assert.equal(send(null).partitionActual,null);
    send(partitionFixture());value().completeCurrentItem();value().startNextInQueue();value();
    assert.equal(send(undefined).partitionActual,undefined);
    const ownId=value().currentItem.id,before=value().progressSnapshot;
    const origin=(serverId,generationId,clientRequestId=null)=>({serverId,generationId,generationType:'txt2img',clientRequestId});
    progress(5,9,'external','other',undefined,undefined,undefined,origin('A',70));
    assert.equal(value().progressSnapshot,before);
    assert.deepEqual(value().externalGenerations.map(entry=>[entry.generationId,entry.step,entry.panel]),[[70,5,'txt2img']]);
    progress(2,9,'own','mine',undefined,undefined,undefined,origin('A',71,ownId));
    assert.deepEqual([value().progressSnapshot.step,value().progressSnapshot.previewImage],[2,'mine']);
    assert.equal(value().externalGenerations.length,1);
    value().registerOwnRequestId('studio-job');
    progress(3,9,'studio','studio',undefined,undefined,undefined,origin('A',72,'studio-job'));
    lifecycle({type:'generation_started',server_id:'A',generation_id:72,generation_type:'txt2img',client_request_id:'studio-job',started_at:''});
    assert.deepEqual(value().externalGenerations.map(entry=>entry.generationId),[70]);
    assert.equal(value().progressSnapshot.step,2);
    lifecycle({type:'generation_failed',server_id:'A',generation_id:70,generation_type:'txt2img',client_request_id:null,error:'x'});
    progress(6,9,'late','late',undefined,undefined,undefined,origin('A',70));
    assert.deepEqual([value().externalGenerations.length,value().externalFailures.map(item=>item.key)],[0,['A:70']]);
    progress(1,4,'restarted','new',undefined,undefined,undefined,origin('B',70));
    assert.deepEqual(value().externalGenerations.map(entry=>[entry.serverId,entry.generationId,entry.step]),[['B',70,1]]);
  } finally {h.unmount();console.log=oldLog;}
});

function queueContextStubs() {
  return {'@/utils/externalGenerations':load('utils/externalGenerations.ts'),
    '@/contexts/AuthContext':{useAuth:()=>({isAuthenticated:true,isAuthEnabled:false,isLoading:false})},
    '@/utils/api':{getGenerationStatus:async()=>({active_generations:[]}),getImage:async()=>null}};
}

function queueWsStub() {
  return {connect(){},subscribe(){},unsubscribe(){},subscribeToGenerationEvents(){},unsubscribeFromGenerationEvents(){},
    subscribeToConnect(){},unsubscribeFromConnect(){}};
}

function loopModel(regions = [{id:'middle', parent:null, down_factor:[2,2]}], extra = {}) {
  return {type:'anima', dit_rewiring_token_stride:16,
    dit_rewiring_spec:{regions, ...extra}};
}

test('loop geometry aligns Anima absolute and scaled dimensions to the nearest valid grid', () => {
  const {loopDimensionMultiples,roundLoopDimension}=load('utils/loopGenerationInheritance.ts');
  const multiples=loopDimensionMultiples(loopModel(),true);
  assert.deepEqual(multiples,{width:32,height:32});
  assert.equal(roundLoopDimension(1200,multiples.width),1216);
  assert.equal(roundLoopDimension(1600,multiples.height),1600);
  assert.equal(roundLoopDimension(1199,multiples.width),1184);
  assert.equal(roundLoopDimension(960*1.25,multiples.width),1216);
  assert.equal(roundLoopDimension(1,multiples.width),32);
  for(const value of [0,-1,NaN,Infinity])assert.throws(()=>roundLoopDimension(value,32));
  assert.deepEqual(loopDimensionMultiples({type:'anima',dit_rewiring_token_stride:16}),{width:16,height:16});
});

test('loop geometry combines nested and sibling axes without reducing phase grids', () => {
  const {loopDimensionMultiples}=load('utils/loopGenerationInheritance.ts');
  const regions=[{id:'outer',parent:null,down_factor:[2,1]},
    {id:'inner',parent:'outer',down_factor:[4,2]},
    {id:'sibling',parent:null,down_factor:[1,4]}];
  assert.deepEqual(loopDimensionMultiples(loopModel(regions),true),{width:64,height:128});
  const phase=[{id:'phase',parent:null,down_factor:[2,2]}];
  assert.deepEqual(loopDimensionMultiples(loopModel(phase,{phase_regions:['phase']}),true),{width:32,height:32});
  for(const parent_grid of [{source_stride:16,target_stride:32},{source_stride:16,target_stride:8}]) {
    const model=loopModel(undefined,{parent_grid});model.dit_rewiring_token_stride=parent_grid.target_stride;
    assert.deepEqual(loopDimensionMultiples(model,true),{width:32,height:32});
  }
  assert.deepEqual(loopDimensionMultiples(loopModel(undefined,{token_lift:'anima_parent_2x2_v1'}),true),{width:16,height:16});
});

test('loop geometry preserves declared Iris constraints and rejects missing or changed frozen geometry', () => {
  const {loopDimensionMultiples,validateFrozenLoopGeometry}=load('utils/loopGenerationInheritance.ts');
  const iris={type:'iris_3b',generation_dimension_multiples:{width:64,height:32}};
  assert.deepEqual(loopDimensionMultiples(iris,true),{width:64,height:32});
  assert.deepEqual(loopDimensionMultiples({type:'sensenova',token_pixel_width:32},true),{width:32,height:32});
  assert.equal(loopDimensionMultiples({type:'sdxl'},true),undefined);
  assert.equal(loopDimensionMultiples({type:'iris_3b'}),undefined);
  assert.throws(()=>loopDimensionMultiples({type:'iris_3b'},true),/unavailable/);
  assert.throws(()=>loopDimensionMultiples({...loopModel(),dit_rewiring_token_stride:0},true),/unavailable/);
  assert.throws(()=>loopDimensionMultiples(loopModel([{id:'child',parent:'missing',down_factor:[2,2]}]),true),/unavailable/);
  validateFrozenLoopGeometry({width:32,height:32},loopModel());
  validateFrozenLoopGeometry(iris.generation_dimension_multiples,iris);
  validateFrozenLoopGeometry(undefined,null);
  assert.throws(()=>validateFrozenLoopGeometry({width:32,height:32},loopModel([])),/changed/);
  assert.throws(()=>validateFrozenLoopGeometry({width:32,height:32},null),/changed/);
});

test('loop editor displays aligned presets and compounds scale across enabled steps', () => {
  const {hookHarness}=require('./test-hook-harness.cjs');
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const previousStorage=global.localStorage;global.localStorage={getItem:()=>null};
  let config={enabled:true,decodeMode:'every',steps:[
    {id:'first',enabled:true,sizeMode:'absolute',width:1200,height:1600,linkAspectRatio:false,controlnets:[]},
    {id:'disabled',enabled:false,sizeMode:'absolute',width:999,height:999,controlnets:[]},
    {id:'scaled',enabled:true,sizeMode:'scale',scale:1.25,width:999,height:999,controlnets:[]}]};
  const harness=hookHarness(react=>load('components/generation/LoopGenerationPanel.tsx',{
    './AdvancedCfgControls':{default:()=>null},
    react,'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/loopGenerationInheritance':load('utils/loopGenerationInheritance.ts'),
    '@/utils/loopControlNetFlags':load('utils/loopControlNetFlags.ts'),...Object.fromEntries(['Button','Slider','Select','Input','ControlNetSelector'].map(name=>[`../common/${name}`,{default:name}]))
  }).default);
  const render=()=>walk(harness.render({arch:'anima',dimensionMultiples:{width:32,height:32},
    config,onChange:value=>{config=value;},mode:'img2img',mainWidth:960,mainHeight:1280}));
  try {
    let nodes=render();nodes.find(n=>n.type==='button'&&n.props.children?.[1]===1).props.onClick();
    nodes=render();const width=nodes.find(n=>n.type==='Slider'&&n.props.label==='Width');
    assert.equal(width.props.value,1216);assert.equal(width.props.step,32);
    width.props.onChange({target:{value:'1200'}});assert.equal(config.steps[0].width,1216);
    nodes=render();nodes.find(n=>n.type==='button'&&n.props.children?.[1]===3).props.onClick();
    nodes=render();const scale=nodes.find(n=>n.type==='Slider'&&n.props.label?.startsWith('Scale'));
    assert.equal(scale.props.label,'Scale (1536x2016)');
    scale.props.onChange({target:{value:'1.5'}});
    assert.equal(config.steps[2].width,1824);assert.equal(config.steps[2].height,2400);
  } finally {harness.unmount();global.localStorage=previousStorage;}
});

test('Anima fusion mode survives presets and training request restoration', () => {
  const params = load('components/training/trainingParams.ts');
  for (const mode of ['native_norm', 'fused_norm']) {
    const values = {anima_fuse_pointwise: true, anima_fusion_mode: mode};
    for (const key of Object.keys(values)) assert(params.PARAM_KEYS.includes(key));
    const restored = params.presetConfigToParams(values);
    for (const key of Object.keys(values)) assert.equal(params.passThroughParams(restored)[key], values[key]);
  }
  assert.equal(params.passThroughParams({anima_fuse_pointwise: false}).anima_fuse_pointwise, false);
});

test('Anima fusion defaults follow architecture/method while explicit edits and legacy values win', () => {
  const {resolveAnimaFusionSettings: resolve} = load('components/training/animaFusionSettings.ts');
  const defaults = {anima_fuse_pointwise:false, anima_fusion_mode:'native_norm',
    _anima_full_fusion_defaults:{anima_fuse_pointwise:true, anima_fusion_mode:'fused_norm'}};
  const auto = new Set();
  const state = {anima_fuse_pointwise:false, anima_fusion_mode:'native_norm'};
  assert.deepEqual(resolve(state, defaults, 'anima', 'full_finetune', auto), defaults._anima_full_fusion_defaults);
  for (const [arch,method] of [['sdxl','full_finetune'],['anima','lora'],['anima','controlnet']]) {
    assert.deepEqual(resolve(state, defaults, arch, method, auto), state);
  }
  assert.deepEqual(resolve(state, defaults, 'anima', 'full_finetune', new Set(Object.keys(state))), state);
  assert.deepEqual(resolve(state, defaults, 'anima', 'full_finetune', new Set(['anima_fuse_pointwise'])),
    {anima_fuse_pointwise:false, anima_fusion_mode:'fused_norm'});
});

test('Hub checkpoint settings survive saved presets and request pass-through', () => {
  const params = load('components/training/trainingParams.ts');
  const values = {hf_upload_enabled:true,hf_upload_account:'org',hf_upload_repo_name:'',hf_upload_keep_last:1,
    hf_upload_private:false,hf_upload_gated:'manual',hf_upload_max_retries:0,hf_upload_retry_cooldown_seconds:60,hf_upload_squash_history:true};
  for (const key of Object.keys(values)) assert(params.PARAM_KEYS.includes(key));
  const restored = params.presetConfigToParams(values);
  for (const key of Object.keys(values)) assert.equal(restored[key], values[key]);
  for (const key of Object.keys(values)) assert.equal(params.passThroughParams(restored)[key], values[key]);
});

test('Hub controls use served defaults, preserve false/zero and refuse invalid numeric input', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const Component=load('components/training/HubUploadOptions.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx}}).default;
  const defaults={hf_upload_enabled:true,hf_upload_account:'org',hf_upload_repo_name:'',hf_upload_keep_last:7,
    hf_upload_private:true,hf_upload_gated:'manual',hf_upload_max_retries:3,hf_upload_retry_cooldown_seconds:60,hf_upload_squash_history:true};
  const changes=[];let view=Component({params:{hf_upload_private:false,hf_upload_max_retries:0},defaults,onChange:(k,v)=>changes.push([k,v])});
  let inputs=walk(view).filter(n=>n.type==='input');
  assert.equal(inputs[0].props.checked,true);
  const numbers=inputs.filter(n=>n.props.type==='number');assert.deepEqual(numbers.map(n=>n.props.value),[7,0,60]);
  assert.equal(inputs.find(n=>n.props.type==='checkbox'&&n!==inputs[0]).props.checked,false);
  numbers[0].props.onChange({currentTarget:{valueAsNumber:NaN}});assert.deepEqual(changes,[]);
  numbers[0].props.onChange({currentTarget:{valueAsNumber:1}});assert.deepEqual(changes,[['hf_upload_keep_last',1]]);
  view=Component({params:{hf_upload_enabled:false},defaults,onChange:()=>{}});
  assert.equal(walk(view).filter(n=>n.type==='input').length,1);
});

test('Hub progress separates measured hashing from network phases and follows the queue after training', () => {
  const jsx = (type, props) => ({type, props});
  const walk = node => Array.isArray(node) ? node.flatMap(walk)
    : node && typeof node === 'object' ? [node, ...walk(node.props?.children)] : [];
  const {default: Component, hubUploadInProgress} = load('components/training/HubUploadStatus.tsx', {
    'react/jsx-runtime': {jsx, jsxs: jsx}, 'react': {useRef: current => ({current}), useEffect() {}, useState: value => [value, () => {}]},
    '@/utils/api': {},
  });
  const progress = value => walk(Component({runId: 42, value, onRefresh() {}})).find(node => node.props.role === 'progressbar');
  assert.equal(progress({state: 'hashing', bytes_hashed: 1, bytes_total: 4}).props['aria-valuenow'], 25);
  assert.equal(progress({state: 'hashing'}).props['aria-valuenow'], undefined);
  const verifying = progress({state: 'uploading', phase: 'verifying', bytes_hashed: 4, bytes_total: 4});
  assert.equal(verifying.props['aria-valuenow'], undefined);
  assert.match(verifying.props['aria-label'], /Verifying/);
  assert.equal(progress({state: 'completed'}), undefined);
  assert(hubUploadInProgress({state: 'cooldown'}));
  assert(hubUploadInProgress({state: 'completed', queued_step: 43}));
  assert(!hubUploadInProgress({state: 'completed'}));
  assert(!hubUploadInProgress({state: 'blocked', queued_step: 43}));
});

function load(relative, stubs = {}, expose = '') {
  const filename = path.resolve(sourceRoot, relative);
  const source = fs.readFileSync(filename, 'utf8');
  const compiled = ts.transpileModule(source, { compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX,
  } }).outputText;
  const instance = new Module(filename, module);
  instance.filename = filename;
  instance.paths = Module._nodeModulePaths(path.dirname(filename));
  const original = instance.require.bind(instance);
  instance.require = id => {
    if (Object.hasOwn(stubs, id)) return stubs[id];
    if (id.startsWith('.')) {
      const resolved = path.resolve(path.dirname(filename), id);
      if (fs.existsSync(`${resolved}.ts`)) return load(path.relative(sourceRoot, `${resolved}.ts`), stubs);
    }
    return original(id);
  };
  instance._compile(compiled + (expose ? `\nexports.helpers = { ${expose} };` : ''), filename);
  return instance.exports;
}

test('training caption fields exclude metadata and retain unavailable selection until the owner changes it', async () => {
  const {hookHarness}=require('./test-hook-harness.cjs'),changes=[],jsx=(type,props)=>({type,props});
  const walk=(node,out=[])=>{if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;};
  const fields=[
    {caption_type:'caption',field_category:'training',total_count:35271,is_tags_format:false},
    {caption_type:'tags',field_category:'training',total_count:35259,is_tags_format:true},
    {caption_type:'caption_provenance.model',field_category:'metadata',total_count:15856,is_tags_format:false},
  ];
  const h=hookHarness(react=>load('components/datasets/CaptionProcessingSettings.tsx',{
    react,'react/jsx-runtime':{jsx,jsxs:jsx},'../common/NumberInput':()=>null,'@/utils/api':{
      listCaptionProcessingPresets:async()=>[],getDatasetCaptionTypes:async()=>({caption_types:fields}),
    },
  }).default);
  const props={datasetId:45,config:{caption_types:['caption_provenance.model']},onChange:value=>changes.push(value)};
  h.render(props);await new Promise(setImmediate);
  let nodes=walk(h.render(props));
  const radios=nodes.filter(n=>n.type==='input'&&n.props.type==='radio');
  assert.equal(radios.length,3);
  assert(radios.every(n=>n.props.name==='caption_type_45'&&!n.props.checked));
  assert(nodes.some(n=>n.props.role==='alert'));
  assert.deepEqual(changes,[]);
  const captionLabel=nodes.find(n=>n.type==='label'&&walk(n).some(c=>c.type==='span'&&c.props.children==='caption'));
  walk(captionLabel).find(n=>n.type==='input').props.onChange();
  assert.deepEqual(changes[0].caption_types,['caption']);
  nodes=walk(h.render({...props,config:changes[0]}));
  assert(!nodes.some(n=>n.props.role==='alert'));
  h.unmount();
});

test('training caption field requests ignore old datasets and support retry after errors', async () => {
  const {hookHarness,deferred}=require('./test-hook-harness.cjs'),tasks=[],jsx=(type,props)=>({type,props});
  const walk=(node,out=[])=>{if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;};
  const h=hookHarness(react=>load('components/datasets/CaptionProcessingSettings.tsx',{
    react,'react/jsx-runtime':{jsx,jsxs:jsx},'../common/NumberInput':()=>null,'@/utils/api':{
      listCaptionProcessingPresets:async()=>[],
      getDatasetCaptionTypes(id){const task=deferred();tasks.push({id,...task});return task.promise;},
    },
  }).default);
  const config={caption_types:[]},props=id=>({datasetId:id,config,onChange:()=>assert.fail('unexpected config mutation')});
  h.render(props(1));h.render(props(2));
  tasks[1].resolve({caption_types:[{caption_type:'new_caption',field_category:'training'}]});
  await new Promise(setImmediate);
  tasks[0].resolve({caption_types:[{caption_type:'old_caption',field_category:'training'}]});
  await new Promise(setImmediate);
  let nodes=walk(h.render(props(2)));
  assert(nodes.some(n=>n.props.children==='new_caption'));
  assert(!nodes.some(n=>n.props.children==='old_caption'));
  h.render(props(3));const oldError=console.error;console.error=()=>{};
  try {tasks[2].reject(new Error('offline'));await new Promise(setImmediate);} finally {console.error=oldError;}
  nodes=walk(h.render(props(3)));
  assert(nodes.some(n=>n.props.role==='alert'));
  nodes.find(n=>n.type==='button'&&n.props.children==='Retry').props.onClick();
  h.render(props(3));assert.equal(tasks[3].id,3);h.unmount();
  tasks[3].resolve({caption_types:[]});await new Promise(setImmediate);
});

// Exercise the component's handlers with persistent hook slots and parent commits.
function numberInput(initial) {
  let props = { ...initial };
  const slots = [];
  let cursor = 0;
  let effects = [];
  const commits = [];
  const react = {
    useState(initialValue) {
      const slot = cursor++;
      if (!(slot in slots)) slots[slot] = initialValue;
      return [slots[slot], value => { slots[slot] = typeof value === 'function' ? value(slots[slot]) : value; }];
    },
    useRef(value) { const slot = cursor++; return slots[slot] ??= { current: value }; },
    useEffect(effect, deps) {
      const slot = cursor++;
      if (!slots[slot] || deps.some((value, i) => value !== slots[slot][i])) effects.push(effect);
      slots[slot] = deps;
    },
  };
  const component = load('components/common/NumberInput.tsx', {
    react, '@/lib/utils': { cn: (...values) => values.filter(Boolean).join(' ') },
  }).default;
  return {
    commits,
    render() {
      cursor = 0; effects = [];
      const element = component({ ...props, onCommit(value) { commits.push(value); props.value = value; } });
      effects.forEach(effect => effect());
      return element.props;
    },
  };
}

test('unset numeric input stays blank and does not commit NaN or an invented default', () => {
  for (const value of [undefined, null]) {
    const input = numberInput({ value });
    assert.equal(input.render().value, '');
    input.render().onBlur();
    assert.deepEqual(input.commits, []);
  }
});

test('numeric drafts preserve editing, integer rounding and explicit zero', () => {
  const input = numberInput({ value: undefined });
  input.render().onFocus();
  input.render().onChange({ target: { value: '12.6' } });
  assert.equal(input.render().value, '12.6');
  input.render().onBlur();
  assert.equal(input.render().value, '13');
  input.render().onChange({ target: { value: '0' } });
  assert.equal(input.commits.at(-1), 0);
});

test('clearing a committed value reverts on blur and explicit defaults still apply', () => {
  const input = numberInput({ value: 5 });
  input.render().onFocus();
  input.render().onChange({ target: { value: '' } });
  input.render().onBlur();
  assert.equal(input.render().value, '5');
  const withDefault = numberInput({ value: undefined, defaultValue: 7 });
  withDefault.render().onBlur();
  assert.deepEqual(withDefault.commits, [7]);
});

test('numeric snapping remains bounded after rounding', () => {
  const input = numberInput({ value: 64, snap: 64, min: 10, max: 200 });
  input.render().onChange({ target: { value: '31.4' } });
  assert.equal(input.commits.at(-1), 10);
  input.render().onChange({ target: { value: '500' } });
  assert.equal(input.commits.at(-1), 200);
});

test('unset slider wheel input is ignored; range-origin values and bounds are respected', () => {
  const Slider = load('components/common/Slider.tsx').default;
  const values = [];
  const render = value => Slider({ value, min: 0, max: 10, onChange: event => values.push(event.target.value) });
  const range = render(undefined).props.children[1].props.children[0];
  const wheel = valueAsNumber => ({ deltaY: -1, currentTarget: { valueAsNumber }, preventDefault() {}, stopPropagation() {} });
  range.props.onWheel(wheel(NaN));
  assert.deepEqual(values, []);
  range.props.onWheel(wheel(4));
  render(10).props.children[1].props.children[0].props.onWheel(wheel(10));
  assert.deepEqual(values, ['5', '10']);
});

test('bounds use served defaults and user limits without inventing a missing value', () => {
  const { resolveBound } = load('utils/paramBounds.ts');
  assert.equal(resolveBound('width', null, null, undefined), undefined);
  assert.equal(resolveBound('width', null, null, 0), 0);
  const registry = { width: { builtin: 2048 } };
  assert.equal(resolveBound('width', registry, { width: 4096 }, 512), 4096);
  assert.equal(resolveBound('width', registry, { width: 4096 }, 512, 1024), 1024);
  assert.equal(resolveBound('width', registry, null, 8192), 8192);
});

test('tag caches preserve legacy entries and reject incompatible alias payloads', () => {
  const { restoreTagIndex, restoreAliasIndex } = load('utils/tagSuggestions.ts', {}, 'restoreTagIndex, restoreAliasIndex').helpers;
  const restored = restoreTagIndex([['ca', [{ tag: 'CAT', count: 8 }]]]);
  assert.deepEqual(restored.get('ca'), [{ tag: 'CAT', normalizedTag: 'cat', count: 8 }]);
  assert.equal(restoreTagIndex([['cat', { originalTag: 'cat', displayName: '猫' }]]), null);
  assert.equal(restoreAliasIndex([['ca', [{ tag: 'cat', count: 8 }]]]), null);
  assert.deepEqual(restoreAliasIndex([['ねこ', { originalTag: 'cat', displayName: '猫' }]]).get('ねこ'),
    { originalTag: 'cat', displayName: '猫' });
});

test('H3 manifests validate every count before restoring reference slots', async () => {
  const old = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  let raw;
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => raw } });
  try {
    const { restoreH3References } = load('utils/h3ReferenceStorage.ts', {
      '@/utils/mediaInputStorage': { loadMediaInput: async key => ({ name: key }), saveMediaInput() {}, deleteMediaInput() {} },
    });
    const valid = { version: 1, imageCount: 1, videoCount: 0, videoAudioCount: 0, audioCount: 0, referenceImageSize: 'match' };
    raw = JSON.stringify(valid);
    assert.equal((await restoreH3References('probe')).references.images.length, 1);
    for (const value of [undefined, -1, 0.5, '1', 1e30]) {
      raw = JSON.stringify({ ...valid, imageCount: value });
      assert.equal(await restoreH3References('probe'), null);
    }
  } finally {
    if (old) Object.defineProperty(globalThis, 'localStorage', old);
    else delete globalThis.localStorage;
  }
});

test('metric bulk selection delegates to the supplied scale-group policy', () => {
  const Picker = load('components/training/MetricSeriesPicker.tsx').default;
  const inventory = [{ key: 'loss', family: 'loss' }, { key: 'other-loss', family: 'loss' }];
  let selected;
  const tree = Picker({ inventory, selected: new Set(), onChange: value => { selected = value; },
    addable: (_, items) => new Set(items.filter(item => item.key === 'loss').map(item => item.key)),
    blocked: new Map(), axisTag: () => 'L', collapsed: new Set(), onCollapsedChange() {}, canSwap: false, onSwap() {} });
  const allButton = tree.props.children[0].props.children[0];
  allButton.props.onClick();
  assert.deepEqual([...selected], ['loss']);
});

test('affine mask validation checks adjacent masks after narrowing the keyframe array', () => {
  const { validateVideoMaskManifest } = load('utils/videoMaskTimeline.ts');
  const result = validateVideoMaskManifest({ keyframes: [
    { id: 'a', frame: 0, maskId: 'first', interpolationToNext: 'affine' },
    { id: 'b', frame: 5, maskId: 'second', interpolationToNext: 'hold' },
  ] });
  assert(result.errors.some(error => error.includes('affine requires the same maskId')));
});

test('temporary-image reference detection always returns a boolean and preserves empty-value guards', () => {
  const { isTempImageRef } = load('utils/tempImageStorage.ts', { './api': {} });
  for (const value of ['', undefined, null, 'https://example.invalid/image.png']) assert.equal(isTempImageRef(value), false);
  assert.equal(isTempImageRef('temp_img://sample.png'), true);
});

test('progress SSE remains dynamic, forwards events and closes its socket on cancellation', async () => {
  const { EventEmitter } = require('node:events');
  const sockets = [];
  class Socket extends EventEmitter {
    constructor(url) { super(); this.url = url; this.closed = false; sockets.push(this); }
    close() { this.closed = true; this.emit('close', 1000, Buffer.from('fixture')); }
  }
  const route = load('app/api/progress/route.ts', { ws: { default: Socket } });
  assert.equal(route.dynamic, 'force-dynamic');
  assert.equal(sockets.length, 0);
  const response = await route.GET({});
  const reader = response.body.getReader();
  sockets[0].emit('open');
  assert.match(new TextDecoder().decode((await reader.read()).value), /"type":"connected"/);
  sockets[0].emit('message', Buffer.from('{"type":"progress","step":4}'));
  assert.match(new TextDecoder().decode((await reader.read()).value), /"step":4/);
  await reader.cancel();
  assert.equal(sockets[0].closed, true);
});

test('training create/edit errors render FastAPI validation arrays as text without raw input', () => {
  const { trainingRequestError } = load('components/training/trainingRequestError.ts');
  const error = { response: { data: { detail: [
    { loc: ['body'], msg: 'MOSS initializer requires a MOSS-Image base artifact', input: { private: 'raw-prompt' } },
    { loc: ['body', 'dataset_configs', 0, 'weight'], msg: 'Input should be positive', ctx: { private: 'raw-context' } },
    { loc: ['body'], msg: 'MOSS initializer requires a MOSS-Image base artifact' },
  ] } } };
  const message = trainingRequestError(error, 'Failed to create training run');
  assert.equal(message, 'MOSS initializer requires a MOSS-Image base artifact; dataset_configs.0.weight: Input should be positive');
  const React = require('react');
  const { renderToStaticMarkup } = require('react-dom/server');
  const html = renderToStaticMarkup(React.createElement('p', null, message));
  assert(html.includes('requires a MOSS-Image base artifact'));
  assert(!html.includes('raw-prompt') && !html.includes('raw-context'));
});

test('training errors preserve string details and fall back through malformed validation payloads', () => {
  const { trainingRequestError: message } = load('components/training/trainingRequestError.ts');
  assert.equal(message({ response: { data: { detail: '  worker busy  ' } } }, 'fallback'), 'worker busy');
  assert.equal(message({ response: { data: { detail: [{ input: 'private' }], message: 'server failed' } } }, 'fallback'), 'server failed');
  assert.equal(message(new Error('network failed'), 'fallback'), 'network failed');
  for (const error of [null, undefined, {}, { response: { data: { detail: [null, {}, false] } } }]) {
    assert.equal(message(error, 'fallback'), 'fallback');
  }
});

test('training create/edit catch uses the validation error formatter', () => {
  const source = fs.readFileSync(path.join(sourceRoot, 'components/training/TrainingConfig.tsx'), 'utf8');
  assert(source.includes('setError(trainingRequestError(err, editRunId ? "Failed to update training run" : "Failed to create training run"))'));
});

test('effective Color Flatten status reads structured and flat PNG receipts without changing requests', () => {
  const { colorFlattenWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { postprocessing: { color_flatten: { strength: 65, applied } } };
    for (const receipt of [actual, JSON.stringify(actual)]) {
      const parameters = { color_flatten_strength: 65, moss_image_actual: receipt };
      const before = JSON.stringify(parameters);
      assert.equal(colorFlattenWasApplied(parameters), applied);
      assert.equal(JSON.stringify(parameters), before);
    }
  }
});

test('unknown or malformed postprocessing metadata stays unknown instead of inventing application', () => {
  const { colorFlattenWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const parameters of [null, {}, { moss_image_actual: '{broken' }, { moss_image_actual: 'null' },
    { moss_image_actual: [] }, { moss_image_actual: { postprocessing: { color_flatten: { applied: 'false' } } } }]) {
    assert.equal(colorFlattenWasApplied(parameters), undefined);
  }
});

test('gallery identifies requested but unapplied Color Flatten', () => {
  const source = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(source.includes('colorFlattenWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
});

test('all edit transports preserve explicit boolean options and defer omitted defaults to the server', async () => {
  const sent = [];
  const client = {
    get: imageModelGet(),
    interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push({ url, form }); return { data: { success: true } }; },
  };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } },
    './websocket': { wsClient: { isConnected: () => false } },
    './attentionSettings': {
      resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit',
      resolveGlobalAttentionMethod: value => value ?? 'normal',
    },
    './trainingCapabilities': {},
  });
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const key of ['img2img_fix_steps', 'vae_drift_correction']) for (const value of [true, false, undefined, null]) {
    const params = { prompt: 'a cat', [key]: value };
    for (const [name, url, args] of [
      ['generateImg2Img', '/generate/img2img', [params, image]],
      ['generateInpaint', '/generate/inpaint', [params, image, image]],
      ['generateOutpaint', '/generate/outpaint', [params, image]],
    ]) {
      await api[name](...args);
      const actual = sent.at(-1);
      assert.equal(actual.url, url);
      assert.equal(actual.form.get(key), value == null ? null : String(value));
      assert.equal(params[key], value);
    }
  }
});

test('effective drift status reads structured and flat PNG receipts without changing requested flags', () => {
  const { vaeDriftCorrectionWasApplied, colorFlattenWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { postprocessing: { vae_drift_correction: { enabled: true, applied }, color_flatten: { applied: !applied } } };
    for (const value of [actual, JSON.stringify(actual)]) {
      const parameters = { vae_drift_correction: true, moss_image_actual: value };
      const before = JSON.stringify(parameters);
      assert.equal(vaeDriftCorrectionWasApplied(parameters), applied);
      assert.equal(colorFlattenWasApplied(parameters), !applied);
      assert.equal(JSON.stringify(parameters), before);
    }
  }
});

test('malformed or missing drift receipts stay unknown and do not borrow another effect status', () => {
  const { vaeDriftCorrectionWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const parameters of [null, {}, { moss_image_actual: '{broken' }, { moss_image_actual: 'null' },
    { moss_image_actual: [] }, { moss_image_actual: { postprocessing: { color_flatten: { applied: true } } } },
    { moss_image_actual: { postprocessing: { vae_drift_correction: { applied: 'false' } } } }]) {
    assert.equal(vaeDriftCorrectionWasApplied(parameters), undefined);
  }
});

test('gallery identifies requested drift correction that was not applied', () => {
  const source = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(source.includes('vaeDriftCorrectionWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
});

test('masked fill preserves zero numeric values and lets omitted fields use server defaults', async () => {
  const sent = [];
  const client = { get: imageModelGet(), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push({ url, form }); return { data: { success: true } }; } };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } }, './websocket': { wsClient: { isConnected: () => false } },
    './attentionSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' },
    './trainingCapabilities': {},
  });
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const supplied of [true, false]) {
    const params = supplied ? { prompt: 'a cat', inpaint_fill_mode: 'noise', inpaint_fill_strength: 0, inpaint_blur_strength: 0 } : { prompt: 'a cat' };
    for (const [name, args] of [['generateInpaint', [params, image, image]], ['generateOutpaint', [params, image]]]) {
      await api[name](...args);
      assert.equal(sent.at(-1).form.get('inpaint_fill_mode'), supplied ? 'noise' : null);
      assert.equal(sent.at(-1).form.get('inpaint_fill_strength'), supplied ? '0' : null);
      assert.equal(sent.at(-1).form.get('inpaint_blur_strength'), supplied ? '0' : null);
    }
  }
});

test('fill application reads its own root receipt without borrowing decode statuses', () => {
  const { inpaintFillWasApplied, vaeDriftCorrectionWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { inpaint_fill: { mode: 'noise', applied }, postprocessing: { vae_drift_correction: { applied: !applied } } };
    for (const value of [actual, JSON.stringify(actual)]) {
      const parameters = { inpaint_fill_mode: 'noise', moss_image_actual: value }; const before = JSON.stringify(parameters);
      assert.equal(inpaintFillWasApplied(parameters), applied);
      assert.equal(vaeDriftCorrectionWasApplied(parameters), !applied);
      assert.equal(JSON.stringify(parameters), before);
    }
  }
  for (const parameters of [null, {}, { moss_image_actual: '{broken' },
    { moss_image_actual: { postprocessing: { inpaint_fill: { applied: true } } } },
    { moss_image_actual: { inpaint_fill: { applied: 'false' } } }]) assert.equal(inpaintFillWasApplied(parameters), undefined);
});

test('fill controls preserve zero on render and gallery marks an unapplied request', () => {
  const panel = fs.readFileSync(path.join(sourceRoot, 'components/generation/InpaintPanel.tsx'), 'utf8');
  assert(panel.includes('value={params.inpaint_fill_strength ?? DEFAULT_PARAMS.inpaint_fill_strength}'));
  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(viewer.includes('inpaintFillWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
});

test('generation compile transport preserves false and omission across all four operations', async () => {
  const sent = [];
  const client = { get: imageModelGet('sdxl'), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return { data: { success: true } }; } };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' },
    './trainingCapabilities': {},
  });
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const value of [true, false, undefined]) {
    const params = { prompt: 'a cat', use_torch_compile: value };
    for (const [name, args] of [['generateTxt2Img', [params]], ['generateImg2Img', [params, image]],
      ['generateInpaint', [params, image, image]], ['generateOutpaint', [params, image]]]) {
      await api[name](...args);
      assert.equal(sent.at(-1).get('use_torch_compile'), value === undefined ? null : String(value));
    }
  }
});

test('generation compile status reads effective execution without changing requests', () => {
  const { generationCompileWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { torch_compile: { enabled: true, applied, restored: true } };
    for (const value of [actual, JSON.stringify(actual)]) {
      const parameters = { use_torch_compile: true, moss_image_actual: value }; const before = JSON.stringify(parameters);
      assert.equal(generationCompileWasApplied(parameters), applied);
      assert.equal(JSON.stringify(parameters), before);
    }
  }
  for (const parameters of [null, {}, { moss_image_actual: '{broken' },
    { moss_image_actual: { torch_compile: { applied: 'false' } } },
    { moss_image_actual: { postprocessing: { torch_compile: { applied: true } } } }]) {
    assert.equal(generationCompileWasApplied(parameters), undefined);
  }
  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(viewer.includes('generationCompileWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
});

test('in-loop flatten transport omits unspecified options and preserves explicit settings', async () => {
  const sent = [];
  const client = { get: imageModelGet(), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return { data: { success: true } }; } };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' },
    './trainingCapabilities': {},
  });
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const enabled of [true, false, undefined]) {
    const params = enabled === undefined ? { prompt: 'a cat' } :
      { prompt: 'a cat', flatten_in_loop: enabled, flatten_in_loop_last_steps: 1, flatten_in_loop_min_region: .005 };
    for (const [name, args] of [['generateTxt2Img', [params]], ['generateImg2Img', [params, image]],
      ['generateInpaint', [params, image, image]], ['generateOutpaint', [params, image]]]) {
      await api[name](...args);
      assert.equal(sent.at(-1).get('flatten_in_loop'), enabled === undefined ? null : String(enabled));
      assert.equal(sent.at(-1).get('flatten_in_loop_last_steps'), enabled === undefined ? null : '1');
      assert.equal(sent.at(-1).get('flatten_in_loop_min_region'), enabled === undefined ? null : '0.005');
    }
  }
});

test('in-loop flatten reads image-specific actual status and retains unknown historical receipts', () => {
  const { inLoopFlattenWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { postprocessing: { flatten_in_loop: { applied, batch_applied: true } } };
    for (const value of [actual, JSON.stringify(actual)]) {
      const parameters = { flatten_in_loop: true, moss_image_actual: value }; const before = JSON.stringify(parameters);
      assert.equal(inLoopFlattenWasApplied(parameters), applied);
      assert.equal(JSON.stringify(parameters), before);
    }
  }
  for (const parameters of [null, {}, { moss_image_actual: '{bad' },
    { moss_image_actual: { postprocessing: { color_flatten: { applied: true } } } },
    { moss_image_actual: { postprocessing: { flatten_in_loop: { applied: 'false' } } } }]) {
    assert.equal(inLoopFlattenWasApplied(parameters), undefined);
  }
  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(viewer.includes('inLoopFlattenWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
});

test('all four panels describe MOSS flatten support and render schema-derived settings', () => {
  for (const name of ['Txt2ImgPanel', 'Img2ImgPanel', 'InpaintPanel', 'OutpaintPanel']) {
    const source = fs.readFileSync(path.join(sourceRoot, `components/generation/${name}.tsx`), 'utf8');
    assert(source.includes('Supported by SD/SDXL and MOSS.'));
    assert(source.includes('params.flatten_in_loop_last_steps ?? DEFAULT_PARAMS.flatten_in_loop_last_steps'));
    assert(source.includes('params.flatten_in_loop_min_region ?? DEFAULT_PARAMS.flatten_in_loop_min_region'));
  }
});

test('regional prompt transports preserve empty text and zero strength and omit unspecified defaults', async () => {
  const sent = [];
  const client = { get: imageModelGet(), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return { data: { success: true } }; } };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' },
    './trainingCapabilities': {},
  });
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const supplied of [true, false]) {
    const params = supplied ? { prompt: 'a cat', region_prompt: '', region_negative_prompt: 'bad',
      region_prompt_strength: 0, region_prompt_method: 'attention', region_mask_feather: 0 } : { prompt: 'a cat' };
    for (const [name, args] of [['generateInpaint', [params, image, image]], ['generateOutpaint', [params, image]]]) {
      await api[name](...args);
      const expected = supplied ? ['', 'bad', '0', 'attention', '0'] : [null, null, null, null, null];
      assert.deepEqual(['region_prompt', 'region_negative_prompt', 'region_prompt_strength', 'region_prompt_method', 'region_mask_feather'].map(key => sent.at(-1).get(key)), expected);
    }
  }
});

test('regional requested versus effective method remains visible without mutating saved parameters', () => {
  const { regionalPromptWasApplied, regionalEffectiveMethod } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { regional_prompt: { applied, requested_method: 'attention', effective_method: 'cfg' } };
    for (const value of [actual, JSON.stringify(actual)]) {
      const parameters = { region_prompt_method: 'attention', moss_image_actual: value }; const before = JSON.stringify(parameters);
      assert.equal(regionalPromptWasApplied(parameters), applied);assert.equal(regionalEffectiveMethod(parameters), 'cfg');
      assert.equal(JSON.stringify(parameters), before);
    }
  }
  for (const parameters of [null, {}, { moss_image_actual: '{broken' }, { moss_image_actual: { regional_prompt: { applied: 'false', effective_method: 'invalid' } } }]) {
    assert.equal(regionalPromptWasApplied(parameters), undefined);assert.equal(regionalEffectiveMethod(parameters), undefined);
  }
});

test('regional controls explain MOSS methods and render schema-owned numeric defaults', () => {
  for (const name of ['InpaintPanel', 'OutpaintPanel']) {
    const source = fs.readFileSync(path.join(sourceRoot, `components/generation/${name}.tsx`), 'utf8');
    assert(source.includes('Attention appends read-only caption K/V with a spatial log-bias and no extra DiT forward.'));
    assert(!source.includes('Attention (uses Spatial CFG)'));
    assert(source.includes('params.region_prompt_strength ?? DEFAULT_PARAMS.region_prompt_strength'));
    assert(source.includes('params.region_mask_feather ?? DEFAULT_PARAMS.region_mask_feather'));
  }
  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(viewer.includes('regionalPromptWasApplied(selectedImage.parameters) === false ? " (not applied)" : ""'));
  assert(viewer.includes('regionalEffectiveMethod(selectedImage.parameters)'));
});

test('seam controls omit unspecified transport values and preserve explicit zeros', async () => {
  const sent = [];
  const client = { get: imageModelGet(), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return { data: { success: true } }; } };
  const api = load('utils/api.ts', {
    axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' },
    './trainingCapabilities': {},
  });
  const keys = ['strength', 'depth', 'end', 'saliency', 'max_area'].map(key => `seam_structure_${key}`);
  const image = new Blob(['fixture'], { type: 'image/png' });
  for (const supplied of [true, false]) {
    const params = supplied ? Object.fromEntries(keys.map(key => [key, 0])) : {};
    for (const [name, args] of [['generateInpaint', [params, image, image]], ['generateOutpaint', [params, image]]]) {
      await api[name](...args);
      assert.deepEqual(keys.map(key => sent.at(-1).get(key)), keys.map(() => supplied ? '0' : null));
    }
  }
});

test('MOSS seam metadata reports actual per-image application and controls use loaded defaults', () => {
  const { seamStructureWasApplied } = load('utils/postprocessingMetadata.ts');
  for (const applied of [true, false]) {
    const actual = { seam_structure: { applied } };
    for (const value of [actual, JSON.stringify(actual)]) assert.equal(seamStructureWasApplied({ moss_image_actual: value }), applied);
  }
  for (const value of [null, {}, { moss_image_actual: '{broken' }, { moss_image_actual: { seam_structure: { applied: 'false' } } }]) {
    assert.equal(seamStructureWasApplied(value), undefined);
  }
  for (const panel of ['InpaintPanel', 'OutpaintPanel']) {
    const source = fs.readFileSync(path.join(sourceRoot, `components/generation/${panel}.tsx`), 'utf8');
    for (const key of ['strength', 'depth', 'end', 'saliency', 'max_area']) {
      assert(source.includes(`params.seam_structure_${key} ?? DEFAULT_PARAMS.seam_structure_${key}`));
    }
    assert(source.includes('MOSS depth counts packed latent cells'));
  }
});

test('depth preview forwards phase selections and uses schema-owned settings', async () => {
  const sent = [];
  const client = { interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, body) { sent.push({ url, body }); return { data: { architecture: 'moss_image' } }; } };
  const api = load('utils/api.ts', { axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': {}, './trainingCapabilities': {} });
  const options = { model_path: 'source', remove: [], insert: [], phase_regions: ['middle'] };
  await api.previewDepthConversion(options);
  assert.deepEqual(sent[0], { url: '/models/depth/preview', body: options });
  const source = fs.readFileSync(path.join(sourceRoot, 'components/training/DepthConversionPanel.tsx'), 'utf8');
  assert(source.includes('phase_regions:options.phase_regions'));
  assert(source.includes('setSettings(JSON.stringify(value.defaults,null,2))'));
  assert(source.includes('hidden/FFNはfine gridのコスト'));
});

test('phase activation graph names retained FP32 details and distinguishes size equivalents', () => {
  const graph = load('components/common/DiTRewiringGraph.tsx', {}, 'ActivationSummary');
  const layout = { entries: ['phase_initial_detail', 'phase_live_detail'].map(kind => ({
    id: 'middle', kind, stream: 'main', elements: 48, capture_phase: 'before', capture_block: 1, release_before_block: 3,
  })), streams: [{ stream: 'main', peak_elements: 96, peak_phase: 'before', peak_block: 1 }] };
  const rendered = JSON.stringify(graph.helpers.ActivationSummary({ layout, stream: 'main' }));
  assert(rendered.includes('Initial phase detail (FP32)'));
  assert(rendered.includes('Live phase detail (FP32)'));
  assert(rendered.includes('BF16 equivalent MiB'));
});
test('operator conversion forwards declarations and explicit disabled ridge', async () => {
  const sent = [];
  const client = { interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, body) { sent.push({url, body}); return { data: {} }; } };
  const api = load('utils/api.ts', { axios: { default: { create: () => client } }, './websocket': {}, './globalGenerationSettings': {}, './trainingCapabilities': {} });
  const preview = {model_path: 'source', remove: [], insert: [], replace: [{block: 1, kind: 'phase_cnn_attention', factor: 3, rank: 7}]};
  await api.previewDepthConversion(preview);
  const conversion = {...preview, output_name: 'converted', operator_linear: false};
  await api.startDepthConversion(conversion);
  assert.deepEqual(sent.map(item => item.body), [preview, conversion]);
  const source = fs.readFileSync(path.join(sourceRoot, 'components/training/DepthConversionPanel.tsx'), 'utf8');
  assert(source.includes('replace:options.replace'));
  assert(source.includes('target_operators'));
});
test('BDR transport preserves zeros and omits absent expert values', async () => {
  const sent = [];
  const client = { get: imageModelGet(), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return {data: {success: true}}; } };
  const api = load('utils/api.ts', { axios: {default: {create: () => client}}, './websocket': {},
    './globalGenerationSettings': {resolveGlobalAttentionType: value => value ?? 'normal', resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit',resolveGlobalAttentionMethod: value => value ?? 'normal'}, './trainingCapabilities': {} });
  const image = new Blob(['fixture'], {type:'image/png'});
  const keys = ['strength','width','noise','full_until','end','paste'].map(key => `boundary_relax_${key}`);
  for (const supplied of [true,false]) {
    const params = supplied ? Object.fromEntries(keys.map(key => [key,key.endsWith('paste') ? 'exact' : 0])) : {};
    for (const [name,args] of [['generateInpaint',[params,image,image]],['generateOutpaint',[params,image]]]) {
      await api[name](...args);
      assert.deepEqual(keys.map(key => sent.at(-1).get(key)),keys.map(key => supplied ? key.endsWith('paste') ? 'exact' : '0' : null));
    }
  }
  const {boundaryRelaxationWasApplied} = load('utils/postprocessingMetadata.ts');
  for (const applied of [true,false]) for (const actual of [{boundary_relaxation:{applied}},JSON.stringify({boundary_relaxation:{applied}})])
    assert.equal(boundaryRelaxationWasApplied({moss_image_actual:actual}),applied);
  assert.equal(boundaryRelaxationWasApplied({}),undefined);
});
test('outpaint reconciliation transport honors server defaults and explicit false/zero', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push(form);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  const options={outpaint_seam_fix:false,outpaint_seam_membrane:false,outpaint_seam_membrane_band:0,outpaint_seam_tone_strength:0,
    outpaint_seam_tone_band:0,outpaint_seam_offset_prop:0,outpaint_paste_feather_px:0,outpaint_preserve_mode:'exact'};
  await api.generateOutpaint({},image);await api.generateOutpaint(options,image);
  for (const [key,value] of Object.entries(options)){assert.equal(sent[0].get(key),null);assert.equal(sent[1].get(key),String(value));}
  const {outpaintReconciliationWasApplied,outpaintEffectivePreserveMode}=load('utils/postprocessingMetadata.ts');
  for(const applied of [true,false]){
    const actual={outpaint_reconciliation:{applied,effective_preserve_mode:'vae_reconstruct'}};
    for(const data of [actual,JSON.stringify(actual)]){
      assert.equal(outpaintReconciliationWasApplied({moss_image_actual:data}),applied);
      assert.equal(outpaintEffectivePreserveMode({moss_image_actual:data}),'vae_reconstruct');
    }
  }
  assert.equal(outpaintEffectivePreserveMode({moss_image_actual:{outpaint_reconciliation:{effective_preserve_mode:'invalid'}}}),undefined);
});

test('outpaint B1 and unpinned preview preserve server defaults and effective receipts', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push(form);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  await api.generateOutpaint({},image);await api.generateOutpaint({outpaint_boundary_color_strength:0,outpaint_preview_unpinned_x0:false},image);
  assert.equal(sent[0].get('outpaint_boundary_color_strength'),null);assert.equal(sent[0].get('outpaint_preview_unpinned_x0'),null);
  assert.equal(sent[1].get('outpaint_boundary_color_strength'),'0');assert.equal(sent[1].get('outpaint_preview_unpinned_x0'),'false');
  const {outpaintContinuityWasApplied,outpaintUnpinnedPreviewWasApplied}=load('utils/postprocessingMetadata.ts');
  for(const applied of [true,false]) for(const value of [{outpaint_continuity:{applied,preview:{applied}}},JSON.stringify({outpaint_continuity:{applied,preview:{applied}}})]){
    assert.equal(outpaintContinuityWasApplied({moss_image_actual:value}),applied);
    assert.equal(outpaintUnpinnedPreviewWasApplied({moss_image_actual:value}),applied);
  }
  assert.equal(outpaintContinuityWasApplied({}),undefined);
});

test('outpaint B2 uses server defaults, explicit counts and persisted visit receipts', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push(form);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  await api.generateOutpaint({},image);await api.generateOutpaint({outpaint_resample_count:3,outpaint_jump_length:2},image);
  assert.equal(sent[0].get('outpaint_resample_count'),null);assert.equal(sent[0].get('outpaint_jump_length'),null);
  assert.equal(sent[1].get('outpaint_resample_count'),'3');assert.equal(sent[1].get('outpaint_jump_length'),'2');
  const {outpaintResamplingWasApplied,outpaintResamplingVisits}=load('utils/postprocessingMetadata.ts');
  for(const applied of [true,false]) for(const actual of [{outpaint_resampling:{applied,completed_visits:14,planned_visits:14}},JSON.stringify({outpaint_resampling:{applied,completed_visits:14,planned_visits:14}})]){
    assert.equal(outpaintResamplingWasApplied({moss_image_actual:actual}),applied);assert.equal(outpaintResamplingVisits({moss_image_actual:actual}),'14/14');
  }
  assert.equal(outpaintResamplingVisits({moss_image_actual:{outpaint_resampling:{completed_visits:2,planned_visits:1}}}),undefined);
  assert.equal(outpaintResamplingVisits({}),undefined);
});

test('outpaint commitment controls preserve schema defaults and explicit zero', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push(form);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  const options={outpaint_commit_strength:0,outpaint_commit_near:0,outpaint_commit_far:1,outpaint_commit_distance:16};
  await api.generateOutpaint({},image);await api.generateOutpaint(options,image);
  for(const [key,value] of Object.entries(options)){assert.equal(sent[0].get(key),null);assert.equal(sent[1].get(key),String(value));}
  const {outpaintCommitFrontWasApplied}=load('utils/postprocessingMetadata.ts');
  for(const applied of [true,false]) for(const actual of [{commit_front:{applied}},JSON.stringify({commit_front:{applied}})])
    assert.equal(outpaintCommitFrontWasApplied({moss_image_actual:actual}),applied);
  assert.equal(outpaintCommitFrontWasApplied({}),undefined);
});

test('outpaint B3 honors schema defaults, explicit zero and actual capture receipts', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,form){sent.push(form);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  await api.generateOutpaint({},image);await api.generateOutpaint({outpaint_reference_strength:0},image);await api.generateOutpaint({outpaint_reference_strength:.6},image);
  assert.equal(sent[0].get('outpaint_reference_strength'),null);assert.equal(sent[1].get('outpaint_reference_strength'),'0');assert.equal(sent[2].get('outpaint_reference_strength'),'0.6');
  const {outpaintReferenceWasApplied,outpaintReferenceCaptureCount}=load('utils/postprocessingMetadata.ts');
  for(const applied of [true,false]) for(const actual of [{outpaint_reference:{applied,capture_evaluations:4}},JSON.stringify({outpaint_reference:{applied,capture_evaluations:4}})]){
    assert.equal(outpaintReferenceWasApplied({moss_image_actual:actual}),applied);assert.equal(outpaintReferenceCaptureCount({moss_image_actual:actual}),4);
  }
  assert.equal(outpaintReferenceCaptureCount({moss_image_actual:{outpaint_reference:{capture_evaluations:-1}}}),undefined);
  assert.equal(outpaintReferenceWasApplied({}),undefined);
});


function mossControls(value, mode = 'txt2img', depth = 8) {
  const defaults = { max_sequence_length: 4096, shift: 5, uncond_skip_layers: [22],
    slg_layers: [], slg_scale: 0, slg_start: 0, slg_stop: 1 };
  const changes = [];
  const component = load('components/common/MossImageControls.tsx', {
    '@/utils/mossImageOptions': load('utils/mossImageOptions.ts'),
    react: { useState: () => ['', () => {}], useEffect() {} },
    '@/contexts/StartupContext': { useStartup: () => ({ modelInfo: { type: 'moss_image', main_blocks: depth },
      generationDefaults: { txt2img: { moss_image_options: defaults }, img2img: { moss_image_options: { ...defaults, shift: 7 } } } }) },
  }).default;
  return { tree: component({ value, mode, onChange: value => changes.push(value) }), changes };
}

function descendants(element) {
  if (!element || typeof element !== 'object') return [];
  return [element, ...[element.props?.children].flat(Infinity).flatMap(descendants)];
}

test('MOSS sampling tolerates malformed restored layer arrays without crashing', () => {
  assert.doesNotThrow(() => mossControls({ slg_layers: null }));
});

test('MOSS sampling uses model depth and per-operation schema defaults', () => {
  const { tree, changes } = mossControls(undefined, 'img2img');
  const inputs = descendants(tree).filter(item => item.type === 'input');
  assert.equal(inputs.find(item => item.key?.startsWith('uncond_skip_layers:')).props.defaultValue, '');
  assert.equal(inputs.find(item => item.key?.startsWith('shift:')).props.defaultValue, 7);
  inputs.find(item => item.key?.startsWith('shift:')).props.onBlur({ target: { value: '8' } });
  assert.deepEqual(changes.at(-1).uncond_skip_layers, []);
});


test('MOSS restored options validate types, bounds and independent copied layer lists', () => {
  const { readMossImageOptions } = load('utils/mossImageOptions.ts');
  for (const value of [null, true, [], 3, '{broken', { extra: 1 }, { shift: 0 }, { shift: NaN },
    { shift: '5' }, { max_sequence_length: 1.5 }, { max_sequence_length: 4097 },
    { slg_scale: -1 }, { slg_start: .8, slg_stop: .2 }, { slg_layers: [true] },
    { slg_layers: [0, 0] }, { slg_layers: [Infinity] }, { slg_layers: Array(1) }, { slg_layers: [Number.MAX_SAFE_INTEGER + 1] }]) {
    assert.equal(readMossImageOptions(value), undefined);
  }
  const input = { shift: 7, slg_layers: [0, 1], slg_scale: 0 };
  const parsed = readMossImageOptions(input); parsed.slg_layers.push(2);
  assert.deepEqual(input.slg_layers, [0, 1]);
  assert.deepEqual(readMossImageOptions(JSON.stringify(input)), input);
  assert.deepEqual(readMossImageOptions({}), {});
});

test('MOSS metadata restore prefers applied options and safely falls back to historical requests', () => {
  const { mossImageOptionsFromMetadata } = load('utils/mossImageOptions.ts');
  const requested = { uncond_skip_layers: [22], shift: 5 };
  const actual = { options: { uncond_skip_layers: [], shift: 7 } };
  for (const value of [actual, JSON.stringify(actual)]) {
    assert.deepEqual(mossImageOptionsFromMetadata({ moss_image_options: requested, moss_image_actual: value }), actual.options);
  }
  assert.deepEqual(mossImageOptionsFromMetadata({ moss_image_options: JSON.stringify(requested), moss_image_actual: '{bad' }), requested);
  assert.equal(mossImageOptionsFromMetadata({ moss_image_options: { slg_layers: null } }), undefined);
  assert.deepEqual(requested.uncond_skip_layers, [22]);
  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(viewer.includes('target.moss_image_options = mossImageOptionsFromMetadata(p)'));
});

test('all four MOSS generation transports preserve partial/zero values and reject malformed stored input before posting', async () => {
  const sent = [];
  const client = { get: imageModelGet('moss_image'), interceptors: { request: { use() {} }, response: { use() {} } },
    async post(url, form) { sent.push(form); return { data: { success: true } }; } };
  const api = load('utils/api.ts', { axios: { default: { create: () => client } }, './websocket': {},
    './globalGenerationSettings': { resolveGlobalAttentionType: value => value ?? 'normal',
      resolveSparseAttention: value => value ?? "", resolveGlobalAttentionImpl: value => value ?? 'conduit', resolveGlobalAttentionMethod: value => value ?? 'normal' }, './trainingCapabilities': {} });
  const image = new Blob(['fixture'], { type: 'image/png' });
  const call = (name, params) => api[name](params, image, image);
  for (const name of ['generateTxt2Img', 'generateImg2Img', 'generateInpaint', 'generateOutpaint']) {
    for (const value of [undefined, {}, { slg_scale: 0, slg_start: 0, uncond_skip_layers: [] }]) {
      await call(name, { prompt: 'fixture', moss_image_options: value });
      assert.equal(sent.at(-1).get('moss_image_options'), value === undefined ? null : JSON.stringify(value));
    }
    const before = sent.length;
    await assert.rejects(() => call(name, { moss_image_options: { slg_layers: null } }), /Invalid MOSS sampling options/);
    assert.equal(sent.length, before);
  }
});


function textOverrideSelector(props, fetchResult) {
  const slots = []; let cursor = 0; let mounted = false; let pending;
  const commits = [];
  const hooks = {
    useState(initial) {
      const index = cursor++;
      if (!Object.hasOwn(slots, index)) slots[index] = initial;
      return [slots[index], value => { slots[index] = value; }];
    },
    useEffect(fn) { if (!mounted) pending = fn; },
  };
  const module = load('components/common/TextEncoderOverrideSelector.tsx', {
    react: hooks, './Select': { __esModule: true, default: 'select-probe' },
    '@/utils/api': { fetchTextEncoders: fetchResult },
  });
  function render(extra = {}) {
    cursor = 0;
    const tree = module.default({ value: null, onChange: value => commits.push(value), ...props, ...extra });
    if (!mounted) { mounted = true; pending?.(); }
    return tree;
  }
  return { render, commits, compatible: module.isTeCompatible };
}

test('MOSS text override filters by Qwen family without hiding shared matching encoders', () => {
  const probe = textOverrideSelector({}, async () => ({ text_encoders: [] }));
  assert.equal(probe.compatible({arch: 'another', te_type: 'qwen3_5'}, 'moss_image'), true);
  assert.equal(probe.compatible({arch: 'moss_image', te_type: 'clip'}, 'moss_image'), false);
  assert.equal(probe.compatible({}, 'moss_image'), true);
  assert.equal(probe.compatible({arch: 'sdxl'}, 'sd15'), false);
});

test('text override retains missing and filtered selections and submits explicit clearing', async () => {
  const probe = textOverrideSelector({value: 'C:/private/missing.safetensors', compatibleOnly: true, loadedArch: 'moss_image'},
    async () => ({text_encoders: [{path: 'clip', name: 'CLIP', arch: 'sdxl', te_type: 'clip'}]}));
  assert.equal(probe.render().props.children[0].props.disabled, true);
  await new Promise(setImmediate);
  let tree = probe.render(); let select = tree.props.children[0].props;
  assert.equal(select.value, 'C:/private/missing.safetensors');
  assert.equal(select.options.at(-1).label, 'Recorded text encoder not found — missing.safetensors');
  assert.ok(!select.options.at(-1).label.includes('private'));
  tree = probe.render({value: 'clip'}); select = tree.props.children[0].props;
  assert.equal(select.value, 'clip'); assert.match(select.options.at(-1).label, /hidden by compatibility/);
  select.onChange({target: {value: ''}}); assert.deepEqual(probe.commits, [null]);
});

test('text override distinguishes a failed scan from a missing artifact', async () => {
  const probe = textOverrideSelector({value: 'chosen', loadedArch: 'moss_image'}, async () => {throw Error('offline');});
  probe.render(); await new Promise(setImmediate);
  const select = probe.render().props.children[0].props;
  assert.equal(select.value, 'chosen'); assert.match(select.options.at(-1).label, /candidate list unavailable/);
  assert.equal(select.disabled, false); assert.deepEqual(probe.commits, []);
});

test('text override keeps known Qwen selection and parent disabled state', async () => {
  const probe = textOverrideSelector({value: 'qwen', disabled: true, loadedArch: 'moss_image', compatibleOnly: true},
    async () => ({text_encoders: [{path: 'qwen', name: 'Qwen', te_type: 'qwen3_5'}]}));
  probe.render(); await new Promise(setImmediate);
  const select = probe.render().props.children[0].props;
  assert.equal(select.value, 'qwen'); assert.equal(select.disabled, true);
  assert.equal(select.options.length, 2); assert.match(select.options[1].label, /Qwen/);
});


test('text override reports failed scanning even with no recorded selection', async () => {
  const probe = textOverrideSelector({}, async () => {throw Error('offline');});
  probe.render(); await new Promise(setImmediate);
  const tree = probe.render();
  assert.equal(tree.props.children[0].props.value, '');
  assert.equal(tree.props.children[0].props.options.length, 1);
  const notices = tree.props.children.filter(value => value && value.type === 'p');
  assert.ok(notices.some(value => String(value.props.children).includes('could not be loaded')));
  assert.deepEqual(probe.commits, []);
});


test('MOSS outpaint dispatch keeps weights only until its last queued item', () => {
  const { outpaintQueueParams } = load('utils/outpaintQueueParams.ts');
  const original = {prompt: 'a cat', keep_models_hot: false};
  assert.equal(outpaintQueueParams(original, true, 'moss_image').keep_models_hot, true);
  assert.equal(outpaintQueueParams({...original, keep_models_hot: true}, false, 'moss_image').keep_models_hot, false);
  assert.equal(original.keep_models_hot, false);
  assert.equal(outpaintQueueParams(original, undefined, 'moss_image'), original);
});

test('outpaint dispatch preserves other architectures and unresolved model state', () => {
  const { outpaintQueueParams } = load('utils/outpaintQueueParams.ts');
  for (const arch of ['ming_image_01', 'sdxl', undefined]) {
    const original = {prompt: 'a cat', keep_models_hot: true};
    assert.equal(outpaintQueueParams(original, false, arch), original);
    assert.equal(outpaintQueueParams(original, true, arch), original);
  }
});

test('native runtime INT8 selectors follow served component values and preserve stale selections', () => {
  const helpers = load('utils/archConstraints.ts');
  const caps = {
    unsupported: { moss_image: { unet_quantization: 'native INT8 only', text_encoder_quantization: 'native INT8 only' } },
    supported_values: { moss_image: { unet_quantization: ['int8'], text_encoder_quantization: ['int8'] } },
    runtime_int8_archs: ['anima', 'moss_image'],
  };
  assert.deepEqual(helpers.unetQuantizationOptions(caps, 'moss_image').map(option => option.value), ['none', 'int8']);
  assert.deepEqual(helpers.runtimeTextQuantizationOptions(caps, 'moss_image').map(option => option.value), ['none', 'int8']);
  const stale = helpers.runtimeTextQuantizationOptions(caps, 'moss_image', 'fp8_e5m2');
  assert.equal(stale[2].value, 'fp8_e5m2');
  assert.equal(stale[2].disabled, true);
  assert.deepEqual(helpers.runtimeTextQuantizationOptions(null, 'moss_image', 'int8'), []);
  assert.deepEqual(helpers.runtimeTextQuantizationOptions(caps, 'anima'), []);
  assert.match(helpers.runtimeInt8Description('moss_image'), /forced model reload/);
  assert.doesNotMatch(helpers.runtimeInt8Description('moss_image'), /stored as E4M3/);
  assert.match(helpers.runtimeInt8Description('anima'), /stored as E4M3/);
});

test('runtime TE control preserves loading state, sends null for None, and explains TE-only conversion', () => {
  const helpers = load('utils/archConstraints.ts');
  const jsx = (type, props) => ({ type, props });
  const component = load('components/generation/RuntimeTextQuantization.tsx', {
    'react/jsx-runtime': { jsx, jsxs: jsx },
    '@/utils/archConstraints': helpers,
    '../common/Select': { default: 'Select' },
  }).default;
  const commits = [];
  const props = { caps: null, arch: 'moss_image', value: 'int8', transformerValue: null, onChange: value => commits.push(value) };
  assert.equal(component(props), null);
  assert.deepEqual(commits, []);
  props.caps = { runtime_int8_archs: ['moss_image'], supported_values: { moss_image: { text_encoder_quantization: ['int8'] } } };
  const tree = component(props);
  const [select, help] = tree.props.children;
  select.props.onChange({ target: { value: 'none' } });
  select.props.onChange({ target: { value: 'int8' } });
  assert.deepEqual(commits, [null, 'int8']);
  assert.match(help.props.children, /None does not restore full precision/);
  assert.equal(component({ ...props, transformerValue: 'int8' }).props.children[1], false);
});

test('all image panels retain client boundaries and expose the runtime TE control', () => {
  for (const panel of ['Txt2ImgPanel', 'Img2ImgPanel', 'InpaintPanel', 'OutpaintPanel']) {
    const source = fs.readFileSync(path.join(sourceRoot, 'components/generation', `${panel}.tsx`), 'utf8');
    assert.match(source, /^"use client";/);
    assert.equal((source.match(/<RuntimeTextQuantization/g) || []).length, 1);
    assert.match(source, /runtimeInt8Description\(currentModelInfo/);
  }
});

function nativePreservationEditor(spec, mode = 'configure', state = {}) {
  let cursor = 0;
  const events = [];
  const react = {
    useState(initial) {
      const index = cursor++;
      return [index === 9 ? Boolean(state.pending) : index === 11 ? Boolean(state.hybridEditing) : initial, () => {}];
    },
    useRef: value => ({ current: value }),
    useCallback: callback => callback,
    useEffect: () => {},
  };
  const jsx = (type, props) => ({ type, props });
  const stubs = { react, 'react/jsx-runtime': { jsx, jsxs: jsx, Fragment: 'fragment' }, '@/utils/api': {} };
  for (const name of ['../common/DiTRewiringGraph', '../common/MingGlobalSummary', '../common/DiTParameterSummary',
      './HybridDiTModuleEditor', './HybridInitializationPanel', './VaeSwapTokenPolicySelector', './DepthConversionPanel']) {
    stubs[name] = { default: name };
  }
  const component = load('components/training/DiTRewiringEditor.tsx', stubs).default;
  const tree = component({ modelPath: 'native-moss', resolution: 64, mode, spec,
    onChange: (nextMode, next) => events.push(['change', nextMode, next]),
    onValidated: value => events.push(['validated', value]),
  });
  const labels = [];
  const texts = [];
  const visit = node => {
    if (Array.isArray(node)) return node.forEach(visit);
    if (typeof node === 'string') { texts.push(node); return; }
    if (!node || typeof node !== 'object') return;
    if (node.type === 'label' && (node.props.children || []).some?.(child =>
      typeof child === 'string' && child.includes('Exact native replay'))) labels.push(node);
    visit(node.props?.children);
  };
  visit(tree);
  return { control: labels[0]?.props.children.find(child => child?.type === 'input'), events, text: texts.join(' ') };
}

test('native preservation toggles immutably and invalidates the validated training plan', () => {
  const spec = Object.freeze({ schema_version: 1, architecture: 'moss_image', method: 'residual_unet_ssdit',
    streams: [{ name: 'main', block_count: 4 }], regions: [] });
  const first = nativePreservationEditor(spec);
  assert.equal(first.control.props.disabled, false);
  first.control.props.onChange({ target: { checked: true } });
  assert.deepEqual(first.events[0], ['validated', null]);
  assert.equal(first.events[1][1], 'configure');
  const next = first.events[1][2];
  assert.notEqual(next, spec);
  assert.equal(next.preserve_output, 'gated_teacher_v1');
  assert.equal(spec.preserve_output, undefined);
  const second = nativePreservationEditor(next);
  assert.equal(second.control.props.checked, true);
  second.control.props.onChange({ target: { checked: false } });
  assert.equal(second.events[1][2].preserve_output, undefined);
  assert.equal(next.preserve_output, 'gated_teacher_v1');
});

test('training topology inspection follows resume context and ignores cancelled source responses', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(),requests=[],validated=[],inspected=[];
  let selectedLatest=false;
  const jsx=(type,props)=>({type,props});
  const spec={schema_version:2,method:'hybrid_unet_ssdit',architecture:'anima',
    base_config_sha256:'base',block_layout_sha256:'blocks',streams:[{name:'main',block_count:28}],regions:[]};
  const info={architecture:'anima',base_config_sha256:'base',block_layout_sha256:'blocks',
    topology:spec,topology_sha256:'matching',pixel_alignment:16,latent_scale_factor:16,
    resolved_model_path:'output/run_step_218514.safetensors'};
  const stubs={'react/jsx-runtime':{jsx,jsxs:jsx,Fragment:'fragment'},'@/utils/api':{
    inspectDiTRewiring:(path,signal,resume)=>{const pending=deferred();requests.push({path,signal,resume,pending});return pending.promise;},
    previewDiTRewiring:async current=>({spec:current,spec_sha256:'matching',plan:{blocks:[],levels:[]}}),
  }};
  for(const name of ['../common/DiTRewiringGraph','../common/MingGlobalSummary','../common/DiTParameterSummary',
    './HybridDiTModuleEditor','./HybridInitializationPanel','./VaeSwapTokenPolicySelector','./DepthConversionPanel'])stubs[name]={default:name};
  const h=hookHarness(react=>load('components/training/DiTRewiringEditor.tsx',{...stubs,react}).default);
  const props={modelPath:'native-base',resolution:1024,mode:'inherit',spec,
    trainingResume:{run_id:185,checkpoint:'latest'},onChange:()=>assert.fail('Inspection must preserve the configured topology'),
    onValidated:value=>validated.push(value),onInspected:value=>inspected.push(value),
    onUseLatestCheckpoint:()=>{selectedLatest=true;}};
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  try {
    h.render(props);assert.deepEqual(requests[0].resume,{run_id:185,checkpoint:'latest'});
    const next={...props,trainingResume:{run_id:185,checkpoint:'run_step_218514.safetensors'}};
    h.render(next);assert.equal(requests[0].signal.aborted,true);
    requests[0].pending.resolve({...info,topology:null});requests[1].pending.resolve(info);
    for(let i=0;i<6;i++)await Promise.resolve();
    let view=h.render(next);await clock.flush();
    for(let i=0;i<6;i++)await Promise.resolve();
    assert.equal(inspected.filter(Boolean).length,1);assert.equal(inspected.at(-1),info);
    assert.equal(validated.at(-1),spec);
    view=h.render(next);
    const depth=walk(view).find(node=>node.type==='./DepthConversionPanel');
    assert.equal(depth.props.modelPath,info.resolved_model_path);
    const different={...next,trainingResume:{run_id:185,checkpoint:'other.safetensors'}};
    h.render(different);assert.equal(validated.at(-1),null);
    requests[2].pending.resolve({...info,topology_sha256:'different'});
    for(let i=0;i<6;i++)await Promise.resolve();
    h.render(different);await clock.flush();
    for(let i=0;i<6;i++)await Promise.resolve();
    view=h.render(different);assert.equal(validated.at(-1),null);
    const text=JSON.stringify(view);
    assert.match(text,/inherited topology assertion differs/);
    assert.doesNotMatch(text,/Use latest checkpoint/);
    const missing={...props,trainingResume:{run_id:185,checkpoint:'pruned.safetensors'}};
    h.render(missing);
    requests[3].pending.reject({response:{data:{detail:'Resume checkpoint does not exist: pruned.safetensors'}}});
    for(let i=0;i<6;i++)await Promise.resolve();
    view=h.render(missing);
    assert.equal(selectedLatest,false);
    const recover=walk(view).find(node=>node.type==='button' && node.props.children==='Use latest checkpoint');
    assert.equal(recover.props.type,'button');
    assert.equal(recover.props.disabled,false);
    recover.props.onClick();
    assert.equal(selectedLatest,true);
    h.render(props);
    assert.equal(requests[4].resume.checkpoint,'latest');
  } finally {h.unmount();clock.restore();}
});

test('dataset edits preserve topology validation while a resume-source edit invalidates it', () => {
  const filename=path.join(sourceRoot,'components/training/TrainingConfig.tsx');
  const source=ts.createSourceFile(filename,fs.readFileSync(filename,'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
  const expressions=new Map();
  function visit(node){if(ts.isVariableDeclaration(node)&&node.initializer)expressions.set(node.name.getText(source),node.initializer.getText(source));ts.forEachChild(node,visit);}
  visit(source);
  const vm=require('node:vm'),spec={method:'hybrid_unet_ssdit'};
  const context={editRunId:185,trainingMethod:'full_finetune',params:{resume_from_checkpoint:'latest',dit_rewiring_spec:spec},
    rewiringModelPath:'native-base',useMemo:fn=>fn(),rewiringMethodSupported:true,supportsHybridTraining:()=>true,baseModelArch:'anima'};
  const run=name=>vm.runInNewContext(expressions.get(name),context);
  context.rewiringResume=run('rewiringResume');context.rewiringSourceKey=run('rewiringSourceKey');
  context.validatedRewiring={sourceKey:context.rewiringSourceKey,method:'full_finetune',input:spec};
  context.hybridValidationNeeded=run('hybridValidationNeeded');
  for(const dataset_configs of [[{dataset_id:38}],[{dataset_id:38},{dataset_id:5001}]]) {
    context.params={...context.params,dataset_configs};context.rewiringValidationStale=run('rewiringValidationStale');
    assert.equal(run('hybridSaveBlocked'),false);
  }
  context.params={...context.params,resume_from_checkpoint:'older.safetensors'};
  context.rewiringResume=run('rewiringResume');context.rewiringSourceKey=run('rewiringSourceKey');
  context.rewiringValidationStale=run('rewiringValidationStale');assert.equal(run('hybridSaveBlocked'),true);
  context.editRunId=null;assert.equal(run('rewiringResume'),undefined);
  context.editRunId=185;context.trainingMethod='lora';assert.equal(run('rewiringResume'),undefined);
});

test('native preservation respects inheritance, pending edits and incompatible latent grids', () => {
  const spec = { schema_version: 1, architecture: 'moss_image', method: 'residual_unet_ssdit',
    streams: [{ name: 'main', block_count: 4 }], regions: [], preserve_output: 'gated_teacher_v1' };
  assert.equal(nativePreservationEditor(spec, 'inherit').control.props.disabled, true);
  assert.equal(nativePreservationEditor(spec, 'configure', { pending: true }).control.props.disabled, true);
  assert.equal(nativePreservationEditor(spec, 'configure', { hybridEditing: true }).control.props.disabled, true);
  for (const extra of [{ token_lift: 'anima_parent_2x2_v1' },
      { parent_grid: { dimensions: 2, source_stride: 16 } },
      { phase_regions: ['r0'] }, { multiscale_regions: [{ id: 'r0' }] }]) {
    assert.equal(nativePreservationEditor({ ...spec, ...extra }).control, undefined);
  }
});


test('saved preservation policy does not claim a checkpoint still runs teacher replay', () => {
  const view = nativePreservationEditor({ schema_version: 1, architecture: 'moss_image',
    method: 'residual_unet_ssdit', streams: [{ name: 'main', block_count: 4 }], regions: [],
    preserve_output: 'gated_teacher_v1' }, 'inherit');
  assert.match(view.text, /Saved checkpoints keep their gates and retirement flags/);
  assert.match(view.text, /Active replay runs both grids/);
  assert.doesNotMatch(view.text, /Native teacher retained:/);
});


test('fast native coarse selection stays optional and warns about approximate output', () => {
  const view = nativePreservationEditor({ schema_version: 1, architecture: 'moss_image',
    method: 'residual_unet_ssdit', streams: [{ name: 'main', block_count: 4 }],
    regions: [{ id: 'r0', stream: 'main', parent: null, start_block: 1, end_block: 3,
      down_factor: [2, 2], down: 'avg_pool', up: 'nearest', skip: 'add', position_policy: 'parent_average' }] });
  assert.equal(view.control.props.checked, false);
  assert.deepEqual(view.events, []);
  assert.match(view.text, /coarse path runs immediately/);
  assert.match(view.text, /output preservation is approximate/);
});


test('MOSS Control caption-only requests retain bridge scope, LR and low-rank settings', () => {
  const filename = path.join(sourceRoot, 'components/training/TrainingConfig.tsx');
  const source = ts.createSourceFile(filename, fs.readFileSync(filename, 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const variables = new Map(); const fields = new Map();
  function visit(node) {
    if (ts.isVariableDeclaration(node) && node.initializer) variables.set(node.name.getText(source), node.initializer.getText(source));
    if (ts.isPropertyAssignment(node) && ['train_adapter', 'adapter_lr'].includes(node.name.getText(source))
        && ts.isConditionalExpression(node.initializer)) fields.set(node.name.getText(source), node.initializer.getText(source));
    ts.forEachChild(node, visit);
  }
  visit(source);
  const vm = require('node:vm');
  for (const bridge of [undefined, null, false, true]) {
    const context = { trainingMethod: 'controlnet', isMossImageModel: true, trainTextEncoder: false,
      trainImageEncoder: false, params: { train_adapter: bridge, adapter_lr: 0 },
      isQwenImage21Model: false, isMingImageModel: false, baseModelPath: '', isAnimaModel: () => false };
    for (const name of ['controlTextRecipe', 'mossControlText', 'adapterTraining', 'lowRankTraining', 'lowRankRequest']) {
      context[name] = vm.runInNewContext(variables.get(name), context);
    }
    assert.equal(context.controlTextRecipe, bridge === true);
    assert.equal(context.lowRankRequest, bridge === true);
    assert.equal(vm.runInNewContext(fields.get('train_adapter'), context), bridge);
    assert.equal(vm.runInNewContext(fields.get('adapter_lr'), context), 0);
    context.isMossImageModel = false;
    assert.equal(vm.runInNewContext(fields.get('train_adapter'), context), null);
    assert.equal(vm.runInNewContext(fields.get('adapter_lr'), context), null);
  }
});

test('MOSS dense decomposed families follow server capabilities and transfer policy', () => {
  const api = load('utils/trainingCapabilities.ts');
  const caps = {adapter_families:{
    moss_image:{trainable:['lora','dora','loha','doha','lokr','dokr'],training_block_swap_bare_parameters:true},
    zimage:{trainable:['lora','dora','loha','lokr'],training_block_swap_bare_parameters:false},
  }};
  assert.deepEqual(api.trainableAdapterAlgorithmsForRun(caps,'moss_image','lora',3),['lora','loha','lokr']);
  for (const [algorithm,family] of [['lora','dora'],['loha','doha'],['lokr','dokr']]) {
    assert.equal(api.decomposedAdapterFamily(algorithm),family);
    assert.equal(api.weightDecomposeTrainable(caps,'moss_image',algorithm),true);
    assert.equal(api.weightDecomposeTrainable(undefined,'moss_image',algorithm),false);
  }
  assert.equal(api.weightDecomposeTrainable(caps,'zimage','loha'),false);
  assert.equal(api.weightDecomposeTrainable(caps,'zimage','lokr'),false);
  assert.deepEqual(api.trainableAdapterAlgorithmsForRun(caps,'moss_image','relora',0),['lora']);
});

require("../tests/training-monitor.test.cjs");
require("../tests/training-epochs.test.cjs");


test('fixed KV controls derive defaults from schema and preserve explicit false', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const startup={modelInfo:{type:'anima'},generationDefaults:{txt2img:{cross_attention_kv_cache:true,cross_attention_kv_cache_max_mb:91}}};
  const changes=[];
  const Component=load('components/common/FixedConditionKVControls.tsx',{
    '@/contexts/StartupContext':{useStartup:()=>startup},'./NumberInput':{default:()=>null},'react/jsx-runtime':{jsx,jsxs:jsx},
  }).default;
  let view=Component({params:{},onChange:value=>changes.push(value)});
  let checkbox=walk(view).find(n=>n.type==='input');assert.equal(checkbox.props.checked,true);
  checkbox.props.onChange({target:{checked:false}});assert.deepEqual(changes,[{cross_attention_kv_cache:false}]);
  view=Component({params:changes[0],onChange:()=>{}});assert.equal(walk(view).find(n=>n.type==='input').props.checked,false);
  startup.modelInfo.type='moss_image';assert.equal(Component({params:{},onChange:()=>{}}),null);
  startup.modelInfo.type='anima';startup.generationDefaults=undefined;assert.equal(Component({params:{},onChange:()=>{}}),null);
});

test('YuE2 NAR cache control respects resolved legacy-on and explicit off', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const Component=load('components/generation/Yue2AudioControls.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx},
    '../common/Card':{default:()=>null},'../common/Input':{default:()=>null},'../common/NumberInput':{default:()=>null},
    '../common/Select':{default:()=>null},'../common/Textarea':{default:()=>null},}).default;
  const onChange=()=>{},defaults={yue2_nar_kv_cache:true};
  assert.equal(walk(Component({params:{},defaults,onChange})).find(n=>n.type==='input').props.checked,true);
  assert.equal(walk(Component({params:{yue2_nar_kv_cache:false},defaults,onChange})).find(n=>n.type==='input').props.checked,false);
});


test('fixed KV options preserve omitted/default and explicit false in every image and YuE2 transport', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,body){sent.push({url,body});return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention:value=>value??'',resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  for(const name of ['generateTxt2Img','generateImg2Img','generateInpaint','generateOutpaint']){
    await api[name]({prompt:'fixture'},image,image);
    assert.equal(sent.at(-1).body.get('cross_attention_kv_cache'),null);
    for(const value of [false,true]){
      await api[name]({prompt:'fixture',cross_attention_kv_cache:value,cross_attention_kv_cache_max_mb:13},image,image);
      assert.equal(sent.at(-1).body.get('cross_attention_kv_cache'),String(value));
      assert.equal(sent.at(-1).body.get('cross_attention_kv_cache_max_mb'),'13');
    }
  }
  client.get = imageModelGet('yue2');
  for(const value of [undefined,false,true]){
    await api.generateTxt2Aud({prompt:'fixture',yue2_nar_kv_cache:value});
    const payload=JSON.parse(JSON.stringify(sent.at(-1).body));
    assert.equal(payload.yue2_nar_kv_cache,value);
    assert.equal(Object.hasOwn(payload,'yue2_nar_kv_cache'),value!==undefined);
  }
});


test('Anima optimization controls use schema defaults and explicit false', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const startup={modelInfo:{type:'anima'},generationDefaults:{txt2img:{anima_cfg_batch:true,anima_fuse_pointwise:false,anima_reuse_allocator:true}}};
  const Component=load('components/common/AnimaOptimizationControls.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx},'@/contexts/StartupContext':{useStartup:()=>startup}}).default;
  const changes=[];
  let inputs=walk(Component({params:{},onChange:value=>changes.push(value)})).filter(node=>node.type==='input');
  assert.deepEqual(inputs.map(node=>node.props.checked),[true,false,true]);
  inputs[0].props.onChange({target:{checked:false}});assert.deepEqual(changes,[{anima_cfg_batch:false}]);
  inputs=walk(Component({params:changes[0],onChange:()=>{}})).filter(node=>node.type==='input');
  assert.equal(inputs[0].props.checked,false);
  startup.modelInfo.type='sdxl';assert.equal(Component({params:{},onChange:()=>{}}),null);
  startup.modelInfo.type='anima';startup.generationDefaults=undefined;assert.equal(Component({params:{},onChange:()=>{}}),null);
});

test('Anima optimization options preserve omitted and explicit booleans in all image transports', async () => {
  const sent=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,body){sent.push({url,body});return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './globalGenerationSettings':{resolveGlobalAttentionType:value=>value??'normal',resolveSparseAttention:value=>value??'',resolveGlobalAttentionImpl:value=>value??'conduit',resolveGlobalAttentionMethod:value=>value??'normal'},'./trainingCapabilities':{}});
  const image=new Blob(['fixture'],{type:'image/png'});
  const keys=['anima_cfg_batch','anima_fuse_pointwise','anima_reuse_allocator'];
  for(const name of ['generateTxt2Img','generateImg2Img','generateInpaint','generateOutpaint']){
    await api[name]({prompt:'fixture'},image,image);
    for(const key of keys)assert.equal(sent.at(-1).body.get(key),null);
    for(const value of [false,true]){
      await api[name]({prompt:'fixture',...Object.fromEntries(keys.map(key=>[key,value]))},image,image);
      for(const key of keys)assert.equal(sent.at(-1).body.get(key),String(value));
    }
  }
});


test('PiD override checks both architecture and channels', () => {
  const {isVaeCompatible,isPidDecoderPath}=load('utils/vaeCompatibility.ts');
  const pid={kind:'pid_decoder',arch:'sdxl',latent_channels:4};
  for(const [channels,arch,expected] of [[16,'anima',false],[4,'anima',false],[4,'sd15',false],
    [16,'sdxl',false],[4,'sdxl',true],[4,'SDXL',true],[null,'sd15',false],
    [16,null,false],[4,null,true],[null,null,true]]) {
    assert.equal(isVaeCompatible(pid,channels,arch),expected,`${arch}/${channels}`);
  }
  assert(isVaeCompatible({kind:'autoencoder',arch:'sd15',latent_channels:4},4,'sdxl'));
  assert(!isVaeCompatible({kind:'autoencoder',latent_channels:4},16,'anima'));
  assert(isPidDecoderPath('C:\\models\\PiD_sdxl.pth'));
  assert(!isPidDecoderPath('/models/PiD_sdxl/other.pth'));
  assert(!isPidDecoderPath(null));
});

test('Selected overrides remain visible and clearable outside component tabs', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const compat=load('utils/vaeCompatibility.ts');
  const Summary=load('components/common/GenerationOverrideSummary.tsx',{
    'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/vaeCompatibility':compat,
  }).default;
  const changes=[];
  const props={vaePath:'C:/models/PiD_sdxl.pth',textEncoderPath:'C:/models/encoder',
    isPidDecoder:true,loadedArch:'anima',loadedLatentChannels:16,
    onClearVae:()=>changes.push(['vae_path',null]),onClearTextEncoder:()=>changes.push(['text_encoder_path',null])};
  let nodes=walk(Summary(props));
  assert.equal(nodes.filter(n=>n.props?.role==='alert').length,1);
  const buttons=nodes.filter(n=>n.type==='button');
  buttons[0].props.onClick();buttons[1].props.onClick();
  assert.deepEqual(changes,[['vae_path',null],['text_encoder_path',null]]);
  nodes=walk(Summary({...props,loadedArch:'sdxl',loadedLatentChannels:4}));
  assert.equal(nodes.filter(n=>n.props?.role==='alert').length,0);
  nodes=walk(Summary({...props,isPidDecoder:false,disabled:true}));
  assert.equal(nodes.filter(n=>n.props?.role==='alert').length,0);
  assert(nodes.filter(n=>n.type==='button').every(n=>n.props.disabled));
  assert.equal(Summary({...props,vaePath:null,textEncoderPath:null}),null);
  const section=fs.readFileSync(path.join(sourceRoot,'components/common/ModelLoadSection.tsx'),'utf8');
  assert(section.indexOf('<GenerationOverrideSummary')<section.indexOf('className="overflow-y-auto overscroll-contain pr-1"'));
  assert(section.includes('selectedVae?.path === vaePath'));
});

test('Concept history and caption controls preserve explicit off and false values', () => {
  const jsx=(type,props)=>({type,props});
  const walk=(node,result=[])=>{if(Array.isArray(node)){node.forEach(n=>walk(n,result));return result;}if(!node||typeof node!=='object')return result;result.push(node);walk(node.props?.children,result);return result;};
  const controls=load('components/training/ConceptOrderEnhancements.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx}});
  const changes=[];
  let config={exposure_priority:'least_mean',caption_match_mode:'script_aware',caption_auto_discover:true};
  const update=patch=>{changes.push(patch);config={...config,...patch};};
  let nodes=walk(controls.ConceptHistoryOptions({config,onChange:update}));
  assert.equal(nodes.find(n=>n.type==='select').props.value,'least_mean');
  assert(nodes.some(n=>n.type==='p'));
  nodes.find(n=>n.type==='select').props.onChange({target:{value:'off'}});
  nodes=walk(controls.ConceptHistoryOptions({config,onChange:update}));
  assert.equal(nodes.find(n=>n.type==='select').props.value,'off');
  assert(!nodes.some(n=>n.type==='p'));
  nodes=walk(controls.ConceptCaptionOptions({config,onChange:update}));
  nodes.find(n=>n.type==='select').props.onChange({target:{value:'word'}});
  nodes.find(n=>n.type==='input').props.onChange({target:{checked:false}});
  assert.deepEqual(config,{exposure_priority:'off',caption_match_mode:'word',caption_auto_discover:false});
  assert.deepEqual(changes,[{exposure_priority:'off'},{caption_match_mode:'word'},{caption_auto_discover:false}]);
  assert.equal(controls.ConceptHistoryOptions({config:{},onChange:update}),null);
  assert.equal(controls.ConceptCaptionOptions({config:{},onChange:update}),null);
});

test('Enhanced concept recipe survives presets and request pass-through as one nested object', () => {
  const params=load('components/training/trainingParams.ts');
  const recipe={enabled:true,category:'character',exposure_priority:'least_mean',caption_match_mode:'script_aware',
    caption_auto_discover:false,match_natural_language:true,caption_aliases:{synthetic_subject:['Alternate Subject','synthetic_subject']}};
  assert(params.PARAM_KEYS.includes('concept_batch_order'));
  const restored=params.presetConfigToParams({concept_batch_order:JSON.parse(JSON.stringify(recipe))});
  assert.deepEqual(restored.concept_batch_order,recipe);
  assert.deepEqual(params.passThroughParams(restored).concept_batch_order,recipe);
});

test('Anima partition position flag reaches the request and survives restore', () => {
  const params=load('components/training/trainingParams.ts');
  const defaults=load('components/training/trainingConfigDefinitions.tsx');
  assert.equal(defaults.DEFAULT_PARAMS.anima_partition_position_enabled,false);
  assert.equal(params.passThroughParams({anima_partition_position_enabled:true}).anima_partition_position_enabled,true);
  assert.equal(params.presetConfigToParams({anima_partition_position_enabled:true}).anima_partition_position_enabled,true);
});

test('Anima stagewise mode and zero position coefficient survive request and preset restore', () => {
  const params=load('components/training/trainingParams.ts');
  const defaults=load('components/training/trainingConfigDefinitions.tsx').DEFAULT_PARAMS;
  for (const key of ['anima_partition_execution','anima_stagewise_position_scale']) {
    assert.equal(Object.hasOwn(defaults,key),true);
    assert.equal(defaults[key],undefined);
  }
  const values={anima_partition_execution:'stagewise',anima_stagewise_position_scale:0};
  const restored=params.presetConfigToParams(values);
  const outgoing=params.passThroughParams(restored);
  assert.equal(outgoing.anima_partition_execution,'stagewise');
  assert.equal(outgoing.anima_stagewise_position_scale,0);
  assert.equal(params.passThroughParams({}).anima_stagewise_position_scale,undefined);
});


test('dictionary paging cancels obsolete queries and ignores inverse-order replies', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(), requests=[];
  const h=hookHarness(react=>load('hooks/useTagDictionary.ts',{react,'@/utils/api':{
    searchTagDictionary(...args){const task=deferred();requests.push({args,...task});return task.promise;},
  }}).useTagDictionary);
  try {
    h.render(); await clock.flush();
    assert.equal(requests.length,1); assert.equal(requests[0].args[1],undefined);
    assert.equal(requests[0].args[2],1); assert.equal(requests[0].args[3],undefined);
    h.render().setQuery(' new ');h.render();
    assert(requests[0].args[4].aborted);await clock.flush();
    assert.equal(requests[1].args[0],'new');
    requests[1].resolve({tags:[{id:2,tag:'new'}],total:3,page:1,page_size:2});await Promise.resolve();
    assert.equal(h.render().data.tags[0].tag,'new');
    requests[0].resolve({tags:[{id:1,tag:'old'}],total:1,page:1,page_size:2});await Promise.resolve();
    assert.equal(h.render().data.tags[0].tag,'new');
    h.render().setPage(2);h.render();await clock.flush();assert.equal(requests[2].args[2],2);
    requests[2].reject(new Error('Offline'));await Promise.resolve();
    assert.equal(h.render().error,'Offline');assert.equal(h.render().loading,false);
    h.render().refresh();h.render();await clock.flush();
    requests[3].resolve({tags:[],total:0,page:2,page_size:2});await Promise.resolve();
    h.render();await clock.flush();assert.equal(requests[4].args[2],1);
    requests[4].resolve({tags:[],total:0,page:1,page_size:2});await Promise.resolve();
    assert.equal(h.render().data.total,0);assert.equal(h.render().error,null);
    h.render().setCategory('character');h.render();await clock.flush();
    assert.equal(requests[5].args[1],'character');assert.equal(requests[5].args[2],1);
    h.unmount();assert(requests[5].args[4].aborted);
    requests[5].resolve({tags:[],total:0,page:1,page_size:2});await Promise.resolve();
  } finally { clock.restore(); }
});

test('dictionary view displays API rows and distinct loading/error/empty states', () => {
  const jsx=(type,props)=>({type,props}),walk=(node,out=[])=>{
    if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;
  };
  let view={query:'',category:'all',page:1,data:null,loading:true,error:null,
    refresh(){},setQuery(){},setCategory(){},setPage(){}};
  const Component=load('components/dataset/TagDictionaryManager.tsx',{
    'react/jsx-runtime':{jsx,jsxs:jsx},'lucide-react':{},
    '@/hooks/useTagDictionary':{useTagDictionary:()=>view},
  }).default;
  assert(walk(Component()).some(n=>n.props?.role==='status'));
  view={...view,loading:false,error:'Offline'};assert(walk(Component()).some(n=>n.props?.role==='alert'));
  view={...view,error:null,data:{tags:[{id:1,tag:'visible_tag',category:'general',count:42,is_official:true}],total:3,page_size:2}};
  const nodes=walk(Component());assert(nodes.some(n=>n.type==='td'&&n.props.children==='visible_tag'));
  assert.equal(nodes.find(n=>n.type==='button'&&n.props.children==='Next').props.disabled,false);
  assert(!nodes.some(n=>['Import','Export','Add Tag'].includes(n.props?.children)));
});


test('dictionary transport inherits omitted pagination and forwards abort ownership', async () => {
  const requests=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},
    async get(url,options){requests.push({url,options});return {data:{tags:[],total:0,page:1,page_size:100}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{}});
  await api.searchTagDictionary();assert.equal(requests[0].options.params.page,undefined);
  assert.equal(requests[0].options.params.page_size,undefined);
  const controller=new AbortController();await api.searchTagDictionary('x','artist',2,0,controller.signal);
  assert.deepEqual(requests[1].options.params,{search:'x',category:'artist',page:2,page_size:0});
  assert.equal(requests[1].options.signal,controller.signal);
});


test('tag load state shares work, survives remount and retries partial or failed loads', async () => {
  const {deferred}=require('./test-hook-harness.cjs');
  const {createTagLoadState}=load('utils/tagLoadState.ts');
  const tasks=[],seen=[];let status={general:false,aliases:false},progress;
  const store=createTagLoadState(()=>{const task=deferred();tasks.push(task);return task.promise;},
    ()=>status,callback=>{progress=callback;return ()=>{};});
  const unsubscribe=store.subscribe(value=>seen.push(value));
  const first=store.ensure();assert.equal(first,store.ensure());await Promise.resolve();assert.equal(tasks.length,1);
  unsubscribe();const remount=[];const off=store.subscribe(value=>remount.push(value));
  assert.equal(remount[0].isLoading,true);
  status={general:true,aliases:false};progress();assert.equal(remount.at(-1).loadStatus.general,true);
  tasks[0].resolve();await first;
  assert.equal(store.getSnapshot().isLoaded,false);assert(store.getSnapshot().error);
  await store.ensure();assert.equal(tasks.length,1); // Back off incomplete loads.
  const retry=store.ensure(true);await Promise.resolve();tasks[1].reject(new Error('offline'));await retry;
  assert.equal(store.getSnapshot().error,'offline');
  const success=store.ensure(true);await Promise.resolve();status={general:true,aliases:true};
  tasks[2].resolve();await success;assert.equal(store.getSnapshot().isLoaded,true);
  await store.ensure();assert.equal(tasks.length,3);assert.equal(store.getSnapshot().error,null);
  off();const before=remount.length;progress();assert.equal(remount.length,before);
  assert.equal(seen.at(-1).isLoading,true); // Unmounted subscriber receives no completion.
});

test('tag provider subscribes across remounts without eagerly downloading full taglists', async () => {
  const {hookHarness}=require('./test-hook-harness.cjs');
  const listeners=new Set();let snapshot={isLoading:false,isLoaded:false,loadStatus:{general:false},error:null},loads=0;
  const utility={getTagLoadSnapshot:()=>snapshot,subscribeTagLoadState(fn){listeners.add(fn);fn(snapshot);return ()=>listeners.delete(fn);},
    loadAllTags:async()=>{loads++;},retryTagLists:async()=>{},searchTags:async()=>[],getCategoriesForTags:async()=>new Map()};
  const jsx=(type,props)=>({type,props});
  const create=()=>hookHarness(react=>{
    react.createContext=()=>({Provider:'provider'});
    return load('contexts/TagSuggestionsContext.tsx',{react,'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/tagSuggestions':utility}).TagSuggestionsProvider;
  });
  const old=create();old.render({children:null});old.unmount();assert.equal(listeners.size,0);
  const during=create();assert.equal(during.render({children:null}).props.value.isLoading,false);
  snapshot={isLoading:false,isLoaded:true,loadStatus:{general:true},error:null};listeners.forEach(fn=>fn(snapshot));
  assert.equal(during.render({children:null}).props.value.isLoaded,true);during.unmount();
  const after=create();assert.equal(after.render({children:null}).props.value.isLoaded,true);
  assert.equal(listeners.size,1);after.unmount();assert.equal(listeners.size,0);assert.equal(loads,0);
});


test('tag search and category resolution prefer lightweight server endpoints and fall back on 404', async () => {
  const original=global.fetch,urls=[];
  global.fetch=async (url)=>{urls.push(String(url));
    if(String(url).startsWith('/api/v1/tags/search')) return {ok:true,status:200,json:async()=>({results:[{tag:'cat',count:100,category:'General'}]})};
    if(String(url)==='/api/v1/tags/resolve-categories') return {ok:true,status:200,json:async()=>({results:[{tag:'cat',category:'General',normalized:'cat'}]})};
    return {ok:false,status:404,json:async()=>({})};
  };
  try {
    const tags=load('utils/tagSuggestions.ts');
    const result=await tags.searchTags('cat');
    assert(result.some(row=>row.tag==='cat'));
    assert.equal(urls.length,1);
    // Cached repeat search does not hit network.
    const cached=await tags.searchTags('cat');
    assert.equal(cached[0].tag,'cat');
    assert.equal(urls.length,1);
    const cats=await tags.getCategoriesForTags(['cat']);
    assert.equal(cats.get('cat'),'General');
    assert.equal(urls.length,2);
    // Cached category resolution does not hit network.
    const cats2=await tags.getCategoriesForTags(['cat']);
    assert.equal(cats2.get('cat'),'General');
    assert.equal(urls.length,2);
  } finally {global.fetch=original;}

  // Legacy 404 fallback still shares the full loader and avoids refetching timestamps.
  const fallbackUrls=[];
  global.fetch=async url=>{fallbackUrls.push(String(url));
    if(String(url).startsWith('/api/v1/tags/search')||String(url)==='/api/v1/tags/resolve-categories') return {ok:false,status:404,json:async()=>({})};
    return {ok:true,status:200,json:async()=>
      String(url).endsWith('/timestamps')?{}:String(url).includes('/tagother/')?{cat:['ねこ']}:{cat:100}};};
  try {
    const tags=load('utils/tagSuggestions.ts');
    await Promise.all([tags.loadAllTags(),tags.searchTags('cat'),tags.getCategoriesForTags(['cat'])]);
    assert.equal(fallbackUrls.filter(url=>url.endsWith('/timestamps')).length,1);
    assert.equal(tags.getTagLoadSnapshot().isLoaded,true);
    const result=await tags.searchTags('ca');assert(result.some(row=>row.tag==='cat'));
    const countAfter=fallbackUrls.length;
    await tags.getCategoriesForTags(['cat']);assert.equal(fallbackUrls.length,countAfter);
  } finally {global.fetch=original;}
});


test('serial polling never overlaps, discards old identities and survives recoverable errors', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(),requests=[],applied=[],errors=[];
  const h=hookHarness(react=>load('hooks/useSerialPolling.ts',{react}).useSerialPolling);
  const read=signal=>{const task=deferred();requests.push({signal,...task});return task.promise;};
  const render=(id=1,enabled=true)=>h.render(read,value=>applied.push([id,value]),
    {identity:id,enabled,intervalMs:2000,onError:error=>errors.push(error.message)});
  try {
    render();assert.equal(requests.length,1);assert.equal(clock.size,0);
    render();await clock.flush();assert.equal(requests.length,1);
    render(2);assert(requests[0].signal.aborted);assert.equal(requests.length,2);
    requests[0].resolve('old');await Promise.resolve();assert.deepEqual(applied,[]);
    requests[1].resolve('new');await Promise.resolve();assert.deepEqual(applied,[[2,'new']]);
    assert.equal(clock.size,1);await clock.flush();assert.equal(requests.length,3);
    requests[2].reject(new Error('offline'));await Promise.resolve();assert.deepEqual(errors,['offline']);
    await clock.flush();assert.equal(requests.length,4);
    render(2,false);assert(requests[3].signal.aborted);
    requests[3].resolve('late');await Promise.resolve();assert.equal(applied.length,1);assert.equal(clock.size,0);
    h.unmount();
  } finally {clock.restore();}
});

test('serial polling uses current callbacks without restarting and cancels delayed first ticks', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(),task=deferred(),values=[];let reads=0;
  const h=hookHarness(react=>load('hooks/useSerialPolling.ts',{react}).useSerialPolling);
  const render=label=>h.render(async()=>{reads++;return task.promise;},value=>values.push([label,value]),
    {identity:'same',enabled:true,intervalMs:2000,immediate:false});
  try {
    render('old');assert.equal(reads,0);await clock.flush();assert.equal(reads,1);
    render('latest');task.resolve(7);await Promise.resolve();await Promise.resolve();await Promise.resolve();
    assert.deepEqual(values,[['latest',7]]);assert.equal(clock.size,1);
    h.unmount();assert.equal(clock.size,0);
  } finally {clock.restore();}
});

test('grid suggestions reject inverse-order responses and cancel blur work on unmount', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(),requests=[];
  const context={loadStatus:{},searchTags(){const task=deferred();requests.push(task);return task.promise;}};
  const jsx=(type,props)=>({type,props}),walk=(node,out=[])=>{
    if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;
  };
  const h=hookHarness(react=>load('components/dataset/viewer/ItemGridColumn.tsx',{
    react,'react/jsx-runtime':{jsx,jsxs:jsx},'lucide-react':{},'@/utils/api':{},
    '@/components/common/TagSuggestions':{default:'suggestions'},'@/utils/tagSuggestions':{},
    '@/contexts/TagSuggestionsContext':{useTagSuggestions:()=>context},
  }).default);
  const props={items:[],selectedItems:new Set(),excludedItems:new Set(),currentItem:null,tagFilter:'',
    search:'',page:1,pageSize:50,total:0,loading:false,allMatchingSelected:false};
  const render=()=>h.render(props);
  const input=()=>walk(render()).find(n=>n.type==='input'&&n.props.placeholder==='Add tag filter...').props;
  try {
    input().onChange({target:{value:'old'}});render();await clock.flush();
    input().onChange({target:{value:'new'}});render();await clock.flush();
    requests[1].resolve([{tag:'new',count:2,category:'general'}]);await Promise.resolve();
    assert.equal(walk(render()).find(n=>n.type==='suggestions').props.suggestions[0].tag,'new');
    requests[0].resolve([{tag:'old',count:1,category:'general'}]);await Promise.resolve();
    assert.equal(walk(render()).find(n=>n.type==='suggestions').props.suggestions[0].tag,'new');
    input().onBlur();assert.equal(clock.size,1);h.unmount();assert.equal(clock.size,0);
  } finally {clock.restore();}
});


test('training status transports forward read cancellation without altering endpoints', async () => {
  const requests=[];
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},
    async get(url,options){requests.push({url,options});return {data:{}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{}});
  const controller=new AbortController();
  await api.getTrainingStatus(12,controller.signal);await api.getLrScheduleStatus(12,controller.signal);
  await api.getTimestepDistributionStatus(12,controller.signal);
  assert.deepEqual(requests.map(row=>row.url),['/training/runs/12/status','/training/runs/12/lr-schedule','/training/runs/12/timestep-distribution']);
  assert(requests.every(row=>row.options.signal===controller.signal));
});

test('Hub status refresh cannot publish an old run response or update after unmount', async () => {
  const {hookHarness,deferred}=require('./test-hook-harness.cjs');
  const tasks=[],updates=[],jsx=(type,props)=>({type,props});
  const walk=(node,out=[])=>{if(Array.isArray(node))node.forEach(n=>walk(n,out));
    else if(node&&typeof node==='object'){out.push(node);walk(node.props?.children,out);}return out;};
  const h=hookHarness(react=>load('components/training/HubUploadStatus.tsx',{
    react,'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/api':{
      getTrainingStatus(id,signal){const task=deferred();tasks.push({id,signal,...task});return task.promise;},
    },
  }).default);
  const props=id=>({runId:id,value:{state:'completed'},onRefresh:value=>updates.push([id,value])});
  walk(h.render(props(1))).find(n=>n.type==='button').props.onClick();
  h.render(props(2));assert(tasks[0].signal.aborted);
  tasks[0].resolve({hf_upload:{state:'old'}});await Promise.resolve();assert.deepEqual(updates,[]);
  walk(h.render(props(2))).find(n=>n.type==='button').props.onClick();h.unmount();
  assert(tasks[1].signal.aborted);tasks[1].resolve({hf_upload:{state:'late'}});await Promise.resolve();
  assert.deepEqual(updates,[]);
});


test('component discovery transport preserves omitted, false and forced refresh policies', async () => {
  const calls=[],client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},
    async get(url,options){calls.push({url,options});return {data:{}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{}});
  for(const force of [undefined,false,true]) {
    await api.getCurrentModelComponents(force);await api.getCurrentModelComponentCandidates('vae',force);
    assert.equal(calls.at(-2).options.params.force_rescan,force);
    assert.equal(calls.at(-1).options.params.force_rescan,force);
    assert.equal(calls.at(-1).options.params.slot,'vae');
  }
});

test('forced component refresh supersedes ordinary in-flight reads without duplicating matching requests', async () => {
  const {hookHarness,deferred}=require('./test-hook-harness.cjs');
  const calls=[],jsx=(type,props)=>({type,props});
  const h=hookHarness(react=>{
    react.createContext=()=>({Provider:'provider'});react.useMemo=fn=>fn();
    return load('contexts/ModelComponentsContext.tsx',{react,'react/jsx-runtime':{jsx,jsxs:jsx},'@/utils/api':{
      getCurrentModelComponents(force){const task=deferred();calls.push({force,...task});return task.promise;},
    }}).ModelComponentsProvider;
  });
  const view=()=>h.render({children:null}).props.value;
  const first=view().refresh(4);const forced=view().refresh(4,true);
  assert.equal(forced,view().refresh(4,true));assert.equal(calls.length,2);
  calls[1].resolve({model_revision:4,component_revision:8});await forced;
  calls[0].resolve({model_revision:4,component_revision:7});await first;
  assert.equal(view().snapshot.component_revision,8);h.unmount();
});


test('portable Anima encoder choices are model-scoped, explicit and recoverable after load failure', async () => {
  const {hookHarness,fakeTimeouts}=require('./test-hook-harness.cjs');
  const clock=fakeTimeouts(),oldWindow=global.window,oldAlert=global.alert,oldConsole=console.error;
  global.window={setTimeout:global.setTimeout,clearTimeout:global.clearTimeout};global.alert=()=>{};console.error=()=>{};
  const jsx=(type,props)=>({type,props}),requests=[];
  const models=[['anima','a'],['anima','b'],['sdxl','sd']].map(([architecture,path])=>({architecture,path,name:path,source_type:'safetensors'}));
  let fail=false,refreshes=0;
  const startup={isBackendReady:true,modelInfo:null,modelInfoVersion:0,refreshModelInfo:async()=>{refreshes++;}};
  const h=hookHarness(react=>{
    react.useId=()=> 'fixture-encoder';
    const stubs={react,'react/jsx-runtime':{jsx,jsxs:jsx},'lucide-react':{},
      '@/contexts/StartupContext':{useStartup:()=>startup},'@/utils/archConstraints':{archDisplayName:x=>x},
      '@/utils/api':{getModels:async()=>({models}),fetchTextEncoders:async()=>({text_encoders:[]}),
        loadModel:async(...args)=>{requests.push(args);if(fail)throw {response:{data:{detail:'Select the recorded encoder'}}};return {success:true};}}};
    for(const name of ['Card','Button','Select','MiniMaxH3ReferenceBankPanel','DiTRewiringSummary','ModelParameterStructure','DiTAcousticExportPanel'])
      stubs['./'+name]={__esModule:true,default:name};
    return load('components/common/ModelSelector.tsx',stubs).default;
  });
  const render=()=>descendants(h.render({embedded:true,h3LoadOptions:{},onSelectionChange(){}}));
  const select=path=>render().find(n=>n.type==='Select'&&n.props.label==='Model').props.onChange({target:{value:path}});
  const encoder=()=>render().find(n=>n.type==='input'&&n.props.id==='fixture-encoder');
  const submit=()=>render().find(n=>n.type==='Button'&&['Load Model','Reload Model'].includes(n.props.children)).props.onClick();
  try {
    render();await clock.flush();await Promise.resolve();select('a');
    encoder().props.onChange({target:{value:'  user-store/qwen-a  '}});await submit();
    assert.equal(requests.at(-1)[4],'user-store/qwen-a');
    select('b');assert.equal(encoder().props.value,'');encoder().props.onChange({target:{value:'qwen-b'}});
    select('a');assert.equal(encoder().props.value,'  user-store/qwen-a  ');
    fail=true;await submit();assert(render().some(n=>n.props?.role==='alert'));
    assert.equal(encoder().props.value,'  user-store/qwen-a  ');assert.equal(encoder().props.disabled,false);
    fail=false;select('sd');assert.equal(encoder(),undefined);await submit();assert.equal(requests.at(-1)[4],null);
    select('b');assert.equal(encoder().props.value,'qwen-b');encoder().props.onChange({target:{value:''}});
    await submit();assert.equal(requests.at(-1)[4],null);assert.equal(refreshes,4);
  } finally {h.unmount();clock.restore();global.window=oldWindow;global.alert=oldAlert;console.error=oldConsole;}
});


test('image transports preserve explicit fields, ordering and file bytes against omission-aware goldens', async () => {
  const fixture=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../tests/fixtures/image-transport-golden.json'),'utf8'));
  const crypto=require('node:crypto'),sent=[],originalFetch=global.fetch,originalStorage=global.localStorage;
  const oldLog=console.log;console.log=()=>{};
  const client={get:imageModelGet('anima', {}),interceptors:{request:{use(){}},response:{use(){}}},async post(url,body){sent.push({url,body});return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},
    './tempImageStorage':{loadTempImage:async()=> 'data:image/png;base64,Zml4dHVyZQ=='},
    './attentionSettings':{resolveSparseAttention:x=>x??'',resolveGlobalAttentionType:x=>x??'normal',resolveGlobalAttentionImpl:x=>x??'conduit',resolveGlobalAttentionMethod:x=>x??'normal'},'./trainingCapabilities':{}});
  global.localStorage={getItem:key=>key.endsWith('_images')?JSON.stringify({'1':'fixture-temp'}):null};
  global.fetch=async()=>({blob:async()=>new Blob(['URL fixture'],{type:'image/png'})});
  try {
    for(const expected of fixture.records){
      const item=fixture.cases.find(item=>item.id===expected.case),params=structuredClone(item.params);
      if(item.reference_files)params.ref_images=[new Blob(['reference1']),new Blob(['reference2'])];
      const before=structuredClone(params);
      const image=item.url_files?'fixture://image':new Blob(['image fixture'],{type:'image/png'});
      await api[expected.method](params,image,image);
      assert.deepEqual(params,before,'transport must not mutate its caller');
      const {url,body}=sent.at(-1),entries=[];
      for(const [key,value]of body.entries())entries.push([key,typeof value==='string'?value:{name:value.name,type:value.type,hex:Buffer.from(await value.arrayBuffer()).toString('hex')}]);
      const digest=crypto.createHash('sha256').update(JSON.stringify({url,entries})).digest('hex');
      assert.equal(entries.length,expected.entry_count,expected.method+'/'+expected.case);
      assert.equal(digest,expected.sha256,expected.method+'/'+expected.case);
    }
  } finally {global.fetch=originalFetch;global.localStorage=originalStorage;console.log=oldLog;}
});


test('generation cancel detection uses codes and rejects incidental cancel text or circular payloads', () => {
  const {isGenerationCancelled:cancelled}=load('utils/generationErrors.ts');
  assert(cancelled({response:{data:{code:'generation_cancelled',detail:'localized text'}}}));
  assert(cancelled({code:'ERR_CANCELED'}));
  assert(!cancelled({code:'SUSHIUI_GENERATION_STALLED',message:'Generation cancelled by user'}));
  assert(!cancelled({response:{data:{code:'lora_not_found',detail:'Generation cancelled by user'}}}));
  for(const message of ['Cannot open cancel.safetensors','failed to cancel request','cancellation check failed','Cancel decoder broken'])
    assert(!cancelled({message}));
  const error={message:'failure',filename:'cancel'};error.self=error;assert(!cancelled(error));
  assert(cancelled({response:{data:{detail:'Generation cancelled by user\n\nlegacy traceback'}}}));
  assert(cancelled({code:'ERR_BAD_RESPONSE',response:{data:{code:null,detail:'Generation cancelled by user\n\nlegacy traceback'}}}));
  assert(!cancelled({code:'ERR_CANCELED',response:{data:{code:'lora_not_found'}}}));
  assert(cancelled({message:'Iris generation cancelled during Reference Guide'}));
  assert(!cancelled({response:{data:{detail:{reason:'cancelled'}}}}));
  for(const value of [null,undefined,'cancelled',1])assert(!cancelled(value));
});


function queuedIdentityInfo(overrides={}) {
  const generation_identity={schema_version:1,server_id:'a'.repeat(32),type:'anima',source:'fixture/モデル.safetensors',model_revision:3,component_revision:7,...overrides};
  return {type:generation_identity.type,source:generation_identity.source,generation_identity};
}

test('queue identities freeze lifecycle selection and distinguish component changes, restarts and exemptions', () => {
  const helper=load('utils/generationIdentity.ts'),info=queuedIdentityInfo();
  const expected=helper.captureQueueIdentity({type:'txt2img'},info),item={type:'txt2img',generationIdentity:expected};
  assert(Object.isFrozen(expected));assert.notEqual(expected,info.generation_identity);
  helper.assertQueuedModelIdentity(item,info);
  for(const change of [{source:'other'},{type:'sdxl'},{component_revision:8},{model_revision:4},{server_id:'b'.repeat(32)}])
    assert.throws(()=>helper.assertQueuedModelIdentity(item,queuedIdentityInfo(change)),/changed/);
  assert.throws(()=>helper.captureQueueIdentity({type:'img2txt',modelIdentity:{type:'anima',source:'old'}},info),/changed/);
  assert.throws(()=>helper.captureQueueIdentity({type:'txt2img'},{type:'anima',source:'legacy'}),/matching backend/);
  assert.throws(()=>helper.assertQueuedModelIdentity({type:'txt2img'},info),/no frozen/);
  for(const resource of [{type:'upscale'},{type:'iris_downstream'},{type:'txt2img',useTrainingModel:true,trainingRunId:185}]) {
    assert.equal(helper.captureQueueIdentity(resource,null),undefined);helper.assertQueuedModelIdentity(resource,null);
  }
  assert(helper.usesInferenceModel({type:'outpaint',useTrainingModel:true,trainingRunId:185}));
  assert(helper.usesInferenceModel({type:'txt2img',useTrainingModel:true}));
  const asset=new Blob(['immutable']),original={nested:[{strength:1}],asset},copy=helper.cloneQueueConfig(original);
  original.nested[0].strength=2;assert.equal(copy.nested[0].strength,1);assert.equal(copy.asset,asset);
  const safe=helper.cloneQueueConfig(JSON.parse('{"__proto__":{"polluted":true}}'));
  assert.equal(Object.getPrototypeOf(safe),Object.prototype);assert(Object.hasOwn(safe,'__proto__'));assert.equal({}.polluted,undefined);
});

test('the real queue provider preserves nested settings and identity across loop updates and model changes', () => {
  const {hookHarness}=require('./test-hook-harness.cjs'),helper=load('utils/generationIdentity.ts');
  let info=queuedIdentityInfo();const jsx=(type,props)=>({type,props});
  const h=hookHarness(react=>{
    react.createContext=()=>({Provider:'provider'});
    return load('contexts/GenerationQueueContext.tsx',{react,'react/jsx-runtime':{jsx,jsxs:jsx},
      '@/contexts/StartupContext':{useStartup:()=>({modelInfo:info})},'@/utils/generationIdentity':helper,
      '@/utils/attentionSettings':{resolveSparseAttention:x=>x??''},...queueContextStubs(),'@/utils/websocket':{wsClient:queueWsStub()}}).GenerationQueueProvider;
  });
  const value=()=>h.render({children:null}).props.value;
  try {
    const original={type:'txt2img',params:{prompt:'fixture',loras:[{strength:1}],vae_path:'fixture/vae'},prompt:'fixture',loopGroupId:'g',loopStepIndex:0};
    value().addToQueue(original);original.params.loras[0].strength=9;
    assert.equal(value().queue[0].params.loras[0].strength,1);
    assert.equal(value().queue[0].generationIdentity.component_revision,7);
    value().updateQueueItemByLoop('g',0,{params:{prompt:'updated'}});
    assert.equal(value().queue[0].generationIdentity.component_revision,7);
    info=queuedIdentityInfo({component_revision:8});value().addToQueue({type:'img2img',params:{prompt:'second'},prompt:'second'});
    assert.deepEqual(value().queue.map(item=>item.generationIdentity.component_revision),[7,8]);
    info={type:'anima',source:'legacy'};
    assert.doesNotThrow(()=>value().addToQueue({type:'txt2img',params:{prompt:'refused'},prompt:'refused'}));
    assert.equal(value().queue.at(-1).status,'failed');
    assert.match(value().queue.at(-1).error,/matching backend/);
    assert.equal(value().lastFailure.cancelled,false);
  } finally {h.unmount();}
});

test('all 13 transports carry identity only in the ASCII header and preserve omitted options', async () => {
  const helper=load('utils/generationIdentity.ts'),sent=[],oldLog=console.log;console.log=()=>{};
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url,body,config){sent.push({url,body,config});return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},'./generationIdentity':helper,
    './attentionSettings':{resolveSparseAttention:x=>x??'',resolveGlobalAttentionType:x=>x??'normal',resolveGlobalAttentionImpl:x=>x??'conduit',resolveGlobalAttentionMethod:x=>x??'normal'},'./trainingCapabilities':{}});
  const blob=new Blob(['fixture']),params={prompt:'fixture',image:blob,hint_tags:[]},identity=queuedIdentityInfo().generation_identity;
  const calls={generateImg2Txt:[params],generateTxt2Img:[params],generateImg2Img:[params,blob,undefined],generateInpaint:[params,blob,blob],generateOutpaint:[params,blob],
    generateTxt2Vid:[params],generateImg2Vid:[params,blob],generateRef2Vid:[params,{images:[],videos:[],audios:[]}],generateOutpaintVideo:[params,blob,undefined,[]],
    generateInpaintVideo:[params,blob,undefined,undefined],generateTxt2Aud:[params],generateAud2Aud:[params,blob],generateOutpaintAudio:[params,blob]};
  try {
    for(const [name,args]of Object.entries(calls)) {
      await api[name](...args);assert.equal(sent.at(-1).config.headers?.['X-SushiUI-Expected-Model'],undefined,name);
      await api[name](...args,{expectedModel:identity,cancelVersion:helper.generationCancellationVersion()});
      const request=sent.at(-1),header=request.config.headers['X-SushiUI-Expected-Model'];
      assert(/^[\x00-\x7f]*$/.test(header));assert.deepEqual(JSON.parse(decodeURIComponent(header)),identity,name);
      const body=request.body instanceof FormData?Object.fromEntries(request.body):request.body;
      for(const key of ['expectedModel','generation_identity','requestOptions'])assert(!Object.hasOwn(body,key));
    }
    assert.equal(new Set(sent.map(item=>item.url)).size,13);
  } finally {console.log=oldLog;}
});

test('cancel while fetching an input file prevents the later generation POST', async () => {
  const {deferred}=require('./test-hook-harness.cjs'),helper=load('utils/generationIdentity.ts'),fetching=deferred(),sent=[];
  const oldFetch=global.fetch,oldLog=console.log;console.log=()=>{};global.fetch=()=>fetching.promise;
  const client={get:imageModelGet(),interceptors:{request:{use(){}},response:{use(){}}},async post(url){sent.push(url);return {data:{success:true}};}};
  const api=load('utils/api.ts',{axios:{default:{create:()=>client}},'./websocket':{},'./generationIdentity':helper,
    './attentionSettings':{resolveSparseAttention:x=>x??'',resolveGlobalAttentionType:x=>x??'normal',resolveGlobalAttentionImpl:x=>x??'conduit'},'./trainingCapabilities':{}});
  try {
    const pending=api.generateImg2Img({prompt:'fixture'},'fixture://input',undefined,{expectedModel:queuedIdentityInfo().generation_identity,cancelVersion:helper.generationCancellationVersion()});
    await api.cancelGeneration();fetching.resolve({blob:async()=>new Blob(['input'])});
    await assert.rejects(pending,error=>error.code==='generation_cancelled');assert.deepEqual(sent,['/cancel']);
  } finally {global.fetch=oldFetch;console.log=oldLog;}
});

test('root dispatch rechecks identity, handles cancel/removal during preflight and passes frozen options', async () => {
  const {hookHarness,deferred,fakeTimeouts}=require('./test-hook-harness.cjs');
  const oldConsole=console.error;console.error=()=>{};
  async function scenario(mode) {
    const helper=load('utils/generationIdentity.ts'),clock=fakeTimeouts(),fresh=deferred(),seen=[],failures=[],completed=[],results=[];
    const info=queuedIdentityInfo(),item={id:'fixture',type:'txt2img',panel:'txt2img',params:{prompt:'fixture'},status:'pending',generationIdentity:helper.captureQueueIdentity({type:'txt2img'},info)};
    if(mode==='geometry')item.loopStepConfig={dimensionMultiples:{width:32,height:32}};
    let claimed=false;
    const queue={queue:[item],currentItem:null,startNextInQueue:()=>claimed?null:(claimed=true,{...item,status:'generating'}),
      failCurrentItem:message=>failures.push(message),publishFailure:failure=>failures.push(failure),completeCurrentItem:()=>completed.push(true),
      publishCompletedResult(result){results.push(result);},appendResult(){},getLoopGroupItems:()=>[]};
    const h=hookHarness(react=>load('components/generation/GenerationQueueProcessor.tsx',{react,
      '@/contexts/GenerationQueueContext':{useGenerationQueue:()=>queue,typeToPanel:type=>type},
      '@/contexts/StartupContext':{useStartup:()=>({modelLoaded:true,modelInfo:info,archCapabilities:{},resolveModality:()=>fresh.promise.then(modelInfo=>({fresh:mode!=='stale',modelInfo}))})},
      '@/utils/generationIdentity':helper,'@/utils/generationErrors':load('utils/generationErrors.ts'),
      '@/utils/loopGenerationInheritance':load('utils/loopGenerationInheritance.ts'),'@/utils/videoChain':{},'@/utils/outpaintQueueParams':{},
      '@/utils/partitionOverlay':load('utils/partitionOverlay.ts'),'@/utils/galleryLink':load('utils/galleryLink.ts'),
      '../common/MiniMaxH3ReferenceSelector':{EMPTY_MINIMAX_H3_REFERENCES:{}},'@/utils/api':{
        generateTxt2Img:async(params,options)=>{seen.push({params,options});return {image:{filename:'synthetic.png',parameters:JSON.stringify({anima_partition_actual:partitionFixture()})}};},
        isLatentOnlyResult:()=>false,getResultFilename:()=> 'synthetic.png',getImageResultFiles:()=>[],getResultSeed:()=>1,getResultAncestralSeed:()=>-1,isGenerationStalledError:()=>false,
      }}).default);
    try {
      h.render();h.render();assert.equal(seen.length,0);
      if(mode==='cancel')helper.noteGenerationCancellation();
      if(mode==='removed'){queue.queue=[];h.render();}
      fresh.resolve(mode==='mismatch'?queuedIdentityInfo({component_revision:8}):info);
      for(let i=0;i<14;i++)await Promise.resolve();
      if(mode==='success') {
        assert.equal(seen.length,1);assert.deepEqual(seen[0].options.expectedModel,item.generationIdentity);
        assert.equal(completed.length,1);assert.equal(failures.length,0);
        assert.deepEqual(results[0].params.anima_partition_actual,partitionFixture());
      } else {
        assert.equal(seen.length,0);assert.equal(completed.length,0);
        assert(failures.some(value=>typeof value==='object'&&value.cancelled===['cancel','removed'].includes(mode)));
      }
    } finally {h.unmount();clock.restore();}
  }
  try {for(const mode of ['mismatch','stale','cancel','removed','geometry','success'])await scenario(mode);}
  finally {console.error=oldConsole;}
});


test('startup change detection distinguishes a restarted backend with the same checkpoint and counters', () => {
  const {modelIdentity}=load('contexts/StartupContext.tsx',{react:{createContext:()=>({})},
    '@/contexts/AuthContext':{useAuth:()=>({isAuthenticated:true,isAuthEnabled:false,isLoading:false})},
    '@/utils/api':{},'@/utils/videoCodecGeometry':{}},'modelIdentity').helpers;
  assert.notEqual(modelIdentity(queuedIdentityInfo()),modelIdentity(queuedIdentityInfo({server_id:'b'.repeat(32)})));
  assert.equal(modelIdentity(queuedIdentityInfo()),modelIdentity(queuedIdentityInfo()));
});

test('Dataset edit completion preserves partial cancellation instead of forcing 100 percent', () => {
  const { batchCompletionProgress } = load('utils/batchProgress.ts');
  assert.equal(batchCompletionProgress('cancelled', 5, 20), 25);
  assert.equal(batchCompletionProgress('cancelled', 0, 0), 0);
  assert.equal(batchCompletionProgress('cancelled', 21, 20), 100);
  assert.equal(batchCompletionProgress('completed', 20, 20), 100);
  const source = fs.readFileSync(path.join(sourceRoot, 'components/dataset/batch/BatchOperationsPanel.tsx'), 'utf8');
  assert.equal((source.match(/setProgress\(batchCompletionProgress\(result.status, result.processed_count, targetCount\)\)/g) || []).length, 2);
});

test('Dataset category classes retain every prechange role and reject prototype names', () => {
  const { datasetCategoryClasses } = load('components/dataset/viewer/categoryPresentation.ts');
  const fixture=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../tests/fixtures/dataset-category-golden.json'),'utf8'));
  for (const row of fixture.cases) for (const role of ['grid','detail','summary']) {
    assert.equal(datasetCategoryClasses(row.category,role),row[role]);
  }
  for (const category of ['constructor','__proto__']) for (const role of ['grid','detail','summary']) {
    assert.equal(datasetCategoryClasses(category,role),datasetCategoryClasses('unlisted',role));
  }
  for (const [file,role] of [['ItemGridColumn.tsx','grid'],['ItemDetailColumn.tsx','detail'],['ActionsColumn.tsx','summary']]) {
    const source=fs.readFileSync(path.join(sourceRoot,'components/dataset/viewer',file),'utf8');
    assert.ok(source.includes('datasetCategoryClasses('));
    assert.ok(source.includes(', "'+role+'")'));
    assert.ok(!source.includes('const getCategoryColor'));
  }
});

test('Candidate tag identity keeps prechange Unicode behavior and the public utility export', () => {
  const { suggestionTagKey } = load('utils/tagIdentity.ts');
  const utility = load('utils/tagSuggestions.ts');
  const fixture=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../tests/fixtures/tag-identity-golden.json'),'utf8'));
  for (const row of fixture.cases) {
    assert.equal(suggestionTagKey(row.input),row.frontend_suggestion);
    assert.equal(utility.normalizeTagForMatching(row.input),row.frontend_suggestion);
  }
  assert.equal(fixture.cases.filter(row=>row.suggestion!==row.frontend_suggestion).length,2);
});

test('audio waveform helpers snap, clamp and map outpaint trims to the kept span', () => {
  const w = load('utils/audioWaveform.ts');
  assert.equal(w.snapTime(1.234, 0.04), 1.24);
  assert.equal(w.snapTime(0.30000000000000004, 0), 0.3);
  assert.equal(w.formatTimeMs(83.4567), '01:23.457');
  assert.deepEqual(w.chooseTickSpacing(100, 84), {major: 1, minor: 0.2});
  assert.deepEqual(w.normalizeNewRange(5, 4.99, 10, 0.1), {start: 4.99, end: 5.09});
  assert.deepEqual(w.normalizeNewRange(9.98, 9.99, 10, 0.1), {start: 9.9, end: 10});
  assert.deepEqual(w.resizeRangeEdge({start: 2, end: 3}, 'start', 2.95, 10, 0.1), {start: 2.9, end: 3});
  assert.deepEqual(w.moveRange({start: 2, end: 3}, 9.5, 10), {start: 9, end: 10});
  assert.deepEqual(w.clampView({start: -1, span: 0.001}, 5), {start: 0, span: 0.01});
  assert.deepEqual(w.trimToSelection(1, 2, 10), {start: 1, end: 8});
  assert.deepEqual(w.selectionToTrim({start: 1.01, end: 7.99}, 10, 0.04, 0.04), {trimStart: 1, trimEnd: 2});
  assert.deepEqual(w.selectionToTrim({start: 9.99, end: 10}, 10, 0.04, 0.04), {trimStart: 9.96, trimEnd: 0});
  const data = Float32Array.from([0, 0.5, -0.25, 1, -1, 0.2]), min = new Float32Array(3), max = new Float32Array(3);
  w.computeBucketPeaks(data, 2, 0, 3, min, max);
  assert.deepEqual([...min], [0, -0.25, -1].map(Math.fround));
  assert.deepEqual([...max], [0.5, 1, 0.2].map(Math.fround));
  const reduced = w.reducePeaks(min, max, 2);
  assert.deepEqual([...reduced.min], [-0.25, -1].map(Math.fround));
  assert.deepEqual([...reduced.max], [1, 0.2].map(Math.fround));
});

test('media transport wraps loops, stops one-shot ranges, steps frames at fractional fps and clamps seeks', () => {
  const m = load('utils/mediaTransport.ts');
  assert.deepEqual([m.clampSeek(-1, 10), m.clampSeek(12, 10), m.clampSeek(5, NaN), m.clampSeek(NaN, 10), m.clampSeek(7, Infinity)], [0, 10, 5, 0, 7]);
  assert.deepEqual([m.clampRate(0.1), m.clampRate(3), m.clampRate(NaN), m.clampRate(1.5)], [0.25, 2, 1, 1.5]);
  assert.deepEqual([m.clampVolume(1.5), m.clampVolume(-1)], [1, 0]);
  assert.equal(m.stepSecondsTime(9.5, 1, 10), 10);
  assert.equal(m.stepSecondsTime(0.4, -1, 10), 0);

  const state = (over) => ({loop: true, loopRange: {start: 2, end: 4}, stopAt: null, duration: 10, ...over});
  assert.deepEqual(m.transportTick(3.99, 4.01, state()), {type: 'wrap', to: 2});
  assert.deepEqual(m.transportTick(4.5, 4.6, state()), {type: 'none'}, 'a seek past the loop plays on');
  assert.deepEqual(m.transportTick(1, 1.02, state()), {type: 'none'});
  assert.deepEqual(m.transportTick(3.99, 4.01, state({stopAt: 4})), {type: 'wrap', to: 2}, 'looping ignores the one-shot stop');
  assert.deepEqual(m.transportTick(9.99, 10, state({loopRange: {start: 2, end: 20}})), {type: 'wrap', to: 2}, 'loop end clamps to duration');
  assert.deepEqual(m.transportTick(3.99, 4.02, state({loop: false, stopAt: 4})), {type: 'stop', at: 4});
  assert.deepEqual(m.transportTick(4.1, 4.2, state({loop: false, stopAt: 4})), {type: 'none'});
  assert.deepEqual(m.transportTick(3.99, 4.02, state({loopRange: null})), {type: 'none'}, 'whole-clip loop is left to the element');
  assert.equal(m.normalizeLoopRange({start: 5, end: 5}, 10), null);
  assert.deepEqual(m.normalizeLoopRange({start: -1, end: 3}, NaN), {start: 0, end: 3});

  const ntsc = 24000 / 1001;
  for (const frame of [0, 1, 999, 1000, 1001, 23975]) {
    assert.equal(m.frameAt(frame / ntsc, ntsc), frame, `start of frame ${frame}`);
    assert.equal(m.frameAt(m.frameSeekTime(frame, ntsc), ntsc), frame, `seek target of frame ${frame}`);
  }
  assert.equal(m.frameAt(m.stepFramesTime(m.frameSeekTime(10, ntsc), 1, ntsc, 10), ntsc), 11);
  assert.equal(m.frameAt(m.stepFramesTime(m.frameSeekTime(10, ntsc), -10, ntsc, 10), ntsc), 0);
  assert.equal(m.stepFramesTime(0.1, -5, ntsc, 10), m.frameSeekTime(0, ntsc));
  assert.equal(m.lastFrameIndex(10, ntsc), 239);
  assert.equal(m.lastFrameIndex(4, 25), 99);
  assert.equal(m.lastFrameIndex(0, 25), Infinity);
  const last = m.stepFramesTime(9.99, 10, ntsc, 10);
  assert.equal(m.frameAt(last, ntsc), 239);
  assert.ok(last <= 10);
  assert.equal(m.frameAt(m.stepFramesTime(0, 1, 25, 4), 25), 1);
  assert.equal(m.stepFramesTime(3, 1, 0, 10), 3);

  const key = (k, over = {}) => m.playerKeyAction({key: k, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, ...over}, 'audio');
  assert.deepEqual(key(' '), {type: 'togglePlay'});
  assert.deepEqual(key('ArrowRight', {shiftKey: true}), {type: 'step', unit: 'seconds', amount: 10});
  assert.equal(key('ArrowLeft', {ctrlKey: true}), null);
  assert.deepEqual([key('I'), key('o'), key('L'), key('+'), key('-'), key('Escape'), key('Home'), key('End'), key('x')],
    [{type: 'markIn'}, {type: 'markOut'}, {type: 'toggleLoop'}, {type: 'zoom', factor: 0.5}, {type: 'zoom', factor: 2},
      {type: 'clearSelection'}, {type: 'seekStart'}, {type: 'seekEnd'}, null]);
  const video = {key: 'ArrowLeft', shiftKey: true, ctrlKey: false, metaKey: false, altKey: false};
  assert.deepEqual(m.playerKeyAction(video, 'video', 24), {type: 'step', unit: 'frames', amount: -10});
  assert.deepEqual(m.playerKeyAction(video, 'video', null), {type: 'step', unit: 'seconds', amount: -10});
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'INPUT'}, 'ArrowLeft'), true);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'SELECT'}, ' '), true);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'BUTTON'}, ' '), true);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'BUTTON'}, 'ArrowLeft'), false);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'DIV', isContentEditable: true}, 'i'), true);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'DIV'}, ' '), false);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'AUDIO', controls: true}, ' '), true);
  assert.equal(m.isKeyTargetOwnedByControl({tagName: 'VIDEO', controls: false}, ' '), false);
});

test('transport timer guard targets the next loop end or one-shot stop at the playback rate', () => {
  const m = load('utils/mediaTransport.ts');
  const state = (over) => ({loop: false, loopRange: {start: 2, end: 4}, stopAt: null, duration: 10, ...over});
  assert.equal(m.transportGuardDelay(1, state(), 1), null, 'no loop and no stop: nothing to guard');
  assert.deepEqual(m.transportGuardDelay(3, state({stopAt: 4}), 1), {target: 4, ms: 1000});
  assert.deepEqual(m.transportGuardDelay(3, state({stopAt: 4}), 2), {target: 4, ms: 500});
  assert.deepEqual(m.transportGuardDelay(3, state({stopAt: 4}), 0.25), {target: 4, ms: 4000});
  assert.deepEqual(m.transportGuardDelay(3.5, state({loop: true, stopAt: 9}), 1), {target: 4, ms: 500}, 'looping guards the loop end');
  assert.deepEqual(m.transportGuardDelay(1, state({loop: true}), 1), {target: 4, ms: 3000}, 'playing into the loop from before it');
  assert.deepEqual(m.transportGuardDelay(9, state({loop: true, loopRange: {start: 2, end: 20}}), 1), {target: 10, ms: 1000});
  assert.equal(m.transportGuardDelay(4.5, state({loop: true}), 1), null, 'past the loop end plays on');
  assert.equal(m.transportGuardDelay(4, state({stopAt: 4}), 1), null);
  assert.equal(m.transportGuardDelay(3, state({loop: true, loopRange: null}), 1), null, 'whole-clip loop is native');
  assert.deepEqual(m.transportGuardDelay(3, state({stopAt: 4}), 0), {target: 4, ms: 1000});
});

test('player key scope stops navigation keys it does not handle and prevents only the ones it does', async () => {
  const m = load('utils/mediaTransport.ts');
  assert.deepEqual(['ArrowLeft', 'ArrowRight', 'Home', 'End', ' ', 'x', 'Escape', 'Tab'].map(k => m.mediaKeyDisposition(false, k)),
    ['contain', 'contain', 'contain', 'contain', 'contain', 'pass', 'pass', 'pass']);
  assert.equal(m.mediaKeyDisposition(true, 'i'), 'handled');
  assert.equal(m.MEDIA_PLAYER_ATTRIBUTE, 'data-media-player');

  const scope = load('components/media/MediaPlayerScope.tsx', {'@/utils/mediaTransport': m});
  const event = (key, over = {}) => {
    const e = {key, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, target: {tagName: 'DIV'}, defaultPrevented: false,
      prevented: 0, stopped: 0, ...over};
    e.preventDefault = () => { e.prevented++; e.defaultPrevented = true; };
    e.stopPropagation = () => { e.stopped++; };
    return e;
  };
  const seen = [];
  const handler = e => { seen.push(e.key); return e.key === 'i'; };
  const select = event('ArrowRight', {target: {tagName: 'SELECT'}});
  scope.dispatchMediaPlayerKey(select, [() => false]);
  assert.deepEqual([select.prevented, select.stopped], [0, 1], 'a select keeps its default but the gallery never sees the arrow');
  const handled = event('i');
  scope.dispatchMediaPlayerKey(handled, [handler, () => { throw new Error('first handler wins'); }]);
  assert.deepEqual([handled.prevented, handled.stopped], [1, 1]);
  const escape = event('Escape');
  scope.dispatchMediaPlayerKey(escape, [handler]);
  assert.deepEqual([escape.prevented, escape.stopped], [0, 0]);
  const prevented = event('Home', {defaultPrevented: true});
  scope.dispatchMediaPlayerKey(prevented, [handler]);
  assert.deepEqual([prevented.prevented, prevented.stopped], [0, 1]);
  assert.deepEqual(seen, ['i', 'Escape']);

  const calls = [];
  const transport = {duration: 10, fps: 24, loop: false, getTime: () => 5,
    toggle: () => calls.push('toggle'), seek: t => calls.push(['seek', t]), setLoop: v => calls.push(['loop', v])};
  assert.equal(scope.runTransportKeyAction({type: 'togglePlay'}, transport), true);
  assert.equal(scope.runTransportKeyAction({type: 'step', unit: 'seconds', amount: 10}, transport), true);
  assert.equal(scope.runTransportKeyAction({type: 'step', unit: 'frames', amount: 1}, transport), true);
  assert.equal(scope.runTransportKeyAction({type: 'toggleLoop'}, transport), true);
  assert.equal(scope.runTransportKeyAction({type: 'markIn'}, transport), false, 'selection keys need a timeline');
  assert.equal(scope.runTransportKeyAction({type: 'togglePlay'}, {...transport, duration: 0}), false);
  assert.deepEqual(calls, ['toggle', ['seek', 10], ['seek', 121.5 / 24], ['loop', true]]);

  const api = load('utils/api.ts', {axios: {default: {create: () => ({interceptors: {request: {use() {}}, response: {use() {}}}})}},
    './websocket': {}, './attentionSettings': {}, './trainingCapabilities': {}});
  const failure = data => Object.assign(new Error('Request failed with status code 400'), {response: {data}});
  assert.equal(await api.mediaRequestErrorMessage(failure({error: 'Video has no audio stream', detail: 'image_id=5'})),
    'Video has no audio stream: image_id=5', 'error first, detail appended');
  assert.equal(await api.mediaRequestErrorMessage(failure(new Blob([JSON.stringify({error: 'Invalid range', detail: null})]))), 'Invalid range');
  assert.equal(await api.mediaRequestErrorMessage(failure(new Blob(['not json']))), 'Request failed with status code 400');
  assert.equal(await api.mediaRequestErrorMessage(failure({detail: [{msg: 'value is not a valid float'}]})), 'Request failed with status code 400');
});

test('waveform view mapping, selection commits on release and I/O marks', () => {
  const w = load('utils/audioWaveform.ts');
  const view = {start: 0, span: 10};
  assert.equal(w.timeToX(5, view, 200), 100);
  assert.deepEqual([w.xToTime(100, view, 200, 10), w.xToTime(-5, view, 200, 10), w.xToTime(500, view, 200, 10)], [5, 0, 10]);
  assert.equal(w.xToTime(100, {start: 0, span: 0}, 200, 10), 0);
  assert.equal(w.followView({start: 0, span: 2}, 1, 10), null);
  assert.deepEqual(w.followView({start: 0, span: 2}, 5, 10), {start: 4.9, span: 2});
  assert.deepEqual(w.followView({start: 0, span: 2}, 9.99, 10), {start: 8, span: 2});
  const zoomed = w.zoomToRange({start: 1, end: 2}, 10);
  assert.ok(Math.abs(zoomed.start - 0.95) < 1e-9 && Math.abs(zoomed.span - 1.1) < 1e-9);
  assert.deepEqual(w.zoomView({start: 0, span: 10}, 10, 0.5, 5, 0.5), {start: 2.5, span: 5});
  assert.deepEqual(w.peakRequestForView(view, 20000.4, 'split', 8192), {start: 0, end: 10, buckets: 8192, channels: 'split'});
  assert.deepEqual(w.peakRequestForView({start: 1.0000004, span: 2}, 300, 'merged'), {start: 1, end: 3, buckets: 300, channels: 'merged'});
  assert.equal(w.peakRequestForView({start: 0, span: 0}, 300, 'split'), null);

  const drag = (kind, over = {}) => ({kind, originX: 0, originTime: 2, moved: true, fromHandle: false, base: {start: 2, end: 3}, ...over});
  assert.deepEqual(w.resolveDragEnd(drag('create', {moved: false}), 4.567, 10, 0.1, 0), {kind: 'seek', time: 4.567}, 'a click seeks unsnapped');
  assert.deepEqual(w.resolveDragEnd(drag('move', {moved: false}), 2.5, 10, 0.1, 0), {kind: 'seek', time: 2.5});
  assert.deepEqual(w.resolveDragEnd(drag('cursor'), 7.25, 10, 0.1, 0), {kind: 'seek', time: 7.25});
  assert.deepEqual(w.resolveDragEnd(drag('start', {moved: false, fromHandle: true}), 5, 10, 0.1, 0), {kind: 'none'}, 'a handle click commits nothing');
  assert.deepEqual(w.resolveDragEnd(drag('point', {moved: false, fromHandle: true}), 5, 10, 0.1, 0), {kind: 'none'});
  assert.deepEqual(w.resolveDragEnd(drag('point', {moved: false}), 4.567, 10, 0.1, 0), {kind: 'point', time: 4.6});
  assert.deepEqual(w.resolveDragEnd(drag('create'), 2.03, 10, 0.1, 0.5), {kind: 'range', range: {start: 2, end: 2.5}, focus: 'end'});
  assert.deepEqual(w.resolveDragEnd(drag('move', {originTime: 2.5}), 9.9, 10, 0, 0), {kind: 'range', range: {start: 9, end: 10}, focus: null});
  assert.deepEqual(w.resolveDragEnd(drag('end'), 1, 10, 0, 0.25), {kind: 'range', range: {start: 2, end: 2.25}, focus: null});
  assert.deepEqual(w.rangeForDrag(drag('create'), 1.5, 10, 0, 0.5, false), {start: 1.5, end: 2}, 'drafts are not widened');
  assert.deepEqual(w.markRangeEdge(null, 'start', 3, 10, 0), {start: 3, end: 10});
  assert.deepEqual(w.markRangeEdge({start: 2, end: 5}, 'start', 6, 10, 0), {start: 6, end: 10});
  assert.deepEqual(w.markRangeEdge({start: 2, end: 5}, 'start', 1, 10, 0), {start: 1, end: 5});
  assert.deepEqual(w.markRangeEdge({start: 2, end: 5}, 'end', 4, 10, 0), {start: 2, end: 4});
  assert.deepEqual(w.markRangeEdge({start: 2, end: 5}, 'end', 1, 10, 0), {start: 0, end: 1});
  assert.deepEqual(w.markRangeEdge({start: 2, end: 5}, 'end', 2.1, 10, 0.5), {start: 2, end: 2.5});
  assert.deepEqual([w.nudgeTime(1, 1, false, 0.04, 0.01), w.nudgeTime(1, -1, true, 0.04, 0.01), w.nudgeTime(1, 1, false, 0, 0.01)], [1.04, 0.6, 1.01]);

  const data = Float32Array.from({length: 256}, (_, i) => Math.sin(i * 0.37) * (i % 7) / 7);
  const base = {bucket: 4, min: [new Float32Array(64)], max: [new Float32Array(64)]};
  w.computeBucketPeaks(data, 4, 0, 64, base.min[0], base.max[0]);
  const levels = w.reducePeakLevels(base, 4);
  assert.deepEqual(levels.map(l => [l.bucket, l.min[0].length]), [[4, 64], [16, 16]]);
  const exact = (a, b) => [Math.min(...data.slice(a, b)), Math.max(...data.slice(a, b))];
  assert.deepEqual(w.peakForSamples([data], levels, [0], 10, 13), exact(10, 13), 'spans below the base bucket read samples');
  assert.deepEqual(w.peakForSamples([data], levels, [0], 32, 96), exact(32, 96));
  assert.deepEqual(w.peakForSamples([data], levels, [0], 64, 72), exact(64, 72));
  assert.equal(w.peakForSamples([data], levels, [0], 300, 310), null);
});

test('client peaks source serves pyramid columns, raw samples and lane merges from one decode', async () => {
  const p = load('components/media/peaksSource.ts', {'../../utils/api': {getAudioPeaks() { throw new Error('client source must not fetch'); }}});
  const sr = 48000, n = 48000;
  const chans = [Float32Array.from({length: n}, (_, i) => Math.sin(i / 50) * 0.8), Float32Array.from({length: n}, (_, i) => Math.cos(i / 31) * 0.3)];
  let decodes = 0;
  const decode = async bytes => {
    decodes++;
    assert.ok(bytes instanceof ArrayBuffer);
    return {numberOfChannels: 2, sampleRate: sr, duration: n / sr, getChannelData: c => chans[c]};
  };
  const src = p.clientPeaksSource(new Blob([new Uint8Array(8)]), {decode});
  assert.equal(src.peek({start: 0, end: 1, buckets: 10, channels: 'split'}), null, 'nothing before load');
  const [meta, again] = await Promise.all([src.load(), src.load()]);
  assert.deepEqual(meta, {duration: 1, sampleRate: sr, channels: 2});
  assert.equal(again, meta);
  assert.equal(decodes, 1);

  const range = (c, a, b) => {
    let lo = Infinity, hi = -Infinity;
    for (const ch of c) for (let i = a; i < b; i++) { lo = Math.min(lo, ch[i]); hi = Math.max(hi, ch[i]); }
    return [Math.fround(lo), Math.fround(hi)];
  };
  const split = src.peek({start: 0, end: 1, buckets: 75, channels: 'split'});
  assert.equal(split.kind, 'peaks');
  assert.equal(split.min.length, 2);
  for (const b of [0, 17, 74]) for (const c of [0, 1]) {
    assert.deepEqual([split.min[c][b], split.max[c][b]], range([chans[c]], b * 640, (b + 1) * 640), `lane ${c} bucket ${b}`);
  }
  assert.equal(src.peek({start: 0, end: 1, buckets: 75, channels: 'split'}), split, 'cached');
  const merged = src.peek({start: 0, end: 1, buckets: 75, channels: 'merged'});
  assert.equal(merged.min.length, 1);
  assert.deepEqual([merged.min[0][3], merged.max[0][3]], range(chans, 1920, 2560));
  assert.equal(await src.request({start: 0, end: 1, buckets: 75, channels: 'merged'}), merged);
  const past = src.peek({start: 0.5, end: 1.5, buckets: 10, channels: 'split'});
  assert.ok(Number.isFinite(past.min[0][4]) && Number.isNaN(past.min[0][5]), 'columns past the clip stay empty');

  const deep = src.peek({start: 0.5, end: 0.501, buckets: 200, channels: 'merged'});
  assert.equal(deep.kind, 'samples');
  assert.equal(deep.start, 23999 / sr);
  for (const k of [0, 5, 40]) assert.equal(deep.data[0][k], Math.fround((chans[0][23999 + k] + chans[1][23999 + k]) / 2));
  assert.equal(src.overview('split'), null);
  src.dispose();
  assert.equal(src.peek({start: 0, end: 1, buckets: 20, channels: 'split'}), null);

  const broken = p.clientPeaksSource(new Blob([new Uint8Array(4)]), {decode: async () => { throw new Error('Unable to decode audio data'); }});
  await assert.rejects(broken.load(), /Unable to decode/);
});

test('server peaks source debounces views, coalesces repeats, aborts superseded requests and caches in an LRU', async () => {
  const {fakeTimeouts} = require('./test-hook-harness.cjs');
  const p = load('components/media/peaksSource.ts', {'../../utils/api': {getAudioPeaks() { throw new Error('use the injected fetcher'); }}});
  const lru = p.createLruCache(2);
  lru.set('a', 1); lru.set('b', 2); lru.get('a'); lru.set('c', 3);
  assert.deepEqual(lru.keys(), ['a', 'c']);

  const timers = fakeTimeouts();
  try {
    const calls = [];
    let mode = 'ok';
    const respond = q => ({sample_rate: 44100, channels: 2, duration: 10, start: q.start ?? 0, end: q.end ?? 10, buckets: q.buckets,
      peaks: [Array.from({length: q.buckets}, () => [-0.5, 0.5]), Array.from({length: q.buckets}, (_, b) => b === 1 ? null : [-0.75, 0.25])]});
    const fetchPeaks = (id, q, signal) => {
      calls.push({id, q, signal});
      if (mode === 'hold') {
        return new Promise((_, reject) => signal.addEventListener('abort', () => reject(Object.assign(new Error('canceled'), {name: 'CanceledError'}))));
      }
      if (mode === 'fail') return Promise.reject(new Error('Request failed with status code 404'));
      return Promise.resolve(respond(q));
    };
    const src = p.serverPeaksSource(7, {fetchPeaks, debounceMs: 50, cacheSize: 2, maxBuckets: 4096, overviewBuckets: 1024});
    assert.deepEqual(await src.load(), {duration: 10, sampleRate: 44100, channels: 2});
    assert.deepEqual(calls[0], {id: 7, q: {start: 0, buckets: 1024, channels: 'split'}, signal: calls[0].signal});
    assert.equal(src.overview('split').min.length, 2);
    const mergedOverview = src.overview('merged');
    assert.deepEqual([mergedOverview.min.length, mergedOverview.min[0][0], mergedOverview.max[0][0]], [1, -0.75, 0.5]);
    assert.ok(Number.isNaN(src.overview('split').min[1][1]), 'a null pair stays an empty column');

    const a = {start: 0, end: 5, buckets: 100, channels: 'split'};
    const b = {start: 1, end: 6, buckets: 100, channels: 'split'};
    const firstA = src.request(a);
    assert.equal(src.request(a), firstA, 'an identical pending view shares one promise');
    assert.equal(calls.length, 1, 'debounced');
    const pendingB = src.request(b);
    assert.equal(await firstA, null, 'superseded before it was sent');
    await timers.flush();
    const blockB = await pendingB;
    assert.equal(calls.length, 2);
    assert.deepEqual(calls[1].q, {start: 1, end: 6, buckets: 100, channels: 'split'});
    assert.equal(src.peek(b), blockB);
    assert.equal(await src.request(b), blockB);
    assert.equal(calls.length, 2, 'cache hits do not fetch');

    mode = 'hold';
    const c = {start: 2, end: 7, buckets: 20000, channels: 'merged'};
    const pendingC = src.request(c);
    await timers.flush();
    assert.equal(calls[2].q.buckets, 4096, 'buckets are capped at the injected limit');
    mode = 'ok';
    const d = {start: 3, end: 8, buckets: 100, channels: 'split'};
    const pendingD = src.request(d);
    assert.equal(calls[2].signal.aborted, true, 'a new view aborts the in-flight one');
    assert.equal(await pendingC, null);
    await timers.flush();
    const blockD = await pendingD;
    assert.equal(blockD.start, 3);

    assert.equal(src.peek(b), blockB);
    const e = {start: 4, end: 9, buckets: 100, channels: 'split'};
    const pendingE = src.request(e);
    await timers.flush();
    await pendingE;
    assert.equal(src.peek(d), null, 'least recently used view evicted');
    assert.equal(src.peek(b), blockB);

    mode = 'fail';
    const failing = src.request({start: 5, end: 9, buckets: 100, channels: 'split'});
    await timers.flush();
    await assert.rejects(failing, /404/);

    mode = 'ok';
    const late = src.request({start: 6, end: 9, buckets: 100, channels: 'split'});
    src.dispose();
    assert.equal(await late, null);
    assert.equal(await src.request(a), null, 'disposed sources do not fetch');
    await timers.flush();
    assert.equal(calls.length, 6);
  } finally {
    timers.restore();
  }
});

test('analysis display maps the spectrogram query to its axis, loudness to the lane and nulls to a dash', () => {
  const d = load('utils/audioAnalysisDisplay.ts');
  assert.deepEqual([d.formatLevel(null, 'LUFS'), d.formatLevel(-Infinity, 'dBTP'), d.formatLevel(-14.04, 'LUFS')], ['—', '—', '-14.0 LUFS']);
  assert.deepEqual([d.formatHz(440), d.formatHz(2000), d.formatHz(2500)], ['440 Hz', '2 kHz', '2.5 kHz']);
  assert.deepEqual([d.channelLabel(0, 2), d.channelLabel(1, 2), d.channelLabel(0, 1), d.channelLabel(2, 6)], ['L', 'R', 'Mono', 'Ch 3']);
  assert.deepEqual(d.frequencyBounds(0, 24000, 'log'), {min: 1, max: 24000}, 'log axes need a positive lower edge');
  assert.equal(d.frequencyToY(20, 20, 20000, 'log', 100), 100);
  assert.equal(d.frequencyToY(20000, 20, 20000, 'log', 100), 0);
  assert.ok(Math.abs(d.frequencyToY(632.4555, 20, 20000, 'log', 100) - 50) < 1e-3, 'geometric mean sits mid-lane');
  assert.equal(d.frequencyToY(6000, 0, 24000, 'linear', 100), 75);
  const ticks = d.frequencyAxisTicks(20, 24000, 'log', 96);
  assert.deepEqual(ticks.map(t => t.hz), [20, 100, 500, 2000, 10000]);
  assert.ok(ticks.every((t, i) => i === 0 || ticks[i - 1].y - t.y >= 14));
  assert.deepEqual(d.frequencyAxisTicks(0, 24000, 'linear', 100).map(t => t.hz), [0, 5000, 10000, 15000, 20000]);
  assert.deepEqual([d.levelToY(0, -60, 0, 60), d.levelToY(-30, -60, 0, 60), d.levelToY(-90, -60, 0, 60), d.levelToY(3, -60, 0, 60)], [0, 30, 60, 0]);
  const defaults = {start: 0, end: null, buckets: 1024, channels: 'split', spectrogram_width: 1024, spectrogram_height: 256,
    spectrogram_scale: 'log', spectrogram_min_freq: 20, spectrogram_max_freq: null};
  const limits = {max_spectrogram_width: 3000, max_spectrogram_height: 200};
  const lane = {width: 640, height: 96, dpr: 2};
  const full = d.planSpectrogramRequest({start: 0, span: 30}, 30, lane, defaults, limits, 24000);
  assert.deepEqual(full, {query: {start: 0, end: undefined, width: 1024, height: 256, scale: 'log', min_freq: 20, max_freq: undefined},
    start: 0, end: 30, axis: {scale: 'log', minFreq: 20, maxFreq: 24000}, fullSpan: true}, 'the fitted view asks for the persisted default rendering');
  assert.equal(d.planSpectrogramRequest({start: 1e-9, span: 30 - 2e-9}, 30, lane, defaults, limits, 24000).fullSpan, true);
  const zoomed = d.planSpectrogramRequest({start: 2.0000004, span: 4}, 30, lane, defaults, limits, 24000);
  assert.deepEqual(zoomed, {query: {start: 2, end: 6, width: 1280, height: 192, scale: 'log', min_freq: 20, max_freq: undefined},
    start: 2, end: 6, axis: {scale: 'log', minFreq: 20, maxFreq: 24000}, fullSpan: false});
  const wide = d.planSpectrogramRequest({start: 0, span: 29}, 30, {width: 2000, height: 150, dpr: 2}, {...defaults, spectrogram_max_freq: 16000,
    spectrogram_scale: 'linear', spectrogram_min_freq: 0}, limits, 24000);
  assert.deepEqual([wide.query.width, wide.query.height, wide.query.max_freq, wide.axis], [3000, 200, 16000, {scale: 'linear', minFreq: 0, maxFreq: 16000}]);
  assert.equal(d.planSpectrogramRequest({start: 0, span: 30}, 0, lane, defaults, limits, 24000).fullSpan, false, 'unknown duration is never full span');
  assert.equal(d.planSpectrogramRequest({start: 0, span: 0}, 30, lane, defaults, limits, 24000), null);
  assert.equal(d.shortTermBlockTime(30, 0.1), 3);
  assert.deepEqual(d.shortTermIndexRange(2, 1, 0.1, 100), [19, 31]);
  assert.deepEqual(d.shortTermIndexRange(0, 100, 0.1, 50), [0, 49]);
  assert.deepEqual(d.shortTermIndexRange(0, 1, 0, 50), [0, -1]);
});

test('AudioWaveformEditor keeps its exported props', () => {
  const file = path.resolve(sourceRoot, 'components/common/AudioWaveformEditor.tsx');
  const sf = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.ES2020, true, ts.ScriptKind.TSX);
  const props = sf.statements.find(s => ts.isInterfaceDeclaration(s) && s.name.text === 'AudioWaveformEditorProps');
  assert.deepEqual(props.members.map(m => `${m.name.text}${m.questionToken ? '?' : ''}`), ['src', 'selectionMode?', 'selection?',
    'onSelectionChange?', 'point?', 'onPointChange?', 'selectionLabel?', 'snapSeconds?', 'minLength?', 'onDurationChange?', 'height?',
    'disabled?', 'regions?', 'channelMode?', 'className?']);
});

test('external generations: exact attribution, per-panel selection and result mapping', () => {
  const x = load('utils/externalGenerations.ts');
  const own = new Set(['item-1']);
  assert.equal(x.attributeGeneration(undefined, own), 'unattributed');
  assert.equal(x.attributeGeneration({clientRequestId: 'item-1'}, own), 'own');
  assert.equal(x.attributeGeneration({clientRequestId: 'other-tab'}, own), 'external');
  assert.equal(x.attributeGeneration({clientRequestId: null}, own), 'external');
  const origin = (generationId, generationType, clientRequestId = null, serverId = 'S') => ({serverId, generationId, generationType, clientRequestId});
  assert.equal(x.progressBelongsToItem(undefined, 'item-1'), true);
  assert.equal(x.progressBelongsToItem(origin(1, 'txt2img', 'item-1'), 'item-1'), true);
  assert.equal(x.progressBelongsToItem(origin(2, 'txt2img', 'item-2'), 'item-1'), false);
  assert.equal(x.progressBelongsToItem(origin(3, 'txt2img'), undefined), false);

  const routes = fs.readFileSync(path.resolve(__dirname, '../../backend/api/routes.py'), 'utf8');
  const backendTypes = [...routes.matchAll(/start_generation\("([a-z0-9_]+)"\)/g)].map(match => match[1]);
  assert.ok(backendTypes.length >= 14);
  for (const type of [...backendTypes, 'iris_depth', 'iris_restoration']) assert.ok(x.backendGenerationPanel(type), type);
  assert.deepEqual(['txt2vid', 'txt2aud', 'aud2aud', 'outpaint_aud', 'outpaint_vid', 'inpaint_vid', 'img2txt', 'iris_depth']
    .map(x.backendGenerationPanel), ['txt2img', 'txt2img', 'img2img', 'outpaint', 'outpaint', 'inpaint', 'img2txt', 'iris_downstream']);
  assert.equal(x.backendGenerationPanel('studio_render'), null);

  let list = x.startExternalGeneration([], origin(10, 'txt2img'), 1);
  list = x.startExternalGeneration(list, origin(11, 'txt2img', 'other-tab'), 2);
  list = x.startExternalGeneration(list, origin(12, 'outpaint_vid'), 3);
  assert.equal(x.selectExternalGeneration(list, 'txt2img').generationId, 10);
  list = x.applyExternalProgress(list, origin(11, 'txt2img', 'other-tab'), {step: 3, totalSteps: 8, message: 'Step 3/8', previewImage: 'b64'}, 4);
  list = x.applyExternalProgress(list, origin(11, 'txt2img', 'other-tab'), {step: 4, totalSteps: 8, message: 'Step 4/8'}, 5);
  const shown = x.selectExternalGeneration(list, 'txt2img');
  assert.deepEqual([shown.generationId, shown.step, shown.previewImage], [11, 4, 'b64']);
  assert.equal(list.find(entry => entry.generationId === 10).step, null);
  assert.equal(x.selectExternalGeneration(list, 'outpaint').generationId, 12);
  assert.equal(x.selectExternalGeneration(list, 'img2img'), null);
  list = x.finishExternalGeneration(list, origin(11, 'txt2img'));
  assert.equal(x.selectExternalGeneration(list, 'txt2img').generationId, 10);

  const status = [
    {server_id: 'S', generation_id: 20, generation_type: 'inpaint', client_request_id: 'item-1', started_at: '', current_step: 2, total_steps: 9, phase: 'Step 2/9'},
    {server_id: 'S', generation_id: 21, generation_type: 'img2img', client_request_id: null, started_at: '', current_step: 5, total_steps: 9, phase: 'Step 5/9'},
  ];
  const previous = [{...list[0], generationId: 21, generationType: 'img2img', panel: 'img2img', previewImage: 'kept', startedAt: 1},
    {...list[0], generationId: 30, startedAt: 2}, {...list[0], generationId: 31, startedAt: 8}];
  const resynced = x.externalGenerationsFromStatus(status, own, previous, 5);
  assert.deepEqual(resynced.map(entry => [entry.generationId, entry.panel, entry.step, entry.previewImage]),
    [[21, 'img2img', 5, 'kept'], [31, 'txt2img', null, undefined]]);
  assert.equal(x.externalGenerationsFromStatus(status, own, [], 5)[0].startedAt, 5);
  assert.deepEqual(x.externalGenerationsFromStatus([], own, x.externalGenerationsFromStatus(status, own, [], 5), 6), []);

  assert.equal(x.generationKey({serverId: 'S', generationId: 4}), 'S:4');
  assert.deepEqual([x.serverChanged(null, 'S'), x.serverChanged('S', 'S'), x.serverChanged('S', null), x.serverChanged('S', 'T')],
    [true, false, false, true]);
  assert.deepEqual(x.externalForServer([{serverId: 'S'}, {serverId: 'T'}], 'T'), [{serverId: 'T'}]);

  const display = {key: 'S:1', revision: 3};
  assert.deepEqual([x.externalDisplayAction(null, null, 3), x.externalDisplayAction(null, 'S:1', 3),
    x.externalDisplayAction(display, 'S:1', 3), x.externalDisplayAction(display, null, 3), x.externalDisplayAction(display, null, 4),
    x.externalDisplayAction(display, 'S:2', 3), x.externalDisplayAction(display, 'S:2', 4)],
    ['none', 'start', 'none', 'restore', 'end', 'continue', 'start']);
  assert.deepEqual([x.externalDisplayAction(null, 'S:1', 3, {wasOwn: true, revision: 3}),
    x.externalDisplayAction(null, 'S:1', 4, {wasOwn: false, revision: 3}),
    x.externalDisplayAction(display, 'S:2', 4, {wasOwn: false, revision: 3}),
    x.externalDisplayAction(display, 'S:2', 4, {wasOwn: false, revision: 4})], ['adopt', 'adopt', 'adopt', 'start']);
  const fields = {image: 'old.png', warnings: ['w']};
  const restore = x.clearForExternal([[fields.image, v => { fields.image = v; }, null], [fields.warnings, v => { fields.warnings = v; }, []]]);
  assert.deepEqual(fields, {image: null, warnings: []});
  restore();
  assert.deepEqual(fields, {image: 'old.png', warnings: ['w']});

  const completed = (media_kind, result) => ({media_kind, result});
  assert.equal(x.externalMediaResult(completed('text', {}), null), null);
  assert.equal(x.externalMediaResult(completed('image', {latent_id: 'l', seed: 1}), null), null);
  assert.deepEqual(x.externalMediaResult(completed('image', {filename: 'a.png', seed: 3}), null),
    {kind: 'image', url: '/outputs/a.png', info: {}, seed: 3, ancestralSeed: null, params: {seed: 3}, ephemeral: true, galleryId: null});
  const video = x.externalMediaResult(completed('video', {image_id: 4}), {filename: 'v.mkv', preview_filename: 'v.mp4', is_video: true,
    num_frames: '97', fps: '24', duration: '4.04', seed: 9, prompt: 'p', parameters: {steps: 8}});
  assert.deepEqual([video.kind, video.url, video.playbackUrl, video.info, video.params.steps, video.params.seed, video.ephemeral],
    ['video', '/outputs/v.mkv', '/outputs/v.mp4', {num_frames: 97, fps: 24, duration: 4.04}, 8, 9, false]);
  const audio = x.externalMediaResult(completed('audio', {image_id: 5}), {filename: 's.flac', is_audio: true, duration: '30', sample_rate: '48000'});
  assert.deepEqual([audio.kind, audio.playbackUrl, audio.info], ['audio', undefined, {duration: 30, sample_rate: 48000}]);
});

test('a panel restores its result when the external generation it showed ends without one', () => {
  const {hookHarness}=require('./test-hook-harness.cjs'),calls=[];
  const setter=name=>value=>calls.push([name,value]);
  const h=hookHarness(react=>load('hooks/useGenerationPanelProgress.ts',{react,
    '@/contexts/GenerationQueueContext':{queueItemBelongsToPanel:(item,panel)=>item!==null&&item.panel===panel},
    '@/utils/externalGenerations':load('utils/externalGenerations.ts')}).useGenerationPanelProgress);
  const entry={serverId:'S',generationId:1,generationType:'txt2img',panel:'txt2img',startedAt:1,step:2,totalSteps:8,
    message:'Step 2/8',previewImage:'b64'};
  const render=(externalGenerations,completedRevision)=>h.render({panel:'txt2img',currentItem:null,progressSnapshot:null,
    reportSubProgress(){},onItemStart(){},externalGenerations,completedRevision,setExternalActive:setter('active'),
    onExternalStart:()=>{calls.push(['start']);return ()=>calls.push(['restore']);},
    setIsGenerating(){},setProgress:setter('progress'),setTotalSteps(){},setProgressMessage(){},setPreviewImage:setter('preview')});
  try {
    render([entry],3);
    assert.deepEqual(calls.filter(([name])=>['start','restore','preview'].includes(name)),[['start'],['preview',null],['preview','b64']]);
    calls.length=0;render([],3);
    assert.deepEqual(calls,[['active',false],['restore'],['preview',null]]);
    calls.length=0;render([entry],3);render([],4);
    assert.equal(calls.some(([name])=>name==='restore'),false);
  } finally {h.unmount();}
});

test('a result published in the same commit survives an external generation that then ends without one', () => {
  const {hookHarness}=require('./test-hook-harness.cjs'),ext=load('utils/externalGenerations.ts');
  const scenario=()=>{
    const h=hookHarness(react=>load('hooks/useGenerationPanelProgress.ts',{react,
      '@/contexts/GenerationQueueContext':{queueItemBelongsToPanel:(item,panel)=>item!==null&&item.panel===panel},
      '@/utils/externalGenerations':ext}).useGenerationPanelProgress);
    const panel={result:'old',applied:undefined};
    // One commit: the hook effect sees render-time state, then the panel applies a newly published result.
    const commit=(currentItem,externalGenerations,revision,published)=>{
      const renderValue=panel.result;
      h.render({panel:'txt2img',currentItem,progressSnapshot:null,reportSubProgress(){},
        onItemStart(){panel.result=null;},externalGenerations,completedRevision:revision,setExternalActive(){},
        onExternalStart:()=>ext.clearForExternal([[renderValue,value=>{panel.result=value;},null]]),
        setIsGenerating(){},setProgress(){},setTotalSteps(){},setProgressMessage(){},setPreviewImage(){}});
      if(!currentItem&&revision!==panel.applied){panel.applied=revision;if(published)panel.result=published;}
    };
    return {h,panel,commit};
  };
  const entry=(generationId,step)=>({serverId:'S',generationId,generationType:'txt2img',panel:'txt2img',startedAt:generationId,
    step,totalSteps:8,message:''});

  let {h,panel,commit}=scenario();
  try {
    commit(null,[],1);
    commit({id:'own',panel:'txt2img',type:'txt2img',params:{}},[entry(1,null)],1);
    commit(null,[entry(1,null)],2,'own-result.png');
    assert.equal(panel.result,'own-result.png');
    commit(null,[],2);
    assert.equal(panel.result,'own-result.png');
  } finally {h.unmount();}

  ({h,panel,commit}=scenario());
  try {
    commit(null,[],1);
    commit(null,[entry(1,3),entry(2,null)],1);
    assert.equal(panel.result,null);
    commit(null,[entry(2,null)],2,'a-result.png');
    assert.equal(panel.result,'a-result.png');
    commit(null,[],2);
    assert.equal(panel.result,'a-result.png');
  } finally {h.unmount();}
});

const noIdb = {openDB: () => Promise.reject(new Error('no IndexedDB in node'))};
const loadSendTargets = () => load('utils/mediaSendTargets.ts');
const loadTransfer = (react = {useEffect() {}, useRef: v => ({current: v})}) => load('utils/mediaTransfer.ts', {react, idb: noIdb});

test('gallery media kind, numeric metadata and source architecture come from the row fields', () => {
  const s = loadSendTargets();
  const kinds = [['a.png', 'txt2img'], ['x.mkv', 'img2img'], ['r.png', 'studio_render'], ['o.png', 'outpaint_vid'],
    ['i.png', 'inpaint_vid'], ['f.png', 'ref2vid'], ['a.bin', 'repaint'], ['b.bin', 'outpaint_aud'], ['c.bin', 'aud2aud'], ['s.m4a', 'txt2img']]
    .map(([filename, generation_type]) => s.galleryMediaKind({filename, generation_type}));
  assert.deepEqual(kinds, ['image', 'video', 'video', 'video', 'video', 'video', 'audio', 'audio', 'audio', 'audio']);
  assert.equal(s.galleryMediaKind({filename: 'a.png', generation_type: 'txt2img', parameters: {is_audio: true}}), 'audio');
  assert.equal(s.galleryMediaNumber({duration: '12.5'}, 'duration'), 12.5);
  assert.equal(s.galleryMediaNumber({fps: '', parameters: {fps: 24}}, 'fps'), 24);
  assert.equal(s.galleryMediaNumber({sample_rate: 'n/a', parameters: {}}, 'sample_rate'), null);
  assert.equal(s.galleryMediaNumber({num_frames: 121}, 'num_frames'), 121);
  assert.equal(s.audioSourceArchitecture({ace_music_plan: '<think>bpm: 120</think>', inference_steps: 8}), 'ace_music');
  assert.equal(s.audioSourceArchitecture({music3_repaint_mode: 'rerender'}), 'minimax_music3');
  assert.equal(s.audioSourceArchitecture({flow_guidance_scale: 1.5, num_inference_steps: 10}), 'minimax_music3');
  assert.equal(s.audioSourceArchitecture({appended_num_frames: 40}), 'minimax_music3');
  assert.equal(s.audioSourceArchitecture({flow_guidance_scale: 1.5, inference_steps: 8}), 'acestep');
  assert.equal(s.audioSourceArchitecture({yue2_cot: 'plan'}), 'yue2');
  assert.equal(s.audioSourceArchitecture({flow_guidance_scale: null, music3_repaint_mode: null}), null);
  assert.equal(s.audioSourceArchitecture(null), null);

  assert.deepEqual(s.txt2imgAudioParams({audio_duration: 60, inference_steps: 8, guidance_scale: 1, shift: 3, vocal_language: 'ja', lyrics: 'x'}),
    {audio_duration: 60, inference_steps: 8, shift: 3, vocal_language: 'ja', audio_defaults_arch: 'acestep'});
  assert.deepEqual(s.txt2imgAudioParams({audio_duration: 90, num_inference_steps: 12, flow_guidance_scale: 1.7}),
    {audio_duration: 90, music3_num_inference_steps: 12, flow_guidance_scale: 1.7, audio_defaults_arch: 'minimax_music3'});
  assert.deepEqual(s.txt2imgAudioParams({ace_music_plan: 'p'}), {}, 'ACE Music keeps its own restore');
});

test('audio send targets offer sidecar edits only for their own songs and name a differing loaded model', () => {
  const s = loadSendTargets();
  const ids = (params, type) => s.audioSendTargets({parameters: params}, type ? {type} : null).map(t => t.id);
  const common = ['aud2aud_cover', 'aud2aud_repaint', 'outpaint_whole', 'outpaint_range', 'txt2img', 'studio_whole', 'studio_range'];
  assert.deepEqual(ids({inference_steps: 8}, 'acestep'), common);
  assert.deepEqual(ids({yue2_cot: 'x'}, 'yue2'), common);
  assert.deepEqual(ids({}, null), common);
  assert.deepEqual(ids({flow_guidance_scale: 2}, 'minimax_music3'),
    ['aud2aud_cover', 'aud2aud_repaint', 'music3_rerender', 'music3_regenerate', 'outpaint_whole', 'outpaint_range', 'music3_extend',
      'txt2img', 'studio_whole', 'studio_range']);
  assert.deepEqual(ids({ace_music_plan: 'p'}, 'ace_music'),
    ['aud2aud_cover', 'aud2aud_repaint', 'ace_music_rerender', 'ace_music_retake', 'ace_music_rearrange', 'outpaint_whole', 'outpaint_range', 'ace_music_extend',
      'ace_music_extend_point', 'ace_music_prepend', 'txt2img', 'studio_whole', 'studio_range']);

  const targets = s.audioSendTargets({parameters: {music3_repaint_mode: 'regenerate'}}, {type: 'acestep'});
  const byId = Object.fromEntries(targets.map(t => [t.id, t]));
  assert.equal(byId.music3_rerender.loadedMatches, false);
  assert.equal(byId.music3_rerender.note, 'Runs on MiniMax Music 3; the loaded model is ACE-Step 1.5.');
  assert.equal(byId.aud2aud_cover.loadedMatches, true);
  assert.equal(byId.aud2aud_cover.note, null);
  for (const id of ['txt2img', 'studio_whole', 'studio_range']) assert.deepEqual([byId[id].loadedMatches, byId[id].note], [true, null]);
  const none = s.audioSendTargets({parameters: {ace_music_plan: 'p'}}, null).find(t => t.id === 'ace_music_retake');
  assert.equal(none.note, 'Runs on ACE Music V1 Flash; the loaded model is none.');
  for (const t of targets) assert.equal(t.scope, {aud2aud_cover: 'whole', aud2aud_repaint: 'range', music3_rerender: 'range',
    music3_regenerate: 'point', outpaint_whole: 'whole', outpaint_range: 'range', music3_extend: 'whole', txt2img: 'whole',
    studio_whole: 'whole', studio_range: 'range'}[t.id], t.id);
});

test('every audio send keeps the full gallery file and snaps to the receiving panel rule', () => {
  const s = loadSendTargets();
  const item = {galleryId: 7, url: '/outputs/song.flac', duration: 30, prompt: 'city pop', parameters: {lyrics: '[verse]\nla la'}};
  const send = (id, selection, over = {}) => {
    const target = s.audioSendTargets({parameters: {}}, null).concat(
      s.audioSendTargets({parameters: {flow_guidance_scale: 1}}, null), s.audioSendTargets({parameters: {ace_music_plan: 'p'}}, null))
      .find(t => t.id === id);
    return s.buildAudioSend(target, selection, {...item, ...over});
  };
  const plan = (...args) => { const r = send(...args); assert.equal(r.ok, true, r.reason); return r.plan; };
  const range = (start, end) => ({range: {start, end}, point: null});
  const point = p => ({range: null, point: p});
  const onGrid = (v, step) => Math.abs(v / step - Math.round(v / step)) < 1e-6;

  const ids = ['aud2aud_cover', 'aud2aud_repaint', 'music3_rerender', 'music3_regenerate', 'ace_music_rerender', 'ace_music_retake',
    'ace_music_rearrange', 'outpaint_whole', 'outpaint_range', 'music3_extend', 'ace_music_extend', 'ace_music_extend_point', 'ace_music_prepend',
    'txt2img', 'studio_whole',
    'studio_range'];
  for (const id of ids) {
    const selection = {range: {start: 4.013, end: 9.987}, point: 12.345};
    const p = plan(id, selection);
    assert.equal(p.url, '/outputs/song.flac', `${id} sends the unmodified file`);
    assert.equal(p.galleryId, 7);
    assert.equal(p.intent, id);
    assert.equal(p.lyrics, '[verse]\nla la', `${id} carries the lyrics`);
  }

  assert.deepEqual(plan('aud2aud_cover', null).params, {prompt: 'city pop', mode: 'cover'});
  let p = plan('aud2aud_repaint', range(1.013, 2.031));
  assert.deepEqual(p.params, {prompt: 'city pop', mode: 'repaint', repaint_start: 1, repaint_end: 2.04});
  assert.deepEqual(plan('aud2aud_repaint', range(1.001, 1.01)).range, {start: 1, end: 1.04}, 'ACE-Step minimum 0.04 s');

  p = plan('music3_rerender', range(3.33, 3.35));
  assert.deepEqual(p.params, {prompt: 'city pop', music3_repaint_mode: 'rerender', repaint_start: 3.33, repaint_end: 3.43});
  assert.deepEqual(plan('music3_rerender', range(29.98, 30)).range, {start: 29.9, end: 30}, 'minimum kept inside the song');
  p = plan('music3_regenerate', point(12.345));
  assert.deepEqual(p.params, {prompt: 'city pop', music3_repaint_mode: 'regenerate', repaint_start: 12.345, repaint_end: 30});
  assert.equal(plan('music3_regenerate', point(29.95)).params.repaint_end, 30.05, 'the upper bound stays above the point');
  assert.equal(send('music3_regenerate', point(30)).ok, false);

  p = plan('ace_music_rerender', range(1.013, 1.05));
  assert.deepEqual(p.params, {prompt: 'city pop', ace_music_repaint_mode: 'rerender', repaint_start: 1, repaint_end: 1.08});
  p = plan('ace_music_rearrange', range(1.013, 2.031));
  assert.deepEqual(p.params, {prompt: 'city pop', ace_music_repaint_mode: 'rearrange', repaint_start: 1.04, repaint_end: 2});
  for (const [raw, snapped] of [[0.01, 0.08], [5.05, 5.04], [29.99, 29.92], [12.345, 12.32]]) {
    assert.deepEqual(plan('ace_music_retake', point(raw)).params, {prompt: 'city pop', ace_music_repaint_mode: 'retake', repaint_start: snapped});
  }
  assert.equal(plan('ace_music_retake', point(1), {duration: 0.1}).point, 0.08);
  assert.equal(send('ace_music_retake', point(0.05), {duration: 0.08}).ok, false, 'no 80 ms frame before the end');

  p = plan('outpaint_range', range(1.01, 8.99), {duration: 10});
  assert.deepEqual(p.params, {prompt: 'city pop', input_offset_sec: 0, input_trim_start_sec: 1, input_trim_end_sec: 1});
  assert.deepEqual(p.range, {start: 1, end: 9});
  for (const id of ['outpaint_whole', 'music3_extend', 'ace_music_extend']) {
    const extra = id === 'ace_music_extend' ? {ace_music_extend_from: 'auto'} : {};
    assert.deepEqual(plan(id, range(2, 3)).params,
      {prompt: 'city pop', input_offset_sec: 0, input_trim_start_sec: 0, input_trim_end_sec: 0, ...extra}, id);
    assert.equal(plan(id, range(2, 3)).range, null, `${id} sends the whole song`);
  }
  assert.deepEqual(plan('ace_music_extend_point', point(29.99)).params, {prompt: 'city pop', ace_music_extend_from: 'end'});
  for (const [raw, snapped] of [[0.01, 0.08], [12.345, 12.32], [29.9, 29.92]]) {
    assert.deepEqual(plan('ace_music_extend_point', point(raw)).params,
      {prompt: 'city pop', ace_music_extend_from: 'point', ace_music_extend_point_sec: snapped});
  }
  p = plan('ace_music_extend_point', point(30.2), {duration: 30.03});
  assert.deepEqual([p.point, p.params], [30.03, {prompt: 'city pop', ace_music_extend_from: 'end'}], 'past the grid = song end');
  assert.equal(send('ace_music_extend_point', point(0.05), {duration: 0.05}).ok, false);
  p = plan('ace_music_prepend', range(2, 3));
  assert.deepEqual([p.range, p.params], [null, {prompt: 'city pop', input_offset_sec: 0, input_trim_start_sec: 0,
    input_trim_end_sec: 0, ace_music_placement: 'extend_backward'}], 'the whole song gets an intro');
  assert.deepEqual(plan('txt2img', null).params, {prompt: 'city pop'});
  assert.deepEqual(plan('studio_range', range(-1, 4.5)).range, {start: 0, end: 4.5});
  assert.equal(plan('studio_whole', range(1, 2)).range, null);

  const rules = {aud2aud_repaint: [0.04, 0.04], music3_rerender: [0, 0.1], ace_music_rerender: [0.04, 0.08],
    ace_music_rearrange: [0.08, 0.08]};
  for (const [id, [snap, min]] of Object.entries(rules)) {
    for (const [a, b] of [[0, 0.001], [7.777, 7.79], [0.3, 25.123], [29.99, 30]]) {
      const r = plan(id, range(a, b)).range;
      assert(r.end - r.start >= min - 1e-9, `${id} ${a}-${b} length`);
      assert(r.start >= 0 && r.end <= 30, `${id} inside the song`);
      if (snap) assert(onGrid(r.start, snap) && (onGrid(r.end, snap) || r.end === 30), `${id} ${a}-${b} grid`);
    }
  }
  for (const [a, b] of [[0, 0.001], [3.333, 9.99], [9.98, 10]]) {
    const {input_trim_start_sec: ts, input_trim_end_sec: te} = plan('outpaint_range', range(a, b), {duration: 10}).params;
    assert(onGrid(ts, 1 / 25) && onGrid(te, 1 / 25) && 10 - ts - te >= 1 / 25 - 1e-9, `outpaint ${a}-${b}`);
  }

  assert.match(send('aud2aud_repaint', null).reason, /range/);
  assert.match(send('ace_music_retake', range(1, 2)).reason, /point/);
  assert.match(send('aud2aud_cover', null, {duration: null}).reason, /duration/);
  assert.equal(plan('aud2aud_cover', null, {parameters: {}}).lyrics, null);
});

test('pending media store delivers once, keeps send order and restores a record taken after unmount', async () => {
  const t = loadTransfer();
  const announced = [];
  let clock = 1000;
  const store = t.createPendingMediaStore(t.memoryPendingMediaBackend(), name => announced.push(name), () => clock);
  const record = (over = {}) => ({slot: 'outpaint.audio', kind: 'audio', url: '/outputs/a.flac', galleryId: 1, range: null, point: null,
    intent: 'outpaint_range', params: {input_trim_start_sec: 1}, lyrics: 'la', createdAt: 1, ...over});

  const delivered = store.deliver(record());
  const takenRightAway = store.take('outpaint.audio');
  assert.equal((await takenRightAway)?.url, '/outputs/a.flac', 'a take started after deliver sees it');
  await delivered;
  assert.deepEqual(announced, ['outpaint_input_audio_updated']);
  assert.equal(await store.take('outpaint.audio'), null, 'consumed once');

  await store.deliver(record({url: '/outputs/old.flac'}));
  await store.deliver(record({url: '/outputs/new.flac'}));
  const both = await Promise.all([store.take('outpaint.audio'), store.take('outpaint.audio')]);
  assert.deepEqual(both.map(r => r?.url ?? null), ['/outputs/new.flac', null], 'one record per slot, the latest send wins');

  await store.deliver(record({slot: 'img2img.audio', url: '/outputs/x.flac'}));
  assert.equal(await store.take('outpaint.audio'), null, 'slots are independent');
  const taken = await store.take('img2img.audio');
  await store.deliver(record({slot: 'img2img.audio', url: '/outputs/newer.flac'}));
  await store.restore(taken);
  assert.equal((await store.take('img2img.audio')).url, '/outputs/newer.flac', 'restore never overwrites a newer send');
  await store.restore(taken);
  assert.equal((await store.take('img2img.audio')).url, '/outputs/x.flac');
  assert.deepEqual(Object.keys(t.PENDING_MEDIA_EVENTS).sort(),
    ['img2img.audio', 'img2img.reference_video', 'inpaint.video', 'outpaint.audio', 'outpaint.video', 'txt2img.reference_video']);

  assert.equal(t.PENDING_MEDIA_MAX_AGE_MS, 15 * 60 * 1000);
  await store.deliver(record({createdAt: 1000}));
  clock = 1000 + t.PENDING_MEDIA_MAX_AGE_MS;
  assert.equal((await store.take('outpaint.audio'))?.url, '/outputs/a.flac', 'at the limit it still applies');
  await store.deliver(record({createdAt: 1000}));
  clock = 1001 + t.PENDING_MEDIA_MAX_AGE_MS;
  assert.equal(await store.take('outpaint.audio'), null, 'an expired send is discarded');
  clock = 1000;
  assert.equal(await store.take('outpaint.audio'), null, 'and not kept for a later take');
});

test('audio sends follow the gallery Prompt and Params boxes and never blank a prompt', () => {
  const s = loadSendTargets();
  const targets = s.audioSendTargets({parameters: {}}, null);
  const cover = targets.find(t => t.id === 'aud2aud_cover');
  const item = {galleryId: 1, url: '/outputs/i.flac', duration: 30, prompt: 'pad', parameters: {lyrics: '[verse] a'}};
  const plan = (over, options) => s.buildAudioSend(cover, null, {...item, ...over}, options).plan;
  assert.deepEqual([plan({}, {includePrompt: false}).params, plan({}, {includePrompt: false}).lyrics], [{mode: 'cover'}, null]);
  assert.deepEqual(plan({prompt: '  '}).params, {mode: 'cover'}, 'an empty prompt is not sent');
  assert.deepEqual(plan({prompt: null}).params, {mode: 'cover'});
  assert.equal(plan({parameters: {lyrics: ''}}).lyrics, '', 'an instrumental row clears the receiver lyrics');
  assert.equal(plan({parameters: {}}).lyrics, null);
  const t = loadTransfer();
  assert.deepEqual(t.pendingAudioPatch({params: {}, lyrics: ''}, 'outpaint.audio'), {lyrics: ''});

  const txt = boxes => s.applyGallerySendBoxes(targets, boxes).find(t => t.id === 'txt2img');
  assert.deepEqual([txt({prompt: true, params: true}).label, txt({prompt: true, params: true}).disabledReason], ['Prompt, lyrics and parameters', null]);
  assert.equal(txt({prompt: true, params: false}).label, 'Prompt and lyrics');
  assert.equal(txt({prompt: false, params: true}).label, 'Parameters');
  assert.match(txt({prompt: false, params: false}).disabledReason, /Prompt or Params/);
  const others = s.applyGallerySendBoxes(targets, {prompt: false, params: false}).filter(t => t.id !== 'txt2img');
  assert(others.every(t => !t.disabledReason), 'the song targets stay available');
});

test('a sent repaint mode survives the target model loading after the send', () => {
  const t = loadTransfer();
  const s = loadSendTargets();
  // The panel's per-architecture overlay effect, reduced to the keys it rewrites.
  const overlay = (params, arch, values) => params.audio_defaults_arch === arch ? params : {...params, audio_defaults_arch: arch, ...values};
  const item = {galleryId: 1, url: '/outputs/m.flac', duration: 60, prompt: 'p', parameters: {}};
  const target = (id, parameters) => s.audioSendTargets({parameters}, {type: 'acestep'}).find(x => x.id === id);
  const receive = (plan, slot = 'img2img.audio') => {
    const record = {slot, kind: 'audio', url: plan.url, galleryId: 1, range: plan.range, point: plan.point, intent: plan.intent,
      arch: plan.arch, params: plan.params, lyrics: plan.lyrics, createdAt: 1};
    return {patch: t.pendingAudioPatch(record, slot), held: t.holdAudioMode(record, slot)};
  };

  for (const [id, parameters, arch, overlayValues, key, sent] of [
    ['music3_rerender', {music3_repaint_mode: 'rerender'}, 'minimax_music3', {music3_repaint_mode: 'regenerate'}, 'music3_repaint_mode', 'rerender'],
    ['ace_music_retake', {ace_music_plan: 'x'}, 'ace_music', {ace_music_repaint_mode: 'rerender'}, 'ace_music_repaint_mode', 'retake'],
  ]) {
    const selection = id === 'music3_rerender' ? {range: {start: 10, end: 20}, point: null} : {range: null, point: 12.5};
    const result = s.buildAudioSend(target(id, parameters), selection, item);
    assert.equal(result.plan.arch, arch);
    const {patch, held} = receive(result.plan);
    assert.deepEqual(held, {arch, keys: {[key]: sent}});
    let params = t.applyPendingPatch({audio_defaults_arch: 'acestep', repaint_start: 0, repaint_end: 0}, {}, patch);
    params = overlay(params, arch, overlayValues);
    assert.equal(params[key], overlayValues[key], `${id}: negative control, the overlay replaces the sent mode`);
    assert.equal(t.heldModeValue(held, arch, key), sent, `${id}: dispatch before the re-apply uses the held mode`);
    assert.equal(t.heldModeValue(held, 'acestep', key), undefined);
    const step = t.reapplyHeldAudioMode(params, held);
    assert.equal(step.params[key], sent, `${id}: re-applied after the overlay`);
    assert.equal(step.held, null);
    assert.equal(step.params.repaint_start, patch.repaint_start);
    if (id === 'music3_rerender') assert.equal(step.params.repaint_end, 20, 'the range is untouched');
    const notYet = t.reapplyHeldAudioMode({audio_defaults_arch: 'acestep'}, held);
    assert.deepEqual(notYet, {params: {audio_defaults_arch: 'acestep'}, held}, 'held until that overlay has run');
  }
  // Stale audio_defaults_arch: the last audio model was Music 3, an image model is loaded at send time.
  const sent = s.buildAudioSend(target('music3_rerender', {music3_repaint_mode: 'rerender'}),
    {range: {start: 10, end: 20}, point: null}, item).plan;
  const {patch, held} = receive(sent);
  let params = t.applyPendingPatch({audio_defaults_arch: 'minimax_music3', music3_repaint_mode: 'regenerate'}, {}, patch);
  let current = held;
  const settle = (isAudio, loadedArch) => {
    if (t.heldModeReady(current, {isAudio, loadedArch, audioDefaultsArch: params.audio_defaults_arch})) {
      ({params, held: current} = t.reapplyHeldAudioMode(params, current));
    }
  };
  settle(false, 'sdxl');
  assert.deepEqual(current, held, 'not consumed while no audio model is loaded');
  settle(true, 'acestep');
  assert.deepEqual(current, held, 'a stale audio_defaults_arch alone does not consume it');
  params = overlay(params, 'acestep', {});
  settle(true, 'acestep');
  assert.deepEqual(current, held, 'not consumed by another architecture');
  params = overlay(params, 'minimax_music3', {music3_repaint_mode: 'regenerate'});
  settle(true, 'minimax_music3');
  assert.equal(current, null);
  assert.deepEqual([params.music3_repaint_mode, params.repaint_start, params.repaint_end], ['rerender', 10, 20]);

  const both = {arch: 'minimax_music3', keys: {music3_repaint_mode: 'rerender', mode: 'repaint'}};
  assert.deepEqual(t.dropHeldModeKey(both, 'mode'), {arch: 'minimax_music3', keys: {music3_repaint_mode: 'rerender'}});
  assert.equal(t.dropHeldModeKey(t.dropHeldModeKey(both, 'mode'), 'music3_repaint_mode'), null);
  assert.equal(t.dropHeldModeKey(both, 'ace_music_repaint_mode'), both, 'other keys stay held');

  const storage = new Map();
  const fake = {getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)};
  t.writeHeldAudioMode(fake, both);
  assert.deepEqual(t.readHeldAudioMode(fake), both, 'restored after a tab switch or reload');
  t.writeHeldAudioMode(fake, null);
  assert.equal(storage.has(t.HELD_AUDIO_MODE_STORAGE_KEY), false);
  storage.set(t.HELD_AUDIO_MODE_STORAGE_KEY, JSON.stringify({arch: 'x', keys: {prompt: 'y', mode: 3}}));
  assert.equal(t.readHeldAudioMode(fake), null, 'only string mode keys are restored');
  storage.set(t.HELD_AUDIO_MODE_STORAGE_KEY, '{broken');
  assert.equal(t.readHeldAudioMode(fake), null);
  const throwing = {getItem() { throw new Error('denied'); }, setItem() { throw new Error('denied'); }, removeItem() { throw new Error('denied'); }};
  assert.equal(t.readHeldAudioMode(throwing), null);
  t.writeHeldAudioMode(throwing, both);

  const whole = s.buildAudioSend(target('outpaint_whole', {}), null, item);
  assert.equal(receive(whole.plan, 'outpaint.audio').held, null, 'outpaint has no mode keys');
  assert.equal(t.holdAudioMode({params: {mode: 'cover'}, arch: null}, 'img2img.audio'), null, 'whole-clip sends hold nothing');
});

test('receivers apply a sent range after their own reset and only once their params have settled', () => {
  const t = loadTransfer();
  const record = {slot: 'outpaint.audio', kind: 'audio', url: '/o.flac', galleryId: 1, range: {start: 1, end: 9}, point: null,
    intent: 'outpaint_range', params: {prompt: 'p', input_offset_sec: 0, input_trim_start_sec: 1, input_trim_end_sec: 1,
      mode: 'repaint', unknown_key: 5}, lyrics: 'la', createdAt: 1};
  const patch = t.pendingAudioPatch(record, 'outpaint.audio');
  assert.deepEqual(patch, {prompt: 'p', input_offset_sec: 0, input_trim_start_sec: 1, input_trim_end_sec: 1, lyrics: 'la'});
  assert.deepEqual(t.pendingAudioPatch({...record, params: {mode: 'repaint', repaint_start: 2, repaint_end: 3, input_trim_start_sec: 9}, lyrics: null},
    'img2img.audio'), {mode: 'repaint', repaint_start: 2, repaint_end: 3});

  const reset = {input_offset_sec: 0, input_trim_start_sec: 0, input_trim_end_sec: 0};
  const stale = {steps: 8, input_offset_sec: 4, input_trim_start_sec: 5, input_trim_end_sec: 6, lyrics: 'old'};
  assert.deepEqual(t.applyPendingPatch(stale, reset, patch),
    {steps: 8, prompt: 'p', input_offset_sec: 0, input_trim_start_sec: 1, input_trim_end_sec: 1, lyrics: 'la'});
  assert.deepEqual(t.applyPendingPatch(stale, reset, {}), {...stale, ...reset}, 'a whole-song send leaves the reset in place');

  const ready = over => t.pendingPatchReady({isInitialLoad: false, defaultsLoaded: true, isAudio: true, loadedArch: 'acestep',
    audioDefaultsArch: 'acestep', ...over});
  assert.equal(ready({}), true);
  assert.equal(ready({isInitialLoad: true}), false);
  assert.equal(ready({defaultsLoaded: false}), false);
  assert.equal(ready({audioDefaultsArch: undefined}), false, 'waits for the per-architecture overlay');
  assert.equal(ready({isAudio: false, audioDefaultsArch: undefined}), true, 'an image model has no audio overlay');
  assert.equal(ready({loadedArch: null, audioDefaultsArch: undefined}), true);
});

test('a pending send is delivered when the target panel mounts, once, and survives an unmount mid-take', async () => {
  const {hookHarness} = require('./test-hook-harness.cjs');
  const originalWindow = global.window;
  global.window = new EventTarget();
  try {
    let t;
    const make = () => hookHarness(react => {
      t = loadTransfer(react);
      return (slot, onRecord, store) => t.usePendingMedia(slot, onRecord, store);
    });
    const tick = () => new Promise(resolve => setImmediate(resolve));
    let h = make();
    const store = t.createPendingMediaStore(t.memoryPendingMediaBackend(), name => window.dispatchEvent(new Event(name)), () => 1000);
    const record = {slot: 'img2img.audio', kind: 'audio', url: '/outputs/s.flac', galleryId: 3, range: null, point: 4,
      intent: 'ace_music_retake', params: {repaint_start: 4}, lyrics: null, createdAt: 1};
    const received = [];
    h.unmount();

    await store.deliver(record);
    h = make();
    h.render('img2img.audio', r => received.push(r.url), store);
    await tick();
    assert.deepEqual(received, ['/outputs/s.flac'], 'read on mount without an event');
    window.dispatchEvent(new Event('img2img_input_audio_updated'));
    await tick();
    assert.equal(received.length, 1, 'not delivered twice');

    await store.deliver({...record, url: '/outputs/t.flac'});
    await tick();
    assert.deepEqual(received, ['/outputs/s.flac', '/outputs/t.flac'], 'delivered by event while mounted');

    const otherSlot = [];
    const other = make();
    other.render('outpaint.audio', r => otherSlot.push(r), store);
    await store.deliver({...record, url: '/outputs/u.flac'});
    await tick();
    assert.deepEqual(otherSlot, [], 'another slot does not take it');
    other.unmount();

    h.unmount();
    await store.deliver({...record, url: '/outputs/v.flac'});
    await tick();
    assert.equal(received.length, 3, 'no delivery after unmount');
    const later = [];
    h = make();
    h.render('img2img.audio', r => later.push(r.url), store);
    await tick();
    assert.deepEqual(later, ['/outputs/v.flac'], 'a send made while unmounted is read on the next mount');
    h.unmount();

    await store.deliver({...record, url: '/outputs/w.flac'});
    let releaseTake;
    const slowStore = {...store, take: slot => new Promise(resolve => { releaseTake = () => resolve(store.take(slot)); }), restore: store.restore};
    const gone = make();
    gone.render('img2img.audio', () => { throw new Error('unmounted receiver must not run'); }, slowStore);
    gone.unmount();
    releaseTake();
    await tick();
    h = make();
    h.render('img2img.audio', r => later.push(r.url), store);
    await tick();
    assert.deepEqual(later, ['/outputs/v.flac', '/outputs/w.flac'], 'restored for the next mount');
    h.unmount();
  } finally {
    global.window = originalWindow;
  }
});

test('gallery item navigation yields to the media player and to handled events', () => {
  const m = load('utils/mediaTransport.ts');
  const selectors = [];
  const inside = {closest: sel => { selectors.push(sel); return {}; }};
  const outside = {closest: () => null};
  assert.equal(m.hostNavigationYields({defaultPrevented: false, target: inside}), true);
  assert.deepEqual(selectors, ['[data-media-player]']);
  assert.equal(m.hostNavigationYields({defaultPrevented: false, target: outside}), false);
  assert.equal(m.hostNavigationYields({defaultPrevented: true, target: outside}), true);
  assert.equal(m.hostNavigationYields({defaultPrevented: false, target: null}), false);
  assert.equal(m.hostNavigationYields({defaultPrevented: false, target: {}}), false, 'window/document targets have no closest');

  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  const keydown = viewer.slice(viewer.indexOf('const handleKeyDown = (e: KeyboardEvent)'), viewer.indexOf("window.addEventListener('keydown'"));
  assert(keydown.includes('if (hostNavigationYields(e)) return;'));
  const touch = viewer.slice(viewer.indexOf('const handleDetailImageTouchStart'), viewer.indexOf('const handleDetailImageTouchMove'));
  assert(touch.includes('hostNavigationYields(e)'));
  assert(viewer.includes('types.push("studio_render")'));
  assert.equal(viewer.split('<GalleryAudioSendMenu').length - 1, 2, 'desktop card and mobile bar share one send path');
  const audioSend = viewer.slice(viewer.indexOf('const sendAudioTarget'), viewer.indexOf('const applyAccelParams'));
  assert(audioSend.indexOf('await deliverPendingMedia(') < audioSend.indexOf('writeImg2ImgParams(image, { skipEmptyPrompt: true })'),
    'panel params are written only after the send is queued');
  const img2img = fs.readFileSync(path.join(sourceRoot, 'components/generation/Img2ImgPanel.tsx'), 'utf8');
  for (const handler of ['const handleReferenceAudioUpload', 'const handleClearReferenceAudio', 'const resetToDefault']) {
    const body = img2img.slice(img2img.indexOf(handler), img2img.indexOf('};', img2img.indexOf(handler)));
    assert(body.includes('setQueuedAudioPatch(null)') && body.includes('setHeldAudioMode(null)'), handler);
  }
  assert(viewer.includes('placement="above"'));
  assert(/isSelectedStill && \(\s*<PostEditControls/.test(viewer), 'post-edit controls only for images');
  assert(viewer.includes('galleryMediaKind(image) === "image" && !isNeutral(postEdit)'));
  for (const [panel, slots] of [['Img2ImgPanel', ['img2img.audio', 'img2img.reference_video']], ['OutpaintPanel', ['outpaint.audio']],
    ['Txt2ImgPanel', ['txt2img.reference_video']]]) {
    const source = fs.readFileSync(path.join(sourceRoot, `components/generation/${panel}.tsx`), 'utf8');
    for (const slot of slots) assert(source.includes(`usePendingMedia("${slot}"`), `${panel} ${slot}`);
    for (const key of ['img2img_input_audio"', 'outpaint_input_audio"', 'h3_reference_video"']) assert(!source.includes(`localStorage.getItem("${key}`), `${panel} ${key}`);
  }
});

test('declared audio values stay separate from the measured analysis', () => {
  const d = load('utils/audioAnalysisDisplay.ts');
  assert.deepEqual(d.declaredAudioFields({ace_music_metadata: {bpm: 120, keyscale: 'C major', timesignature: '4', language: 'en', duration: 95},
    lyrics: '[chorus]'}), {fields: [
    {label: 'BPM', value: '120', source: 'ACE Music plan'}, {label: 'Key', value: 'C major', source: 'ACE Music plan'},
    {label: 'Time signature', value: '4', source: 'ACE Music plan'}, {label: 'Language', value: 'en', source: 'ACE Music plan'},
    {label: 'Duration', value: '95 s', source: 'ACE Music plan'}], lyrics: '[chorus]'});
  assert.deepEqual(d.declaredAudioFields({bpm: 98, key_scale: 'A minor', time_signature: null, vocal_language: 'ja', lyrics: '  '}),
    {fields: [{label: 'BPM', value: '98', source: 'ACE-Step request'}, {label: 'Key', value: 'A minor', source: 'ACE-Step request'},
      {label: 'Vocal language', value: 'ja', source: 'ACE-Step request'}], lyrics: null});
  assert.deepEqual(d.declaredAudioFields(null), {fields: [], lyrics: null});
});

// ---- P4: video player, video send targets and receivers ----

const H3_CAPS = {video_constraints: {minimax_h3: {frame_multiple: 17, frame_offset: 5, min_frames: 124, max_frames: null,
  min_decodable_frames: 22, fps_fixed: 24, latent_chunk_pattern: [1, 4, 4, 4, 4]}}};
const CAUSAL_CAPS = {video_constraints: {causal: {frame_multiple: 8, frame_offset: 1, min_frames: 9, max_frames: null,
  min_decodable_frames: 1, fps_fixed: null, latent_frame_policy: 'causal_first_frame_v1', temporal_scale: 8}}};

test('frame rates normalise to exact NTSC values and frame boundaries survive long clips', () => {
  const m = load('utils/mediaTransport.ts');
  assert.equal(m.normalizeFrameRate('24'), 24);
  assert.equal(m.normalizeFrameRate(25), 25);
  assert.equal(m.normalizeFrameRate('23.976'), 24000 / 1001);
  assert.equal(m.normalizeFrameRate(23.98), 24000 / 1001);
  assert.equal(m.normalizeFrameRate('29.97'), 30000 / 1001);
  assert.equal(m.normalizeFrameRate('30000/1001'), 30000 / 1001);
  assert.equal(m.normalizeFrameRate(59.94), 60000 / 1001);
  for (const bad of [null, undefined, '', 'abc', 0, -24, NaN, true]) assert.equal(m.normalizeFrameRate(bad), null, String(bad));

  for (const fps of [24000 / 1001, 30000 / 1001, 24, 25]) {
    for (const frame of [0, 1, 12, 1001, 9999, 10000, 86399]) {
      const seconds = Math.round((frame / fps) * 1e6) / 1e6;
      assert.equal(m.frameBoundaryAt(seconds, fps), frame, `${fps} boundary ${frame}`);
      assert.equal(m.frameAt(m.frameSeekTime(frame, fps), fps), frame, `${fps} midpoint ${frame}`);
    }
  }
  // A rounded 23.976 drifts by a whole frame within the clip; the normalised rate does not.
  assert.notEqual(Math.floor((10000 / (24000 / 1001)) * 23.976 + 1e-6), 10000);
});

test('capture lands on the frame on screen and I/O mark that frame', () => {
  const m = load('utils/mediaTransport.ts');
  assert.deepEqual(m.captureFrameTarget(1.02, 24, 5), {frame: 24, time: 24.5 / 24});
  assert.deepEqual(m.captureFrameTarget(24.5 / 24, 24, 5), {frame: 24, time: 24.5 / 24}, 'already on the midpoint: no move');
  assert.deepEqual(m.captureFrameTarget(5, 24, 5), {frame: 119, time: 119.5 / 24}, 'End shows the last frame');
  assert.deepEqual(m.captureFrameTarget(-1, 24, 5), {frame: 0, time: 0.5 / 24});
  assert.deepEqual(m.captureFrameTarget(2.5, null, 5), {frame: null, time: 2.5}, 'unknown rate: the current time as is');
  const ntsc = 30000 / 1001;
  const atBoundary = m.captureFrameTarget(1000 / ntsc, ntsc, 60);
  assert.equal(atBoundary.frame, 1000);
  assert.equal(m.frameAt(atBoundary.time, ntsc), 1000);

  assert.equal(m.videoMarkTime('start', 1.02, 24, 5), 24 / 24);
  assert.equal(m.videoMarkTime('end', 1.02, 24, 5), 25 / 24, 'Out includes the frame on screen');
  assert.equal(m.videoMarkTime('end', 5, 24, 5), 5, 'never past the end');
  assert.equal(m.videoMarkTime('start', 5, 24, 5), 119 / 24);
});

test('a frame rate measured from presented frames ignores jitter and dropped frames', () => {
  const m = load('utils/mediaTransport.ts');
  assert.equal(m.estimateFrameRate(Array.from({length: 48}, (_, i) => [0.041, 0.042, 0.042][i % 3])), 24);
  assert.equal(m.estimateFrameRate([...Array(40).fill(1001 / 24000), 2002 / 24000, 2002 / 24000]), 24000 / 1001);
  assert.equal(m.estimateFrameRate([...Array(30).fill(0.04), 0.08, 0.08, 0.08]), 25, 'dropped frames are skipped');
  assert.equal(m.estimateFrameRate(Array(11).fill(0.04)), null, 'too few gaps');
  assert.equal(m.estimateFrameRate([]), null);
});

test('video send targets name the model each needs and every target builds its record', () => {
  const s = loadSendTargets();
  const notes = (loaded, caps) => Object.fromEntries(s.videoSendTargets(loaded, caps).map(t => [t.id, t.note]));
  const ids = s.videoSendTargets(null, null).map(t => t.id);
  assert.deepEqual(ids, ['inpaint_range', 'inpaint_whole', 'outpaint_whole', 'outpaint_range', 'reference_txt2img', 'reference_img2img',
    'txt2img', 'studio_whole', 'studio_range', 'frame_img2img', 'frame_img2vid']);
  const none = notes(null, null);
  assert.match(none.inpaint_range, /temporal inpaint; the loaded model is none/);
  assert.match(none.outpaint_whole, /Needs a video model/);
  assert.match(none.reference_txt2img, /ref2va/);
  for (const id of ['txt2img', 'studio_whole', 'studio_range', 'frame_img2img', 'frame_img2vid']) assert.equal(none[id], null, id);
  const fl2va = notes({type: 'minimax_h3', variant: 'fl2va', is_video: true}, H3_CAPS);
  assert.deepEqual([fl2va.inpaint_range, fl2va.outpaint_range], [null, null]);
  assert.match(fl2va.reference_img2img, /\(fl2va\)/);
  assert.equal(notes({type: 'minimax_h3', variant: 'ref2va'}, H3_CAPS).reference_txt2img, null);
  assert.match(notes({type: 'minimax_h3', variant: 'hybrid'}, H3_CAPS).inpaint_whole, /temporal inpaint/);
  assert.match(notes({type: 'ltx2', is_video: true}, {video_constraints: {ltx2: {}}, unsupported: {ltx2: {temporal_inpaint: 'no'}}}).inpaint_range,
    /temporal inpaint/);
  assert.match(notes({type: 'sdxl'}, H3_CAPS).outpaint_whole, /the loaded model is SDXL/);

  const boxes = b => s.applyGallerySendBoxes(s.videoSendTargets(null, null), b, 'video').find(t => t.id === 'txt2img');
  assert.equal(boxes({prompt: true, params: true}).label, 'Prompt and parameters');
  assert.equal(boxes({prompt: true, params: false}).label, 'Prompt');
  assert.match(boxes({prompt: false, params: false}).disabledReason, /Prompt or Params/);

  const fps = 24;
  const item = {galleryId: 9, playableUrl: '/outputs/v_preview.mp4', masterUrl: '/outputs/v.mkv', fps, numFrames: 121, duration: 121 / fps};
  const target = id => s.videoSendTargets(null, null).find(t => t.id === id);
  const sel = {range: {start: 12 / fps, end: 48 / fps}, currentTime: 2.01};
  const plan = (id, selection = sel, over = {}) => { const r = s.buildVideoSend(target(id), selection, {...item, ...over}); assert.equal(r.ok, true, r.reason); return r.plan; };

  for (const id of ['inpaint_range', 'inpaint_whole', 'outpaint_whole', 'outpaint_range', 'studio_whole', 'studio_range', 'frame_img2img', 'frame_img2vid']) {
    assert.equal(plan(id).url, '/outputs/v_preview.mp4', `${id} gets the playable file`);
  }
  for (const id of ['reference_txt2img', 'reference_img2img', 'txt2img']) assert.equal(plan(id).url, '/outputs/v.mkv', `${id} gets the master`);
  for (const id of s.videoSendTargets(null, null).map(t => t.id)) {
    const p = plan(id);
    assert.deepEqual([p.intent, p.galleryId, p.fps, p.numFrames], [id, 9, 24, 121], id);
  }

  let p = plan('inpaint_range');
  assert.deepEqual([p.frames, p.range, p.params], [{start: 12, end: 48}, {start: 0.5, end: 2}, {}], 'frames travel unsnapped; Inpaint snaps');
  assert.deepEqual([plan('inpaint_whole').frames, plan('inpaint_whole').params], [null, {}]);
  p = plan('outpaint_range');
  assert.deepEqual(p.params, {input_offset_frames: 0, input_trim_start_frames: 12, input_trim_end_frames: 121 - 48});
  assert.deepEqual(plan('outpaint_whole').params, {input_offset_frames: 0, input_trim_start_frames: 0, input_trim_end_frames: 0});
  assert.deepEqual(plan('studio_range').range, {start: 0.5, end: 2});
  assert.equal(plan('studio_whole').range, null);
  assert.deepEqual(plan('frame_img2img').capture, {frame: 48, time: 48.5 / 24});
  assert.equal(plan('frame_img2vid', {range: null, currentTime: 0}).capture.frame, 0);

  const fail = (id, selection, over = {}) => s.buildVideoSend(target(id), selection, {...item, ...over});
  assert.match(fail('inpaint_range', {range: null, currentTime: 0}).reason, /Select a range/);
  assert.match(fail('outpaint_range', sel, {fps: null}).reason, /frame rate is not known/);
  assert.match(fail('outpaint_range', sel, {numFrames: null}).reason, /frame count/);
  assert.match(fail('inpaint_range', {range: {start: 0.5, end: 0.51}, currentTime: 0}).reason, /no whole frame/);
  assert.match(fail('frame_img2img', {range: null, currentTime: null}).reason, /not loaded/);
  const noRate = fail('studio_range', {range: {start: -1, end: 9}, currentTime: 0}, {fps: null, numFrames: null, duration: 5});
  assert.deepEqual(noRate.plan.range, {start: 0, end: 5}, 'Studio takes seconds when the rate is unknown');
  assert.equal(noRate.plan.frames, null);
  assert.equal(fail('frame_img2img', {range: null, currentTime: 1}, {fps: null}).plan.capture.frame, null);
  // A selection past the clip is cut at the last frame.
  assert.deepEqual(plan('outpaint_range', {range: {start: 100 / fps, end: 200 / fps}, currentTime: 0}).params,
    {input_offset_frames: 0, input_trim_start_frames: 100, input_trim_end_frames: 0});
});

test('frame selections convert exactly at fractional frame rates', () => {
  const s = loadSendTargets();
  const m = load('utils/mediaTransport.ts');
  const target = id => s.videoSendTargets(null, null).find(t => t.id === id);
  for (const raw of ['23.976', '29.97', '30000/1001', 59.94]) {
    const fps = m.normalizeFrameRate(raw);
    const numFrames = 30000;
    const item = {galleryId: 1, playableUrl: '/p.mp4', masterUrl: '/m.mkv', fps, numFrames, duration: numFrames / fps};
    for (const [start, end] of [[0, 1], [1, 2], [9999, 10001], [12345, 29999], [29999, 30000]]) {
      // What the player selects: frame boundaries in seconds, rounded to microseconds.
      const range = {start: Math.round((start / fps) * 1e6) / 1e6, end: Math.round((end / fps) * 1e6) / 1e6};
      const r = s.buildVideoSend(target('outpaint_range'), {range, currentTime: 0}, item);
      assert.equal(r.ok, true, `${raw} ${start}-${end}`);
      assert.deepEqual(r.plan.frames, {start, end}, `${raw} ${start}-${end}`);
      assert.deepEqual(r.plan.params, {input_offset_frames: 0, input_trim_start_frames: start, input_trim_end_frames: numFrames - end});
      const studio = s.buildVideoSend(target('studio_range'), {range, currentTime: 0}, item).plan;
      assert.deepEqual(studio.range, range, 'Studio in/out points are the frame boundaries');
      assert.deepEqual(s.selectionToFrames(s.framesToSeconds({start, end}, fps), fps, numFrames), {start, end}, 'round trip');
    }
  }
  assert.equal(s.videoFrameCount(121, 24, 99), 121, 'the metadata count wins');
  assert.equal(s.videoFrameCount(null, 30000 / 1001, 10.01), 300);
  assert.equal(s.videoFrameCount(null, null, 10), null);
  assert.equal(s.videoFrameCount(0, 24, 1), 24);
});

test('inpaint sends snap to the model latent groups exactly as the panel does', () => {
  const s = loadSendTargets();
  const v = load('utils/videoChainMath.ts');
  // The panel's own default (applyClipLength): longest valid length, middle third snapped outward.
  const panelDefault = (raw, caps, arch) => {
    const c = caps.video_constraints[arch];
    const target = v.largestValidVideoFrameCount(caps, arch, raw);
    const trimmed = target ?? raw;
    const spans = v.latentGroupSpans(c.latent_chunk_pattern ?? [], trimmed, c);
    const r = v.snapRangeToLatentGroups(spans, Math.floor(trimmed / 3), Math.ceil((2 * trimmed) / 3));
    return {input_trim_start_frames: 0, input_trim_end_frames: target != null ? raw - target : 0, regenerate_start_frame: r.start, regenerate_end_frame: r.end};
  };
  for (const [caps, arch, raw] of [[H3_CAPS, 'minimax_h3', 130], [H3_CAPS, 'minimax_h3', 362], [H3_CAPS, 'minimax_h3', 100],
    [CAUSAL_CAPS, 'causal', 100], [CAUSAL_CAPS, 'causal', 9]]) {
    const plan = s.inpaintClipPlan(raw, caps, arch);
    assert.deepEqual(plan.params, panelDefault(raw, caps, arch), `${arch} ${raw}`);
    assert.equal(plan.notice, null);
  }

  let plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 10, end: 20});
  assert.deepEqual(plan.params, {input_trim_start_frames: 0, input_trim_end_frames: 6, regenerate_start_frame: 9, regenerate_end_frame: 22});
  assert.equal(plan.trimmedFrames, 124);
  assert.match(plan.notice, /10–19 became 9–21: the range is expanded to whole latent groups/);
  assert.equal(s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 9, end: 22}).notice, null, 'an aligned range is used as sent');
  plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 50, end: 51});
  assert.deepEqual([plan.params.regenerate_start_frame, plan.params.regenerate_end_frame], [47, 51], 'one frame becomes its whole group');
  plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 0, end: 1});
  assert.deepEqual([plan.params.regenerate_start_frame, plan.params.regenerate_end_frame], [0, 1], 'the 1-frame first group');
  plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 0, end: 130});
  assert.deepEqual([plan.params.regenerate_start_frame, plan.params.regenerate_end_frame], [1, 124], 'whole clip keeps the first group');
  assert.match(plan.notice, /trimmed to 124 frames.*first group is kept/);
  plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 125, end: 129});
  assert.deepEqual(plan.params, panelDefault(130, H3_CAPS, 'minimax_h3'), 'a range in the trimmed tail falls back to the default');
  assert.match(plan.notice, /lie in the last 6 frames/);
  plan = s.inpaintClipPlan(130, H3_CAPS, 'minimax_h3', {start: 120, end: 129});
  assert.deepEqual([plan.params.regenerate_start_frame, plan.params.regenerate_end_frame], [120, 124], 'cut at the trimmed end, then snapped');

  plan = s.inpaintClipPlan(100, CAUSAL_CAPS, 'causal', {start: 10, end: 20});
  assert.deepEqual(plan.params, {input_trim_start_frames: 0, input_trim_end_frames: 3, regenerate_start_frame: 9, regenerate_end_frame: 25},
    'another model, another grid');

  // Unknown count: the sent seconds map onto the panel's own count and rate.
  const queued = {frames: {start: 24, end: 48}, range: {start: 24 / (24000 / 1001), end: 48 / (24000 / 1001)}, numFrames: null};
  let resolved = s.resolveInpaintVideoSend(queued, {rawFrames: 130, clipFrameRate: 24}, H3_CAPS, 'minimax_h3');
  assert.equal(resolved.clipFrames, null);
  assert.deepEqual([resolved.plan.params.regenerate_start_frame, resolved.plan.params.regenerate_end_frame], [22, 51]);
  resolved = s.resolveInpaintVideoSend({...queued, numFrames: 140}, {rawFrames: 130, clipFrameRate: 24}, H3_CAPS, 'minimax_h3');
  assert.equal(resolved.clipFrames, 140, 'the source count replaces the estimate');
  assert.deepEqual(resolved.plan.params, {input_trim_start_frames: 0, input_trim_end_frames: 16, regenerate_start_frame: 22, regenerate_end_frame: 51});
  resolved = s.resolveInpaintVideoSend({frames: null, range: null, numFrames: 140}, {rawFrames: 130, clipFrameRate: 24}, H3_CAPS, 'minimax_h3');
  assert.deepEqual(resolved.plan.params, panelDefault(140, H3_CAPS, 'minimax_h3'), 'whole clip: the default range on the exact count');
});

test('video receivers apply a sent range after their own reset and only once the clip is measured', async () => {
  const t = loadTransfer();
  const record = (over = {}) => ({slot: 'outpaint.video', kind: 'video', url: '/outputs/v.mp4', galleryId: 1, range: {start: 0.5, end: 2}, point: null,
    intent: 'outpaint_range', arch: null, params: {input_offset_frames: 0, input_trim_start_frames: 12, input_trim_end_frames: 73, prompt: 'x', steps: 9},
    lyrics: null, video: {fps: 24, numFrames: 121, frames: {start: 12, end: 48}}, createdAt: 1, ...over});
  let patch = t.pendingOutpaintVideoPatch(record());
  assert.deepEqual(patch, {params: {input_offset_frames: 0, input_trim_start_frames: 12, input_trim_end_frames: 73}, clipFrames: 121});
  assert.deepEqual(t.pendingOutpaintVideoPatch(record({params: {input_trim_start_frames: -1, input_trim_end_frames: 2.5}, video: null})),
    {params: {}, clipFrames: null}, 'only non-negative whole frames');
  const stale = {total_frames: 200, input_offset_frames: 40, input_trim_start_frames: 5, input_trim_end_frames: 6};
  assert.deepEqual(t.applyPendingPatch(stale, t.OUTPAINT_VIDEO_PLACEMENT_RESET, patch.params),
    {total_frames: 200, input_offset_frames: 0, input_trim_start_frames: 12, input_trim_end_frames: 73});
  assert.deepEqual(t.applyPendingPatch(stale, t.OUTPAINT_VIDEO_PLACEMENT_RESET, {}), {total_frames: 200, input_offset_frames: 0,
    input_trim_start_frames: 0, input_trim_end_frames: 0}, 'a whole-clip send leaves the reset in place');

  const ready = over => t.temporalInpaintSendReady({isInitialLoad: false, defaultsLoaded: true, clipMatches: true, durationSec: 5, temporalInpaint: true, ...over});
  assert.equal(ready({}), true);
  for (const blocked of [{isInitialLoad: true}, {defaultsLoaded: false}, {clipMatches: false}, {durationSec: null}, {durationSec: 0},
    {temporalInpaint: false}]) assert.equal(ready(blocked), false, JSON.stringify(blocked));

  const storage = new Map();
  const fake = {getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)};
  const held = {clip: {name: 'v.mp4', size: 10, lastModified: 3}, frames: {start: 12, end: 48}, range: {start: 0.5, end: 2}, numFrames: 121, createdAt: 5};
  t.writeHeldInpaintVideoSend(fake, held);
  assert.deepEqual(t.readHeldInpaintVideoSend(fake), held, 'a held send outlives a reload');
  t.writeHeldInpaintVideoSend(fake, {...held, frames: null, range: null, numFrames: null});
  assert.deepEqual(t.readHeldInpaintVideoSend(fake), {...held, frames: null, range: null, numFrames: null});
  for (const broken of ['{broken', JSON.stringify({...held, frames: {start: 5, end: 5}}), JSON.stringify({...held, clip: {name: 1}}),
    JSON.stringify({...held, numFrames: 0}), JSON.stringify({...held, range: {start: 2, end: 1}}), JSON.stringify({...held, createdAt: 'x'})]) {
    storage.set(t.HELD_INPAINT_VIDEO_STORAGE_KEY, broken);
    assert.equal(t.readHeldInpaintVideoSend(fake), null, broken);
  }
  t.writeHeldInpaintVideoSend(fake, null);
  assert.equal(storage.has(t.HELD_INPAINT_VIDEO_STORAGE_KEY), false);

  const announced = [];
  const store = t.createPendingMediaStore(t.memoryPendingMediaBackend(), name => announced.push(name), () => 1);
  await store.deliver(record({slot: 'inpaint.video'}));
  await store.deliver(record());
  assert.deepEqual(announced, ['inpaint_input_video_updated', 'outpaint_input_video_updated'], 'the panels keep their event names');
  assert.deepEqual((await store.take('inpaint.video')).video.frames, {start: 12, end: 48});

  const panel = name => fs.readFileSync(path.join(sourceRoot, `components/generation/${name}.tsx`), 'utf8');
  const outpaint = panel('OutpaintPanel');
  assert(outpaint.includes('usePendingMedia("outpaint.video"'));
  const loader = outpaint.slice(outpaint.indexOf('const loadVideoInput = async'), outpaint.indexOf('loadVideoInputRef.current = loadVideoInput'));
  assert(loader.includes('...OUTPAINT_VIDEO_PLACEMENT_RESET'), 'a sent clip resets the placement first');
  const outApply = outpaint.indexOf('applyPendingPatch(prev, OUTPAINT_VIDEO_PLACEMENT_RESET, queuedVideoPatch.params)');
  assert(outApply > outpaint.indexOf("searchParams.get('tab') === 'outpaint' && isMounted"), 'after the navigation reload');
  assert(outApply > outpaint.indexOf('applyPendingPatch(prev, OUTPAINT_AUDIO_PLACEMENT_RESET, queuedAudioPatch)'));
  assert(outpaint.includes('!sameClip(queuedVideoPatch.clip, clipSignatureOf(videoFile))) return;'), 'only onto the clip it came with');

  const inpaint = panel('InpaintPanel');
  assert(inpaint.includes('usePendingMedia("inpaint.video"'));
  const applyClip = inpaint.slice(inpaint.indexOf('const applyClipLength = (raw: number) => {'), inpaint.indexOf('const resetVideoMaskTimeline'));
  assert(applyClip.includes('inpaintClipPlan(raw, archCapabilities, loadedArchType)'), 'one rule for uploads and sends');
  const inApply = inpaint.indexOf('resolveInpaintVideoSend(heldVideoSend');
  assert(inApply > inpaint.indexOf("searchParams.get('tab') === 'inpaint' && isMounted"));
  assert(inApply > inpaint.indexOf('fuse_output_proj: (vid.fuse_output_proj as boolean)'), 'after the schema defaults');
  for (const handler of ['const processVideoFile', 'const handleClearVideo', 'const resetToDefault']) {
    const body = inpaint.slice(inpaint.indexOf(handler), inpaint.indexOf('\n  };', inpaint.indexOf(handler)));
    assert(body.includes('setHeldVideoSend(null)'), handler);
  }
  for (const name of ['InpaintPanel', 'OutpaintPanel', 'Txt2ImgPanel', 'Img2ImgPanel']) {
    const source = panel(name);
    assert(!/VIDEO_PENDING_KEY|localStorage\.getItem\("(in|out)paint_input_video"\)/.test(source), `${name} reads no legacy video flag`);
  }
  for (const name of ['InpaintPanel', 'OutpaintPanel']) {
    const source = panel(name);
    assert(source.includes('sendVideoToInpaint(generatedVideoPlaybackUrl || generatedVideo, { galleryId: generatedVideoGalleryId, video: resultVideoInfo() })'), `${name} sends a playable clip`);
    assert(source.includes('sendVideoToOutpaint(generatedVideoPlaybackUrl || generatedVideo, { galleryId: generatedVideoGalleryId, video: resultVideoInfo() })'), `${name} sends a playable clip`);
  }
  const helpers = fs.readFileSync(path.join(sourceRoot, 'utils/sendHelpers.ts'), 'utf8');
  assert(/function deliverVideo[\s\S]*deliverPendingMedia\(/.test(helpers));

  const viewer = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert.equal(viewer.split('<GalleryVideoSendMenu').length - 1, 2, 'desktop card and mobile bar share one video send path');
  assert(viewer.includes('<VideoPlayer') && viewer.split('\n').every((line) => !line.trimStart().startsWith('<video')), 'the gallery detail uses VideoPlayer');
  const videoSend = viewer.slice(viewer.indexOf('const sendVideoTarget'), viewer.indexOf('// Swipe gesture handlers'));
  assert(videoSend.indexOf('await send(plan.url') < videoSend.indexOf('writeInpaintParams(image, { skipEmptyPrompt: true })'),
    'panel params are written only after the send is queued');
  assert(videoSend.includes('context.captureFrame()'), 'frames are captured from the player');
});

test('review fixes: a held inpaint send waits for a model that serves temporal inpaint', () => {
  const t = loadTransfer();
  const base = {isInitialLoad: false, defaultsLoaded: true, clipMatches: true, durationSec: 5};
  // LTX-2.3 declares video constraints but refuses temporal inpaint; the hold must survive it.
  assert.equal(t.temporalInpaintSendReady({...base, temporalInpaint: false}), false);
  assert.equal(t.temporalInpaintSendReady({...base, temporalInpaint: true}), true);
  const inpaint = fs.readFileSync(path.join(sourceRoot, 'components/generation/InpaintPanel.tsx'), 'utf8');
  assert(inpaint.includes('temporalInpaint: supportsTemporalInpaint && videoConstraints != null'), 'gated on the panel gate incl. the H3 hybrid refusal');
  const gate = inpaint.indexOf('const supportsTemporalInpaint = archSupportsTemporalInpaint && !h3TemporalInpaintRefused;');
  assert(gate > 0 && gate < inpaint.indexOf('resolveInpaintVideoSend(heldVideoSend'));
});

test('review fixes: measured frame rates sample normal-speed playback only and undo display halving', () => {
  const m = load('utils/mediaTransport.ts');
  const playing = {paused: false, seeking: false, ended: false, playbackRate: 1};
  assert.equal(m.frameRateSampleAllowed(playing), true);
  for (const over of [{paused: true}, {seeking: true}, {ended: true}, {playbackRate: 2}, {playbackRate: 0.5}]) {
    assert.equal(m.frameRateSampleAllowed({...playing, ...over}), false, JSON.stringify(over));
  }
  assert.equal(m.estimateFrameRate(Array(30).fill(1 / 30)), 30);
  assert.equal(m.estimateFrameRate(Array(30).fill(1 / 30), 59.4), 60, 'a 30 Hz display presenting every 2nd frame of a 60 fps clip');
  assert.equal(m.estimateFrameRate(Array(30).fill(1001 / 30000), 59.9), 60000 / 1001);
  assert.equal(m.estimateFrameRate(Array(30).fill(1 / 24), 24.6), 24, 'decoder lookahead does not change k = 1');
  assert.equal(m.estimateFrameRate(Array(30).fill(1 / 24), 37), null, 'decoded well above the gaps without an integer k: undetermined');
  const hook = fs.readFileSync(path.join(sourceRoot, 'components/media/useMeasuredFrameRate.ts'), 'utf8');
  assert(hook.includes('frameRateSampleAllowed({ paused: el.paused, seeking: el.seeking, ended: el.ended, playbackRate: el.playbackRate })'));
  assert(hook.includes('el.addEventListener("seeking", breakRun)'), 'a seek breaks the run of consecutive frames');
});

test('review fixes: a sent clip plays its proxy and uploads the original', async () => {
  const t = loadTransfer();
  const s = loadSendTargets();
  const clip = {name: 'v_preview.mp4', size: 10, lastModified: 3};
  const other = {name: 'mine.mp4', size: 11, lastModified: 4};
  const file = {name: 'v_preview.mp4'};
  const lossless = t.sentVideoSourceFor({url: '/outputs/v_preview.mp4', video: {fps: 24, numFrames: 121, frames: null, masterUrl: '/outputs/v.mkv'}}, clip);
  assert.deepEqual(lossless, {clip, uploadUrl: '/outputs/v.mkv', fps: 24});
  assert.equal(t.videoUploadFor(lossless, file, clip), '/outputs/v.mkv', 'the request uploads the original');
  assert.equal(t.videoUploadFor(lossless, file, other), file, 'never for another clip');
  assert.equal(t.videoUploadFor(null, file, clip), file);
  assert.equal(t.videoUploadFor(lossless, null, clip), null);
  const playable = t.sentVideoSourceFor({url: '/outputs/v.mp4', video: {fps: 25, numFrames: 1, frames: null, masterUrl: '/outputs/v.mp4'}}, clip);
  assert.deepEqual(playable, {clip, uploadUrl: null, fps: 25}, 'a playable original uploads the loaded file');
  assert.equal(t.videoUploadFor(playable, file, clip), file);
  assert.deepEqual(t.sentVideoSourceFor({url: '/a.mp4', video: null}, clip), {clip, uploadUrl: null, fps: null});
  assert.equal(t.sentVideoSourceForClip(lossless, other), null);
  assert.equal(t.sentVideoSourceForClip(lossless, clip), lossless);

  const storage = new Map();
  const fake = {getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)};
  const key = t.SENT_VIDEO_SOURCE_STORAGE_KEYS.inpaint;
  t.writeSentVideoSource(fake, key, lossless);
  assert.deepEqual(t.readSentVideoSource(fake, key), lossless, 'survives a reload with the restored clip');
  t.writeSentVideoSource(fake, key, null);
  assert.equal(storage.has(key), false);
  storage.set(key, JSON.stringify({clip: {name: 1}, uploadUrl: 'x'}));
  assert.equal(t.readSentVideoSource(fake, key), null);

  assert.equal(t.frameRateMismatchNote(24, 24), null);
  assert.equal(t.frameRateMismatchNote(null, 24), null);
  assert.match(t.frameRateMismatchNote(30000 / 1001, 24), /runs at 29\.97 fps; this panel converts frames to time at 24 fps/);
  assert(!t.frameRateMismatchNote(30000 / 1001, 24).includes('Frame numbers'), 'no frame-number claim without the sent frame count');
  assert.match(t.frameRateMismatchNote(30000 / 1001, 24, true), /Frame numbers are the clip's frames\.$/);

  const target = s.videoSendTargets(null, null).find(x => x.id === 'inpaint_range');
  const plan = s.buildVideoSend(target, {range: {start: 0.5, end: 2}, currentTime: 0},
    {galleryId: 1, playableUrl: '/outputs/v_preview.mp4', masterUrl: '/outputs/v.mkv', fps: 24, numFrames: 121, duration: 121 / 24}).plan;
  assert.deepEqual([plan.url, plan.masterUrl], ['/outputs/v_preview.mp4', '/outputs/v.mkv']);

  const read = name => fs.readFileSync(path.join(sourceRoot, name), 'utf8');
  const viewer = read('components/viewer/ImageGrid.tsx');
  assert(viewer.includes('frames: plan.frames, masterUrl: plan.masterUrl'));
  assert(!viewer.includes('Every target sends the video'), 'the note is factual for Txt2Img and frame targets');
  for (const [name, key] of [['InpaintPanel', 'inpaint'], ['OutpaintPanel', 'outpaint']]) {
    const panel = read(`components/generation/${name}.tsx`);
    assert(panel.includes('inputVideo: videoUploadFor(sentVideoSource, videoFile, clipSignatureOf(videoFile)) ?? videoFile'), name);
    assert(panel.includes(`SENT_VIDEO_SOURCE_STORAGE_KEYS.${key}`), name);
    assert(panel.includes('masterUrl: generatedVideo'), `${name} result buttons upload the original`);
    assert(panel.includes('Plays the browser-playable copy; generation uploads the original file'), name);
    for (const handler of ['const processVideoFile', 'const handleClearVideo']) {
      const body = panel.slice(panel.indexOf(handler), panel.indexOf('\n  };', panel.indexOf(handler)));
      assert(body.includes('++videoInputRunSeqRef.current') && body.includes('setSentVideoSource(null)'), `${name} ${handler}`);
    }
    const handler = panel.slice(panel.indexOf(`usePendingMedia("${key}.video"`), panel.indexOf('loadVideoInputRef.current(file)', panel.indexOf(`usePendingMedia("${key}.video"`)));
    assert(handler.includes('const send = ++videoSendSeqRef.current;') && handler.includes('send !== videoSendSeqRef.current || input !== videoInputRunSeqRef.current'),
      `${name}: a later send, upload or Clear supersedes a send in flight`);
  }
  assert(read('utils/videoFrameGrabber.ts').includes('const key = quantize(time, options?.fps ?? undefined);'), 'one cache key per frame');

  const originalFetch = globalThis.fetch;
  const sent = [];
  const client = {get: async () => ({data: {loaded: true, model_info: {type: 'minimax_h3', generation_parameter_architectures: generationPolicyFixture.policy}}}),
    interceptors: {request: {use() {}}, response: {use() {}}}, async post(url, body) { sent.push(body); return {data: {success: true}}; }};
  const api = load('utils/api.ts', {axios: {default: {create: () => client}}, './websocket': {},
    './attentionSettings': {resolveSparseAttention: x => x ?? '', resolveGlobalAttentionType: x => x ?? 'normal',
      resolveGlobalAttentionImpl: x => x ?? 'conduit', resolveGlobalAttentionMethod: x => x ?? 'normal'}, './trainingCapabilities': {}});
  try {
    globalThis.fetch = async () => ({ok: false, status: 404, blob: async () => new Blob(['<html>not found</html>'])});
    await assert.rejects(api.generateInpaintVideo({prompt: 'x', regenerate_start_frame: 1, regenerate_end_frame: 5}, '/outputs/gone.mkv'), /HTTP 404/);
    await assert.rejects(api.generateOutpaintVideo({prompt: 'x'}, '/outputs/gone.mkv', undefined, []), /HTTP 404/);
    assert.equal(sent.length, 0, 'an error page is never uploaded');
    globalThis.fetch = async () => ({ok: true, status: 200, blob: async () => new Blob(['clip'])});
    await api.generateInpaintVideo({prompt: 'x', regenerate_start_frame: 1, regenerate_end_frame: 5}, '/outputs/v.mkv');
    assert.equal(await sent.at(-1).get('video').text(), 'clip');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('re-review: mixed presented-frame gaps leave the rate undetermined', () => {
  const m = load('utils/mediaTransport.ts');
  // 120 fps on a 50 Hz display: 2- and 3-frame gaps alternate (the 3-frame ones sit at 1.5x the shortest).
  const mixed = Array.from({length: 50}, (_, i) => (i % 5 < 3 ? 2 / 120 : 3 / 120 - 1e-9));
  assert.equal(m.estimateFrameRate(mixed, 119.5), null);
  assert.equal(m.estimateFrameRate(mixed), 50, 'without a decoded count the gaps are all there is');
  // 144 fps on 60 Hz with only the 2-frame gaps kept: k = 2 gives 144, not a standard rate.
  assert.equal(m.estimateFrameRate(Array(30).fill(2 / 144), 143), null);
  assert.equal(m.estimateFrameRate(Array(30).fill(1 / 30), 59.4), 60, 'a corrected standard rate is still returned');
});

test('re-review: a video send survives an unmount mid-load and keeps its original and trims', async () => {
  const {hookHarness} = require('./test-hook-harness.cjs');
  const originalWindow = global.window;
  global.window = new EventTarget();
  try {
    let t;
    const make = () => hookHarness(react => {
      t = loadTransfer(react);
      return (slot, onRecord, store) => t.usePendingMedia(slot, onRecord, store);
    });
    const tick = () => new Promise(resolve => setImmediate(resolve));
    let h = make();
    const store = t.createPendingMediaStore(t.memoryPendingMediaBackend(), () => {}, () => 1000);
    const record = {slot: 'inpaint.video', kind: 'video', url: '/outputs/v_preview.mp4', galleryId: 1, range: null, point: null,
      intent: 'inpaint_whole', arch: null, params: {}, lyrics: null, video: {fps: 24, numFrames: 121, frames: null, masterUrl: '/outputs/v.mkv'}, createdAt: 1};
    await store.deliver(record);
    let release;
    h.render('inpaint.video', (r, receiver) => new Promise(resolve => { release = () => resolve(receiver.isMounted() ? undefined : 'restore'); }), store);
    await tick();
    h.unmount();
    release();
    await tick();
    const later = [];
    h = make();
    h.render('inpaint.video', r => { later.push(r.url); }, store);
    await tick();
    assert.deepEqual(later, ['/outputs/v_preview.mp4'], 'an unmount during the load puts the record back');
    h.unmount();
    await store.deliver(record);
    h = make();
    h.render('inpaint.video', () => undefined, store);
    await tick();
    h.unmount();
    assert.equal(await store.take('inpaint.video'), null, 'a handled record is consumed');
  } finally {
    global.window = originalWindow;
  }

  const t = loadTransfer();
  const storage = new Map();
  const fake = {getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)};
  const held = {clip: {name: 'v.mp4', size: 1, lastModified: 2}, params: {input_offset_frames: 0, input_trim_start_frames: 12, input_trim_end_frames: 73},
    clipFrames: 121, createdAt: 3};
  t.writeHeldOutpaintVideoPatch(fake, held);
  assert.deepEqual(t.readHeldOutpaintVideoPatch(fake), held, 'the Outpaint patch outlives an unmount or reload');
  storage.set(t.HELD_OUTPAINT_VIDEO_STORAGE_KEY, JSON.stringify({...held, params: {input_trim_start_frames: -1, prompt: 'x'}}));
  assert.deepEqual(t.readHeldOutpaintVideoPatch(fake).params, {}, 'only placement keys with whole frames');
  storage.set(t.HELD_OUTPAINT_VIDEO_STORAGE_KEY, JSON.stringify({...held, clipFrames: 0}));
  assert.equal(t.readHeldOutpaintVideoPatch(fake), null);
  t.writeHeldOutpaintVideoPatch(fake, null);
  assert.equal(storage.has(t.HELD_OUTPAINT_VIDEO_STORAGE_KEY), false);
  assert.equal(t.sameClip(held.clip, {...held.clip}), true);
  assert.equal(t.sameClip(held.clip, {...held.clip, lastModified: 9}), false);

  for (const [name, slot, setters] of [['InpaintPanel', 'inpaint.video', ['setSentVideoSource(', 'setHeldVideoSend(']],
    ['OutpaintPanel', 'outpaint.video', ['setSentVideoSource(', 'setQueuedVideoPatch(']]]) {
    const panel = fs.readFileSync(path.join(sourceRoot, `components/generation/${name}.tsx`), 'utf8');
    const start = panel.indexOf(`usePendingMedia("${slot}", async (record, receiver) => {`);
    assert(start > 0, name);
    const body = panel.slice(start, panel.indexOf('\n  });', start));
    const load = body.indexOf('await loadVideoInputRef.current(file)');
    for (const setter of setters) assert(body.indexOf(setter) > 0 && body.indexOf(setter) < load, `${name}: ${setter} is persisted before the load`);
    assert(body.includes('return receiver.isMounted() ? undefined : "restore";'), `${name}: an unmount mid-load restores the record`);
    assert(body.includes('if (!receiver.isMounted()) return "restore";'), `${name}: an unmount during the fetch restores the record`);
  }
  const outpaint = fs.readFileSync(path.join(sourceRoot, 'components/generation/OutpaintPanel.tsx'), 'utf8');
  assert(outpaint.includes('!sameClip(queuedVideoPatch.clip, clipSignatureOf(videoFile))'), 'the patch applies to its clip after a remount too');
});

test('result feed and panel previews carry the gallery id of a generation result', () => {
  const g = load('utils/galleryLink.ts');
  assert.deepEqual([g.galleryIdOf(7), g.galleryIdOf('12'), g.galleryIdOf(' 3 '), g.galleryIdOf(0), g.galleryIdOf(-1), g.galleryIdOf(1.5),
    g.galleryIdOf('1e3'), g.galleryIdOf(null), g.galleryIdOf(Number.MAX_SAFE_INTEGER + 1)], [7, 12, 3, null, null, null, null, null, null]);
  assert.deepEqual([g.resultGalleryId({image: {id: 41}}), g.resultGalleryId({filename: 'skip.png'}), g.resultGalleryId({latent_id: 'l'}),
    g.resultGalleryId(null)], [41, null, null, null]);
  assert.equal(g.galleryDetailHref(41), '/gallery?image=41');

  const x = load('utils/externalGenerations.ts');
  const completed = (media_kind, result) => ({media_kind, result});
  assert.equal(x.externalMediaResult(completed('audio', {image_id: 5}), {id: 5, filename: 's.flac', is_audio: true}).galleryId, 5);
  assert.equal(x.externalMediaResult(completed('video', {image_id: 6}), {filename: 'v.mp4', is_video: true}).galleryId, 6,
    'the event id stands in for a record without one');
  assert.equal(x.externalMediaResult(completed('audio', {filename: 's.flac', image_id: 9}), null).galleryId, 9);
  assert.equal(x.externalMediaResult(completed('image', {filename: 'a.png'}), null).galleryId, null);

  const storage = new Map();
  const old = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', {configurable: true, value: {
    getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)}});
  try {
    const p = load('utils/previewStorage.ts');
    const keys = p.previewStorageKeys('txt2img_preview');
    p.saveAudioPreview(keys, {url: '/outputs/s.flac', info: {duration: 30}, galleryId: 41});
    assert.equal(p.loadAudioPreview(keys).galleryId, 41);
    p.saveVideoPreview(keys, {url: '/outputs/v.mp4', info: null});
    assert.equal(p.loadVideoPreview(keys).galleryId, null, 'a preview stored without an id loads as null');
    storage.set(keys.video, JSON.stringify({url: '/outputs/v.mp4', info: null, galleryId: 'x'}));
    assert.equal(p.loadVideoPreview(keys).galleryId, null);
  } finally {
    if (old) Object.defineProperty(globalThis, 'localStorage', old);
    else delete globalThis.localStorage;
  }

  const processor = fs.readFileSync(path.join(sourceRoot, 'components/generation/GenerationQueueProcessor.tsx'), 'utf8');
  const feedEntries = processor.match(/appendResult\(\{ url[\s\S]*?\}\)/g);
  assert(feedEntries.length >= 9);
  for (const entry of feedEntries) assert(entry.includes('galleryId'), `feed entry without its id: ${entry}`);
  const context = fs.readFileSync(path.join(sourceRoot, 'contexts/GenerationQueueContext.tsx'), 'utf8');
  assert(context.includes('galleryId: media.galleryId });'), 'external results fill the feed id');
  const page = fs.readFileSync(path.join(sourceRoot, 'app/generate/page.tsx'), 'utf8');
  assert(page.includes('galleryId: entry.galleryId'), 'the floating gallery receives the feed id');
});

test('compact players read peaks from the server for gallery rows and fall back to a browser decode, then a bare timeline', () => {
  const p = load('components/media/peaksSource.ts', {'../../utils/api': {getAudioPeaks() { throw new Error('not fetched'); }}});
  const limits = {maxBuckets: 8192, overviewBuckets: 2048};
  assert.deepEqual(p.peaksSourcePlan({imageId: 4, url: '/outputs/s.flac', serverLimits: limits}), ['server', 'client', 'duration']);
  assert.equal(p.peaksSourcePlan({imageId: 4, url: '/outputs/s.flac', serverLimits: undefined}), null, 'a gallery row waits for the limits');
  assert.deepEqual(p.peaksSourcePlan({imageId: 4, url: '/outputs/s.flac', serverLimits: null}), ['client', 'duration']);
  assert.deepEqual(p.peaksSourcePlan({imageId: null, url: '/outputs/s.flac', serverLimits: undefined}), ['client', 'duration']);
  assert.deepEqual(p.peaksSourcePlan({imageId: null, url: null, serverLimits: limits}), ['duration']);

  const player = fs.readFileSync(path.join(sourceRoot, 'components/media/AudioPlayer.tsx'), 'utf8');
  assert(player.includes('url: tile ? null : src'), 'tiles never decode in the browser');
  assert(player.includes('if (state.status === "error" && !full) {'), 'a failed source moves to the next one outside the gallery detail');
  assert(player.includes('const attempt = failures.plan === plan ? failures.count : 0;'), 'a new source plan starts at its first source');
});

test('studio clip peaks: power-of-two buckets, a shared bounded fetcher, pooled decodes and column reduction', async () => {
  const s = load('components/studio/studioPeaks.ts', {'../../utils/api': {getAudioPeaks() { throw new Error('inject the fetcher'); }}});
  assert.deepEqual(s.planClipPeaks({sourceIn: 2, duration: 4, widthCss: 300, dpr: 2, maxBuckets: 8192}),
    {start: 2, end: 6, viewStart: 2, viewEnd: 6, buckets: 1024, canvasWidth: 600});
  assert.deepEqual(s.planClipPeaks({sourceIn: 0, duration: 6, widthCss: 300, dpr: 2, maxBuckets: 8192, mediaDuration: 3}),
    {start: 0, end: 3, viewStart: 0, viewEnd: 6, buckets: 512, canvasWidth: 600}, 'a clip longer than its media fetches the media part only');
  assert.equal(s.planClipPeaks({sourceIn: 2, duration: 4, widthCss: 301, dpr: 2, maxBuckets: 8192}).buckets, 1024, 'small zoom steps reuse the request');
  assert.equal(s.planClipPeaks({sourceIn: 0, duration: 4, widthCss: 5000, dpr: 2, maxBuckets: 8192}).buckets, 8192);
  assert.equal(s.planClipPeaks({sourceIn: 0, duration: 4, widthCss: 5000, dpr: 2, maxBuckets: 8192}).canvasWidth, s.STUDIO_WAVE_MAX_CANVAS);
  assert.equal(s.planClipPeaks({sourceIn: 0, duration: 4, widthCss: 2, dpr: 1, maxBuckets: 8192}).buckets, s.STUDIO_PEAKS_MIN_BUCKETS);
  assert.equal(s.planClipPeaks({sourceIn: 8, duration: 4, widthCss: 100, dpr: 1, maxBuckets: 8192, mediaDuration: 10}).end, 10);
  assert.equal(s.planClipPeaks({sourceIn: 10, duration: 4, widthCss: 100, dpr: 1, maxBuckets: 8192, mediaDuration: 10}), null);
  assert.equal(s.planClipPeaks({sourceIn: 0, duration: 4, widthCss: 0, dpr: 1, maxBuckets: 8192}), null);

  const calls = [];
  const fetcher = (id, query, signal) => new Promise((resolve, reject) => {
    calls.push({id, query, signal, resolve});
    signal.addEventListener('abort', () => reject(Object.assign(new Error('canceled'), {name: 'CanceledError'})));
  });
  const fetchPeaks = s.createPeaksFetchScheduler(fetcher, {maxConcurrent: 2, cacheSize: 4});
  const q = n => ({start: n, end: n + 1, buckets: 64, channels: 'merged'});
  const settle = () => new Promise(r => setImmediate(r));
  const a1 = fetchPeaks(1, q(0)), a2 = fetchPeaks(1, q(0));
  const b = fetchPeaks(1, q(1)), c = fetchPeaks(2, q(0));
  await settle();
  assert.equal(calls.length, 2, 'identical queries share one request; at most two run');
  calls[0].resolve('A');
  assert.deepEqual([await a1, await a2], ['A', 'A']);
  await settle();
  assert.equal(calls.length, 3, 'a finished request frees a slot for the queued one');
  assert.equal(await fetchPeaks(1, q(0)), 'A', 'cached');
  assert.equal(calls.length, 3);
  calls[1].resolve('B'); calls[2].resolve('C');
  assert.deepEqual([await b, await c], ['B', 'C']);

  const held = [fetchPeaks(3, q(0)), fetchPeaks(3, q(1))];
  await settle();
  const queuedAbort = new AbortController();
  const queued = fetchPeaks(3, q(2), queuedAbort.signal);
  queuedAbort.abort();
  await assert.rejects(queued, {name: 'AbortError'});
  calls[3].resolve('D'); calls[4].resolve('E');
  await Promise.all(held);
  await settle();
  assert.equal(calls.length, 5, 'a request aborted while queued is never sent');

  const one = new AbortController(), two = new AbortController();
  const w1 = fetchPeaks(4, q(0), one.signal), w2 = fetchPeaks(4, q(0), two.signal);
  await settle();
  one.abort();
  await assert.rejects(w1, {name: 'AbortError'});
  assert.equal(calls[5].signal.aborted, false, 'another caller still waits');
  two.abort();
  await assert.rejects(w2, {name: 'AbortError'});
  assert.equal(calls[5].signal.aborted, true, 'the last caller leaving aborts the request');
  assert.equal(calls[5].query.buckets, 64);

  const disposed = [];
  const pool = s.createKeyedPool(key => ({key}), v => disposed.push(v.key), 1);
  const x1 = pool.acquire('x'), x2 = pool.acquire('x');
  assert.equal(x1.value, x2.value);
  x1.release(); x1.release(); x2.release();
  const y = pool.acquire('y'); y.release();
  assert.deepEqual(disposed, ['x'], 'idle values beyond the capacity are disposed, oldest first');
  assert.equal(pool.size, 1);
  const z = pool.acquire('z');
  pool.clear();
  assert.deepEqual(disposed, ['x', 'y'], 'clear disposes idle values now');
  assert.equal(pool.size, 1);
  z.release();
  assert.deepEqual(disposed, ['x', 'y', 'z'], 'and held ones when their last holder releases them');
  assert.equal(pool.size, 0);

  const limiter = s.createConcurrencyLimiter(1);
  let loads = 0;
  const limited = s.withLoadLimit({origin: 'client', maxBuckets: Infinity, load: async () => { loads++; return {duration: 1}; },
    peek: () => null, request: async () => null, overview: () => null, dispose() {}}, limiter);
  assert.equal(limited.load(), limited.load());
  await limited.load();
  assert.equal(loads, 1);

  const peaks = {kind: 'peaks', start: 0, end: 4, buckets: 4, min: [Float32Array.from([-0.1, -0.2, NaN, -0.4])], max: [Float32Array.from([0.1, 0.2, NaN, 0.4])]};
  const overview = {kind: 'peaks', start: 0, end: 8, buckets: 2, min: [Float32Array.from([-0.9, -0.8])], max: [Float32Array.from([0.9, 0.8])]};
  const cols = s.clipPeakColumns([peaks, overview], 1, 3, 2);
  assert.deepEqual([...cols.min].map(v => +v.toFixed(2)), [-0.2, -0.9], 'an empty bucket falls through to the next block');
  assert.deepEqual([...cols.max].map(v => +v.toFixed(2)), [0.2, 0.9]);
  const samples = {kind: 'samples', start: 0, sampleRate: 4, data: [Float32Array.from([0, 0.5, -0.5, 0.25])]};
  assert.deepEqual([...s.clipPeakColumns([samples], 0, 1, 2).min], [-0.5, -0.5]);
  assert(Number.isNaN(s.clipPeakColumns([peaks], 5, 6, 1).min[0]));
  const tail = s.clipPeakColumns([peaks], 0, 8, 4);
  assert(Number.isFinite(tail.min[0]) && Number.isNaN(tail.min[2]) && Number.isNaN(tail.min[3]), 'columns past the media end stay empty');

  const p = load('components/media/peaksSource.ts', {'../../utils/api': {getAudioPeaks() { throw new Error('not fetched'); }}});
  const pcm = Float32Array.from({length: 4800}, (_, i) => Math.sin(i / 7) * (i < 2400 ? 0.5 : 0.25));
  const decode = async () => ({numberOfChannels: 1, sampleRate: 48000, duration: 0.1, getChannelData: () => pcm});
  const full = p.clientPeaksSource(new Blob([new Uint8Array(4)]), {decode});
  const lean = p.clientPeaksSource(new Blob([new Uint8Array(4)]), {decode, peaksOnly: true});
  await Promise.all([full.load(), lean.load()]);
  const coarse = {start: 0, end: 0.1, buckets: 10, channels: 'merged'};
  assert.deepEqual([...lean.peek(coarse).max[0]], [...full.peek(coarse).max[0]], 'peaks-only serves the same columns from the levels');
  const fine = lean.peek({start: 0, end: 0.001, buckets: 100, channels: 'merged'});
  assert.equal(fine.kind, 'peaks', 'no raw-sample blocks without the PCM');
  assert(Number.isFinite(fine.max[0][0]) && fine.max[0][0] <= 0.5);

  const studio = fs.readFileSync(path.join(sourceRoot, 'components/studio/StudioWorkspace.tsx'), 'utf8');
  assert(!studio.includes('styles.waveform'), 'the CSS placeholder is gone');
  assert(studio.includes('<StudioClipWaveform'));
  assert(studio.includes('useEffect(() => releaseStudioDecodes, [project.id]);'), 'decodes are freed on unmount and project change');
  const waveform = fs.readFileSync(path.join(sourceRoot, 'components/studio/StudioClipWaveform.tsx'), 'utf8');
  assert(waveform.includes('clientPeaksSource(url, { peaksOnly: true })'));

  const strip = fs.readFileSync(path.join(sourceRoot, 'components/common/FloatingGallery.tsx'), 'utf8');
  assert(strip.includes('key={`${image.galleryId ?? ""}|${image.timestamp}|${image.url}`}'), 'tiles keep their identity when the strip shifts');
  const grid = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  const count = needle => grid.split(needle).length - 1;
  assert.equal(count('currentIndex >= 0 && currentIndex < filteredImages.length - 1'), count('currentIndex < filteredImages.length - 1'),
    'next never opens the first row for a linked item outside the list');
  assert.equal(count('currentIndex < filteredImages.length - 1'), 3);
  assert(grid.includes('if (linkedImageId != null) router.replace("/gallery", { scroll: false });'));
});

test('send menu shows the loaded model\'s targets first and other models behind a disclosure', () => {
  const stub = {'@/lib/utils': {cn: (...a) => a.filter(Boolean).join(' ')}, '@/components/common/Button': () => null,
    'lucide-react': {ChevronDown: () => null, Download: () => null, Send: () => null}};
  const {partitionSendTargets} = load('components/media/MediaSendMenu.tsx', stub);
  const t = (id, sublabel, sublabelMismatch) => ({id, panel: 'img2img', label: id, sublabel, sublabelMismatch, note: null});
  const loaded = [t('ace_rerender', 'ACE Music V1 Flash', false), t('acestep_cover', 'ACE-Step 1.5', true), t('studio', null, false)];
  const split = partitionSendTargets(loaded);
  assert.deepEqual(split.primary.map((x) => x.id), ['ace_rerender', 'studio']);
  assert.deepEqual(split.others.map((x) => x.id), ['acestep_cover']);
  const noAudioModel = [t('acestep_cover', 'ACE-Step 1.5', true), t('ace_rerender', 'ACE Music V1 Flash', true), t('studio', null, false)];
  assert.deepEqual(partitionSendTargets(noAudioModel).others, [], 'nothing is hidden when no listed model is loaded');
  const grid = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert.equal(grid.split('{!isSelectedAudio && !isSelectedVideo && (').length - 1, 2, 'the Image box is for images only (desktop and mobile)');
  assert(!grid.includes('the Image box does not apply') && !grid.includes('whatever the Image box says'));
});

test('fitted audio player splits the measured lanes body by the shown lanes and keeps minimums', () => {
  const l = load('utils/mediaPlayerLayout.ts');
  const chrome = (items) => l.TIMELINE_RULER_PX + l.TIMELINE_SCROLLBAR_PX + l.TIMELINE_BODY_GAP_PX * (items - 1);
  const sum = (h) => h.waveform + h.spectrogram + h.loudness;
  const all = l.allocateAudioLaneHeights(524, {spectrogram: true, loudness: true});
  assert.equal(sum(all), 524 - chrome(4), 'the lanes take the whole body');
  assert(all.waveform > all.spectrogram && all.spectrogram > all.loudness);
  assert.deepEqual(all, {waveform: 231, spectrogram: 147, loudness: 98});
  const wave = l.allocateAudioLaneHeights(524, {spectrogram: false, loudness: false});
  assert.deepEqual(wave, {waveform: 524 - chrome(2), spectrogram: 0, loudness: 0}, 'hidden lanes get nothing');
  const loud = l.allocateAudioLaneHeights(524.9, {spectrogram: false, loudness: true});
  assert.equal(loud.spectrogram, 0);
  assert.equal(sum(loud), 524 - chrome(3), 'fractional heights are floored');
  assert.deepEqual(l.allocateAudioLaneHeights(120, {spectrogram: true, loudness: true}), l.AUDIO_LANE_MIN_PX, 'a short body keeps the minimums and scrolls');
  assert.deepEqual(l.allocateAudioLaneHeights(0, {spectrogram: false, loudness: true}), {waveform: 64, spectrogram: 0, loudness: 32});
  for (let body = 100; body <= 1200; body += 37) {
    const h = l.allocateAudioLaneHeights(body, {spectrogram: true, loudness: true});
    assert(h.waveform >= 64 && h.spectrogram >= 48 && h.loudness >= 32, `minimums at ${body}`);
    if (body - chrome(4) >= 144) assert.equal(sum(h), body - chrome(4), `exact fill at ${body}`);
  }
  assert.equal(l.audioInfoPlacement(1400, true), 'side');
  assert.equal(l.audioInfoPlacement(l.AUDIO_INFO_SIDE_MIN_WIDTH, true), 'side');
  assert.equal(l.audioInfoPlacement(l.AUDIO_INFO_SIDE_MIN_WIDTH - 1, true), 'tabs');
  assert.equal(l.audioInfoPlacement(1400, false), 'none');

  const timeline = fs.readFileSync(path.join(sourceRoot, 'components/media/WaveformTimeline.tsx'), 'utf8');
  assert(timeline.includes('style={{ height: TIMELINE_SCROLLBAR_PX }}') && timeline.includes('const DEFAULT_RULER = TIMELINE_RULER_PX;'),
    'the timeline draws with the sizes the allocation subtracts');
  const player = fs.readFileSync(path.join(sourceRoot, 'components/media/AudioPlayer.tsx'), 'utf8');
  assert(player.includes('spectrogram: showSpectrogram, loudness: showLoudness, edits: editsLaneHeight, harmony: showHarmony ? HARMONY_LANE_PX : 0,'));
  assert(player.includes('height={laneHeights.spectrogram}') && player.includes('height={laneHeights.loudness}'));

  const withEdits = l.allocateAudioLaneHeights(524, {spectrogram: true, loudness: true, edits: 44});
  assert.equal(sum(withEdits) + 44, 524 - chrome(5), 'the fixed edits lane and its gap come off before the weighted split');
  assert.deepEqual(l.allocateAudioLaneHeights(524, {spectrogram: true, loudness: true, edits: 0}), all, 'edits 0 = no lane');
  assert.deepEqual(l.allocateAudioLaneHeights(120, {spectrogram: true, loudness: true, edits: 44}), l.AUDIO_LANE_MIN_PX);
  const withHarmony = l.allocateAudioLaneHeights(524, {spectrogram: true, loudness: true, edits: 44, harmony: 46});
  assert.equal(sum(withHarmony) + 44 + 46, 524 - chrome(6), 'the harmony lane is a second fixed lane');
  assert.deepEqual(l.allocateAudioLaneHeights(524, {spectrogram: true, loudness: true, harmony: 0}), all, 'harmony 0 = no lane');
});

test('audio edit history: rows newest first, capped with an aggregate row, no guessed spans', () => {
  const h = load('utils/audioEditHistory.ts');
  const entry = (image_id, depth, regions, extra = {}) => ({image_id, depth, generation_type: 'aud2aud', operation: `op${image_id}`,
    created_at: null, exact: true, recorded: true, placed: true, regions, inputs: [], ...extra});
  const r = (start, end, role = 'regenerated') => ({start, end, role});
  const edits = [
    entry(910009, 0, [r(20, 131.24)]),
    entry(910008, 1, [r(0, 8), r(8, 10, 'rerendered')]),
    entry(910007, 2, [], {exact: false, recorded: false}),
    entry(910006, 3, [r(1, 2)], {placed: false}),
    entry(910005, 4, [r(2, 3)]),
    entry(910004, 5, [r(3, 4)], {exact: false}),
    entry(910003, 6, [r(4, 5)]),
  ];
  const history = {image_id: 910009, duration: 131.2, edits: [...edits].reverse(), origin: {image_id: 910001, generation_type: 'txt2aud'}, complete: true};
  assert.equal(h.audioEditHasSpans(history), true);
  assert.equal(h.audioEditHasSpans({...history, edits: [edits[2], edits[3]]}), false, 'unplaced or empty edits draw nothing');
  assert.equal(h.audioEditHasSpans(null), false);

  const rows = h.audioEditRows(history.edits, 'all');
  assert.equal(rows.length, h.AUDIO_EDIT_MAX_ROWS);
  assert.deepEqual(rows.map((row) => row.depth), [0, 1, 4, 5]);
  assert.equal(rows[3].aggregated, 2);
  assert.deepEqual(rows[3].spans.map((span) => span.entry.image_id), [910003, 910004], 'older spans first so newer draw on top');
  assert.equal(h.formatAudioEditRow(rows[3]).split('\n')[0], '2 earlier edits:');
  assert.equal(h.audioEditRows(history.edits.slice(0, 3), 'all').every((row) => row.aggregated === 0), true);
  assert.deepEqual(h.audioEditRows(history.edits, 'current').map((row) => row.entries[0].image_id), [910009]);

  assert.equal(h.formatAudioEditSpan(rows[0].spans[0]), '#910009 op910009 20.00–131.24 s regenerated');
  assert.equal(h.formatAudioEditSpan(rows[3].spans[1]), '#910004 op910004 3.00–4.00 s regenerated (approximate)');
  assert.deepEqual(h.audioEditNotes(history.edits, 'all'), [
    '#910007 op910007: range not recorded',
    '#910006 op910006: range not placed (a later edit did not record the audio it kept)',
  ]);
  assert.deepEqual(h.audioEditNotes(history.edits, 'current'), []);
  assert.deepEqual(h.audioEditNotes([entry(910002, 1, [], {exact: false})], 'all'),
    ['#910002 op910002: no spans remain in this item'], 'a recorded range replaced by later edits is not "not recorded"');
  const legend = h.audioEditLegend({...history, complete: false}, 'all');
  assert(legend.includes('Origin: #910001 txt2aud') && legend.includes('Lineage incomplete') && legend.includes('#910007 op910007: range not recorded'));

  assert.deepEqual(h.audioEditCurrentRegions(history.edits), [r(20, 131.24)]);
  assert.deepEqual(h.audioEditSelection(r(20, 131.24), 131.2), {start: 20, end: 131.2}, 'a click selects the span within the item');
  assert.equal(h.audioEditSelection(r(140, 150), 131.2), null);
  assert.equal(h.audioEditLaneHeight(0), h.audioEditLaneHeight(1));
  assert(h.audioEditLaneHeight(4) <= 48, 'the lane stays small at the row cap');

  const player = fs.readFileSync(path.join(sourceRoot, 'components/media/AudioPlayer.tsx'), 'utf8');
  assert(player.includes('useAudioEditHistory(full ? imageId : null)'), 'only the gallery detail (a gallery id) fetches the history');
  assert(player.includes('regions={editTint}'), 'the current edit is tinted on the waveform');
});

test('audio edit history: a hovered span overlays what its edit took in', () => {
  const h = load('utils/audioEditHistory.ts');
  const input = (start, end, kind, direction = null) => ({start, end, kind, direction});
  const entry = (image_id, operation, regions, inputs) => ({image_id, depth: 0, generation_type: 'aud2aud', operation,
    created_at: null, exact: true, recorded: true, placed: true, regions, inputs});
  const span = (e, i = 0) => ({...e.regions[i], entry: e});
  const rerender = entry(12884, 'rerender', [{start: 20, end: 30, role: 'rerendered'}],
    [input(9.76, 20, 'held'), input(30, 40.24, 'held'), input(20, 20.64, 'blend', 'to_new'), input(29.36, 30, 'blend', 'to_old')]);
  const retake = entry(910011, 'retake', [{start: 30, end: 120, role: 'regenerated'}],
    [input(0, 30, 'read'), input(19.76, 30, 'held'), input(29.9, 30, 'blend', 'to_new')]);
  const intro = entry(910012, 'extend_backward', [{start: 0, end: 13.76, role: 'regenerated'}],
    [input(13.12, 13.76, 'blend', 'to_old'), input(13.76, 24, 'held'), input(11.76, 15.76, 'scored')]);

  const o = h.audioEditHoverOverlays(span(rerender));
  assert.deepEqual(o[0], {start: 20, end: 30, style: 'fill', rgb: h.AUDIO_EDIT_ROLE_RGB.rerendered, alpha: o[0].alpha}, 'own spans first');
  assert(o[0].alpha > 0.1, 'stronger than the normal 0.10 tint');
  assert.deepEqual(o.filter((x) => x.style === 'hatch').map((x) => [x.start, x.end]), [[9.76, 20], [30, 40.24]]);
  const blends = o.filter((x) => x.style === 'gradient');
  assert.deepEqual(blends.map((x) => x.opaqueAt), ['end', 'start'], 'to_new: colour at the end; to_old: colour at the start');
  assert(blends.every((x) => x.rgb === h.AUDIO_EDIT_ROLE_RGB.rerendered && x.alpha > o[0].alpha));
  const bar = h.audioEditHoverOverlays(span(retake)).find((x) => x.style === 'bar');
  assert.deepEqual([bar.start, bar.end], [0, 30]);
  assert(!Object.values(h.AUDIO_EDIT_ROLE_RGB).includes(bar.rgb), 'read is not amber or cyan');
  assert.deepEqual(h.audioEditHoverOverlays(span(intro)).filter((x) => x.style === 'outline').map((x) => [x.start, x.end]), [[11.76, 15.76]]);
  assert.equal(h.audioEditHoverOverlays(span({...intro, inputs: [input(2, 3, 'blend')]})).at(-1).opaqueAt, undefined);
  assert.equal(h.audioEditHoverOverlays(span({...intro, inputs: undefined})).length, 1, 'a response without inputs draws only the spans');

  assert.deepEqual(h.formatAudioEditSpanTooltip(span(retake)).split('\n'), [
    '#910011 retake 30.00–120.00 s regenerated',
    'held 19.76–30.00 s (old audio kept fixed)',
    'read 0.00–30.00 s (read by the language model)',
    'blend 29.90–30.00 s (old to new)',
  ]);
  assert.deepEqual(h.audioEditInputLines(rerender), [
    'held 9.76–20.00 s, 30.00–40.24 s (old audio kept fixed)',
    'blend 20.00–20.64 s (old to new), 29.36–30.00 s (new to old)',
  ]);
  assert.equal(h.audioEditInputLines(intro).at(-1), 'scored 11.76–15.76 s (ranked the intro candidates)');
  assert.deepEqual(h.audioEditInputLines(entry(1, 'x', [], [input(5, 5, 'held')])), [], 'empty inputs are dropped');
  assert.deepEqual(h.audioEditInputLines({...entry(2, 'regenerate', [], [input(0, 12, 'read')]), exact: false}),
    ['read 0.00–12.00 s (read by the language model) (approximate)']);
  const legend = h.audioEditLegend({image_id: 910011, duration: 120, edits: [retake], origin: null, complete: true}, 'all');
  assert(['held', 'read by the language model', 'blend', 'scored'].every((word) => legend.includes(word)));

  const player = fs.readFileSync(path.join(sourceRoot, 'components/media/AudioPlayer.tsx'), 'utf8');
  assert(player.includes('overlays={editOverlays}') && player.includes('onHoverSpan={setHoveredEditSpan}'));
  const lane = fs.readFileSync(path.join(sourceRoot, 'components/media/EditHistoryLane.tsx'), 'utf8');
  for (const handler of ['onMouseEnter', 'onMouseLeave', 'onFocus', 'onBlur']) assert(lane.includes(handler), handler);
});

test('gallery detail fits the desktop viewport with one send surface per layout', () => {
  const grid = fs.readFileSync(path.join(sourceRoot, 'components/viewer/ImageGrid.tsx'), 'utf8');
  assert(grid.includes('lg:h-[calc(100vh-6.5rem)]'));
  assert.equal(grid.split('fill={isDesktop}').length - 1, 2, 'audio and video players fill the media area on desktop');
  assert.equal(grid.split('renderActions={isDesktop ? undefined : (context) => (').length - 1, 2,
    'the in-player Send popover is only for phones; the sidebar card serves desktop');
  assert(grid.includes('<ClampedText text={selectedImage.prompt ?? ""} />'));
  const video = fs.readFileSync(path.join(sourceRoot, 'components/media/VideoPlayer.tsx'), 'utf8');
  assert(video.includes('underlay={filmstripShown ?'), 'the filmstrip is drawn under the selection timeline');
  assert(video.includes('fill ? "h-full w-full object-contain"'));
});

test('frontend restart polls the backend directly only where this page can reach it', () => {
  const r = load('utils/frontendRestart.ts', {'@/utils/api': {getGenerationStatus: async () => ({})}});
  const at = (hostname, protocol = 'http:') => ({hostname, protocol});
  assert.equal(r.directBackendOrigin({backend_host: '127.0.0.1', backend_port: 8000}, at('localhost')), 'http://127.0.0.1:8000');
  assert.equal(r.directBackendOrigin({backend_host: 'localhost', backend_port: 8001}, at('127.0.0.1')), 'http://127.0.0.1:8001');
  assert.equal(r.directBackendOrigin({backend_host: '127.0.0.1', backend_port: 8000}, at('192.168.1.5')), null);
  assert.equal(r.directBackendOrigin({backend_host: '0.0.0.0', backend_port: 8000}, at('192.168.1.5')), 'http://192.168.1.5:8000');
  assert.equal(r.directBackendOrigin({backend_host: '192.168.1.5', backend_port: 8000}, at('192.168.1.5')), 'http://192.168.1.5:8000');
  assert.equal(r.isFrontendRestartActive({state: 'building'}), true);
  assert.equal(r.isFrontendRestartActive({state: 'failed'}), false);
  assert.equal(r.isFrontendRestartActive(null), false);
});

test('harmony API: gallery GET, cached GET by digest (404 = null) and the multipart upload', async () => {
  const calls = [];
  let getReply = async () => ({data: {keys: [], chords: []}});
  const client = {interceptors: {request: {use() {}}, response: {use() {}}},
    async get(url, config) { calls.push({method: 'get', url, config}); return getReply(url); },
    async post(url, body, config) { calls.push({method: 'post', url, body, config}); return {data: {posted: true}}; }};
  const api = load('utils/api.ts', {axios: {default: {create: () => client}}, './websocket': {}});
  const signal = new AbortController().signal;
  await api.getAudioHarmony(12, signal);
  assert.equal(calls[0].url, '/images/12/audio/harmony');
  assert.equal(calls[0].config.signal, signal);
  const digest = 'a'.repeat(64);
  assert.deepEqual(await api.getCachedAudioHarmony(digest, signal), {keys: [], chords: []});
  assert.equal(calls[1].url, `/audio/harmony/${digest}`);
  getReply = async () => { throw Object.assign(new Error('Request failed with status code 404'), {response: {status: 404}}); };
  assert.equal(await api.getCachedAudioHarmony(digest), null, 'not cached');
  getReply = async () => { throw Object.assign(new Error('Request failed with status code 400'), {response: {status: 400}}); };
  await assert.rejects(api.getCachedAudioHarmony('bad'), /400/);
  assert.deepEqual(await api.analyzeAudioHarmony(new Blob(['pcm'], {type: 'audio/flac'}), 'audio.flac', signal), {posted: true});
  const post = calls.at(-1);
  assert.equal(post.url, '/audio/harmony');
  assert.deepEqual([...post.body.keys()], ['audio']);
  assert.equal(post.body.get('audio').name, 'audio.flac');
  assert.equal(await post.body.get('audio').text(), 'pcm');
  assert.equal(post.config.headers['Content-Type'], 'multipart/form-data');
  assert.equal(post.config.signal, signal);
});

test('harmony of a panel clip asks the cache by SHA-256 before uploading, and uploads directly without crypto.subtle', async () => {
  const {hookHarness} = require('./test-hook-harness.cjs');
  const nodeCrypto = require('node:crypto');
  const bytes = 'synthetic clip', digest = nodeCrypto.createHash('sha256').update(bytes).digest('hex');
  const calls = [];
  let cached = null;
  const apiStub = {
    getAudioHarmony: async (id) => { calls.push(['image', id]); return {id}; },
    getCachedAudioHarmony: async (d, signal) => { calls.push(['cached', d, signal.aborted]); if (cached instanceof Error) throw cached; return cached; },
    analyzeAudioHarmony: async (blob, name) => { calls.push(['upload', name, await blob.text()]); return {uploaded: name}; },
    mediaRequestErrorMessage: async (error) => error.message,
  };
  const stubs = {'@/utils/api': apiStub, '@/utils/audioHarmonyDisplay': load('utils/audioHarmonyDisplay.ts')};
  const mod = load('components/media/useAudioHarmony.ts', {react: {}, ...stubs});
  const signals = [];
  const env = (subtle) => ({subtle, fetch: async (src, init) => {
    calls.push(['fetch', src]); signals.push(init.signal);
    return {ok: true, status: 200, blob: async () => {
      if (init.signal.aborted) throw Object.assign(new Error('aborted'), {name: 'AbortError'});
      return new Blob([bytes], {type: 'audio/flac'});
    }};
  }});
  const signal = new AbortController().signal;
  const subtle = globalThis.crypto.subtle;

  assert.deepEqual(await mod.loadHarmonyFromSrc('blob:http://host/1', signal, env(subtle)), {uploaded: 'audio.flac'});
  assert.deepEqual(calls, [['fetch', 'blob:http://host/1'], ['cached', digest, false], ['upload', 'audio.flac', bytes]], 'a miss uploads');
  calls.length = 0; cached = {hit: true};
  assert.deepEqual(await mod.loadHarmonyFromSrc('/outputs/song.mp3?t=1', signal, env(subtle)), {hit: true});
  assert.deepEqual(calls.map((c) => c[0]), ['fetch', 'cached'], 'a hit is not uploaded');
  calls.length = 0;
  assert.deepEqual(await mod.loadHarmonyFromSrc('/outputs/song.mp3', signal, env(undefined)), {uploaded: 'audio.mp3'});
  assert.deepEqual(calls.map((c) => c[0]), ['fetch', 'upload'], 'no digest outside a secure context');
  calls.length = 0; cached = new Error('backend busy');
  await mod.loadHarmonyFromSrc('blob:http://host/2', signal, env(subtle));
  assert.deepEqual(calls.map((c) => c[0]), ['fetch', 'cached', 'upload'], 'a failed cache lookup still uploads');
  await assert.rejects(mod.loadHarmonyFromSrc('/gone.wav', signal, {subtle, fetch: async () => ({ok: false, status: 404, blob: async () => new Blob()})}), /HTTP 404/);

  const original = Object.getOwnPropertyDescriptor(globalThis, 'crypto'), originalFetch = global.fetch;
  Object.defineProperty(globalThis, 'crypto', {value: {}, configurable: true});
  global.fetch = env(undefined).fetch;
  const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve)); };
  try {
    calls.length = 0; signals.length = 0; cached = null;
    const h = hookHarness((react) => load('components/media/useAudioHarmony.ts', {react, ...stubs}).useAudioHarmony);
    assert.deepEqual(h.render({src: 'blob:http://host/a'}), {harmony: null, loading: true, error: null});
    h.render({src: 'blob:http://host/b'});
    assert.equal(signals[0].aborted, true, 'a source change aborts the previous request');
    await settle();
    assert.deepEqual(h.render({src: 'blob:http://host/b'}).harmony, {uploaded: 'audio.flac'});
    assert.deepEqual(calls.map((c) => c[0]), ['fetch', 'fetch', 'upload'], 'the default env skips the digest without crypto.subtle');
    h.render({src: 'blob:http://host/b'});
    h.render(null);
    assert.deepEqual(h.render({src: 'blob:http://host/b'}), {harmony: {uploaded: 'audio.flac'}, loading: false, error: null}, 'memoised per src');
    assert.equal(calls.length, 3, 'no refetch');
    h.render({imageId: 7});
    await settle();
    assert.deepEqual(h.render({imageId: 7}).harmony, {id: 7});
    assert.deepEqual(calls.at(-1), ['image', 7]);
    h.unmount();
  } finally {
    Object.defineProperty(globalThis, 'crypto', original);
    global.fetch = originalFetch;
  }

  const d = load('utils/audioHarmonyDisplay.ts');
  const spans = [{start: 0, end: 2}, {start: 2, end: 4}, {start: 4, end: 9}];
  assert.deepEqual([d.harmonyIndexAt(spans, 0), d.harmonyIndexAt(spans, 2), d.harmonyIndexAt(spans, 8.9), d.harmonyIndexAt(spans, 9)], [0, 1, 2, -1]);
  assert.deepEqual([d.harmonyNextIndex(spans, 1), d.harmonyNextIndex(spans, 4), d.harmonyNextIndex(spans, -1)], [1, -1, 0]);
  assert.deepEqual(d.visibleSpanRange(spans, 1, 2), [0, 1]);
  assert.deepEqual(d.visibleSpanRange(spans, 2, 2), [1, 1], 'a span starting at the view end is not drawn');
  assert.equal(d.harmonyUploadName('blob:http://host/x', 'audio/mpeg'), 'audio.mp3');
  assert.equal(d.harmonyUploadName('/outputs/a.b/song.FLAC?v=2', ''), 'audio.flac');
  assert.equal(d.chordBassLine({label: 'Cmaj7/E', bass: 'E', bass_role: '3rd', inversion: 1, quality: 'maj7'}), '1st inversion, E in the bass (3rd)');
  assert.equal(d.chordBassLine({label: 'C/D', bass: 'D', bass_role: 'outside', inversion: null, quality: 'maj'}), 'Bass D outside the chord');
  assert.equal(d.formatTensions({label: 'C7', quality: 'dom7', tensions: [{degree: '9', available: true}, {degree: '♭13', available: false}]}),
    '9, ♭13 (outside the chord scale)');
  assert.deepEqual(d.chordDetailRows({start: 1, end: 2, label: 'N', quality: null}).map((r) => r[0]), ['Time', 'Chord']);
  const lane = fs.readFileSync(path.join(sourceRoot, 'components/media/HarmonyLane.tsx'), 'utf8');
  assert(lane.includes('export const HARMONY_CHORD_BAND_PX = 28;') && lane.includes('h-[28px]'), 'the allocated lane height matches its CSS');
});
