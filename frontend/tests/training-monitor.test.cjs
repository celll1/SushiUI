const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');
const root = path.resolve(__dirname, '../src');
function load(name, stubs = {}) {
  const filename = path.join(root, name);
  const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX,
  }}).outputText;
  const instance = new Module(filename, module); instance.filename = filename;
  instance.paths = Module._nodeModulePaths(path.dirname(filename));
  const original = instance.require.bind(instance);
  instance.require = id => Object.hasOwn(stubs, id) ? stubs[id] : original(id);
  instance._compile(code, filename); return instance.exports;
}
const run = {id:185,training_method:'full_finetune',base_model_path:'base.safetensors',checkpoint_paths:[
  'run_step_000002.safetensors','run_step_000010.safetensors','run_step_000099_optimizer.pt',
]};
const spec = {architecture:'anima',method:'residual_delta_unet',regions:[],streams:[{name:'main',block_count:28}]};
const info = {architecture:'anima',topology:null,latent_scale_factor:16};
const helper = (api={}) => load('utils/trainingMonitorArchitecture.ts', {'./api':api});

test('debug dataset display identifies the shown sample and mixed batch counts', () => {
  const Source=load('components/training/DebugDatasetSource.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx}}).default;
  const text=node=>Array.isArray(node)?node.map(text).join(''):typeof node==='string'||typeof node==='number'?String(node):node?.props?text(node.props.children):'';
  const first={dataset_id:38,dataset_name:'データセット A',dataset_unique_id:'set-a',source_kind:'dataset'};
  const second={dataset_id:42,dataset_name:'データセット A',dataset_unique_id:'set-b',source_kind:'dataset'};
  const provenance={sample_index:1,samples:[first,second,first]};
  const output=text(Source({provenance}));
  assert.match(output,/Dataset \(shown sample\): データセット A \(#42\)/);
  assert.match(output,/データセット A \(#38\) × 2/);
  assert.match(output,/データセット A \(#42\) × 1/);
  const single=text(Source({provenance:{sample_index:0,samples:[first]}}));
  assert.match(single,/#38/);assert.doesNotMatch(single,/Batch datasets/);
});

test('debug dataset display handles older saves, online sources and missing names', () => {
  const Source=load('components/training/DebugDatasetSource.tsx',{'react/jsx-runtime':{jsx,jsxs:jsx}}).default;
  const text=node=>Array.isArray(node)?node.map(text).join(''):typeof node==='string'?node:node?.props?text(node.props.children):'';
  for(const provenance of [undefined,null])assert.match(text(Source({provenance})),/Not recorded in this save/);
  const render=sample=>text(Source({provenance:{sample_index:0,samples:[sample]}}));
  assert.match(render({source_kind:'danbooru'}),/Danbooru \(online\)/);
  assert.match(render({source_kind:'unknown'}),/Unknown dataset/);
  assert.match(render({source_kind:'dataset',dataset_id:19}),/Dataset #19/);
  assert.match(render({source_kind:'dataset',dataset_unique_id:'set-c'}),/set-c/);
  const label='<b>dataset</b>';
  assert.match(render({source_kind:'dataset',dataset_name:label}),/<b>dataset<\/b>/);
});

test('monitor inspects latest full checkpoint numerically, never a LoRA adapter', () => {
  const h=helper();
  assert.equal(h.runInspectionPath(run,{resume_from_checkpoint:'latest'}),'run_step_000010.safetensors');
  assert.equal(h.runInspectionPath({...run,training_method:'lora'},{resume_from_checkpoint:'latest'}),'base.safetensors');
  assert.equal(h.runInspectionPath(run,{resume_from_checkpoint:null,base_model_path:'chosen'}),'chosen');
  assert.equal(h.runInspectionPath(run,{resume_from_checkpoint:'M:/pinned/model.safetensors'}),'M:/pinned/model.safetensors');
  assert.equal(h.runInspectionPath(run,{resume_from_checkpoint:'run_step_000002.safetensors'}),'run_step_000002.safetensors');
  assert.throws(()=>h.runInspectionPath(run,{resume_from_checkpoint:'unknown-relative-source'}),/cannot be resolved/);
});
test('configured run topology takes precedence; inherited topology uses inspected checkpoint', () => {
  const h=helper(), saved={...spec,method:'hybrid_unet_ssdit'}, checkpoint={...spec,regions:[{id:'actual'}]};
  assert.equal(h.runTopology({dit_rewiring_mode:'configure',dit_rewiring_spec:saved},{topology:checkpoint}),saved);
  assert.equal(h.runTopology({dit_rewiring_mode:'inherit',dit_rewiring_spec:saved},{topology:checkpoint}),checkpoint);
  assert.equal(h.runTopology({dit_rewiring_mode:'inherit',dit_rewiring_spec:saved},{topology:null}),saved);
});
test('saved resolution and parent grid determine preview, independently of generation defaults', () => {
  const h=helper();
  assert.deepEqual(h.runPreviewGrid({spec,info},1280),{height:80,width:80,label:'1280×1280px saved base-resolution preview. Actual bucket/crop geometry may differ.'});
  assert.equal(h.runPreviewGrid({spec,info},null),null);
  assert.equal(h.runPreviewGrid({spec:{...spec,token_lift:'anima_parent_2x2_v1'},info},1024).height,128);
  assert.equal(h.runPreviewGrid({spec:{...spec,parent_grid:{source_stride:16,target_stride:32}},info},1024).height,128);
  assert.throws(()=>h.runPreviewGrid({spec,info:{latent_scale_factor:0}},1024),/geometry/);
});
test('temporal preview delegates alignment to existing temporal grid contract', () => {
  let args;
  const h=helper({temporalRewiringGrid:(...value)=>{args=value;return {native:31,padded:32};}});
  const geometry={preview_frames:31,frame_rate:25};
  assert.equal(h.runPreviewGrid({spec,info:{temporal_geometry:geometry,base_config_sha256:'hash'}},null).height,32);
  assert.deepEqual(args,[spec,31,geometry,'hash']);
});
test('structure requests use only run-scoped reads/validation and propagate abort signals', async () => {
  const calls=[],signal=new AbortController().signal;
  const h=helper({getTrainingRun:async(id,s)=>{calls.push(['detail',id,s]);return run;},getTrainingRunParams:async(id,s)=>{calls.push(['params',id,s]);return {base_model_path:'base',base_resolutions:[1024,1280,1024],resume_from_checkpoint:'latest',dit_rewiring_mode:'inherit'};},
    inspectDiTRewiring:async(p,s)=>{calls.push(['inspect',p,s]);return {...info,topology:spec};},
    previewDiTRewiring:async(s,height,width,a)=>{calls.push(['validate',height,width,a]);return {plan:{blocks:[]}};}});
  const data=await h.loadRunArchitecture({...run,checkpoint_paths:[]},'anima',signal);
  assert.equal(data.source,'Checkpoint topology');assert.deepEqual(data.resolutions,[1024,1280]);
  await h.loadRunArchitecturePlan(data,1280,signal);
  assert.deepEqual(calls,[['params',185,signal],['detail',185,signal],['inspect','run_step_000010.safetensors',signal],['validate',80,80,signal]]);
});
test('native VAE/U-Net and YuE planner do not inspect an unrelated DiT or acoustic model', async () => {
  let inspected=0;
  const h=helper({getTrainingRunParams:async()=>({base_resolutions:[1024]}),inspectDiTRewiring:async()=>{inspected++;throw Error('wrong component');}});
  assert.equal((await h.loadRunArchitecture({...run,training_method:'vae_decoder'},'anima')).kind,'vae');
  assert.equal((await h.loadRunArchitecture(run,'sdxl')).kind,'unet');
  assert.equal((await h.loadRunArchitecture({...run,training_method:'lora'},'yue2')).kind,'planner');
  assert.equal(inspected,0);
});
test('missing configured topology and mismatched checkpoint identity produce explicit errors', async () => {
  let p={dit_rewiring_mode:'configure'};
  const h=helper({getTrainingRunParams:async()=>p,inspectDiTRewiring:async()=>info});
  await assert.rejects(h.loadRunArchitecture(run,'anima'),/no topology/);
  p={dit_rewiring_mode:'configure',dit_rewiring_spec:{...spec,architecture:'iris_3b'}};
  await assert.rejects(h.loadRunArchitecture(run,'anima'),/architecture differ/);
});

const jsx=(type,props)=>({type,props});
function walk(node,match,result=[]) {
  if(Array.isArray(node)) {node.forEach(n=>walk(n,match,result));return result;}
  if(!node||typeof node!=='object')return result;
  if(match(node))result.push(node);walk(node.props?.children,match,result);return result;
}
test('monitor tabs support roving focus, arrow wrap and Home/End without training actions', () => {
  const ref={current:[]},selected=[],focus=[];
  const tabs=load('components/training/TrainingMonitorTabs.tsx',{'react':{useRef:()=>ref},'react/jsx-runtime':{jsx,jsxs:jsx}}).default;
  const view=tabs({value:'metrics',onChange:v=>selected.push(v),prefix:'run185'});
  const buttons=walk(view,n=>n.type==='button');
  buttons.forEach((b,i)=>b.props.ref({focus:()=>focus.push(i)}));
  assert.equal(buttons[0].props['aria-selected'],true);assert.equal(buttons[1].props.tabIndex,-1);
  for(const [index,key] of [[0,'ArrowLeft'],[4,'ArrowRight'],[2,'End'],[3,'Home']])buttons[index].props.onKeyDown({key,preventDefault(){}});
  assert.deepEqual(selected,['settings','metrics','settings','metrics']);assert.deepEqual(focus,[4,0,4,0]);
  assert.equal(buttons[1].props['aria-controls'],'run185-panel-structure');
});

function panelHarness(loader) {
  const slots=[],effects=[];let cursor=0,queued=[];
  const react={
    useState(initial){const i=cursor++;if(!(i in slots))slots[i]=initial;return [slots[i],v=>{slots[i]=typeof v==='function'?v(slots[i]):v;}];},
    useEffect(effect,deps){const i=cursor++;if(!effects[i]||deps.some((v,k)=>!Object.is(v,effects[i].deps[k])))queued.push(()=>{effects[i]?.cleanup?.();effects[i]={deps,cleanup:effect()};});},
  };
  const Panel=load('components/training/TrainingArchitecturePanel.tsx',{'react':react,'react/jsx-runtime':{jsx,jsxs:jsx},
    '@/utils/trainingMonitorArchitecture':{loadRunArchitecture:loader,loadRunArchitecturePlan:async()=>null},
    '../common/DiTRewiringGraph':{default:()=>null},'../common/DiTParameterSummary':{default:()=>null}}).default;
  return {render(run){cursor=0;queued=[];const view=Panel({run,architecture:'anima'});queued.forEach(f=>f());return view;},
    unmount(){effects.forEach(e=>e?.cleanup?.());}};
}
const tick=()=>new Promise(resolve=>setImmediate(resolve));

function annotationHarness(component, api) {
  const slots=[],effects=[];let cursor=0,queued=[];
  const react={
    useState(initial){const i=cursor++;if(!(i in slots))slots[i]=initial;return [slots[i],v=>{slots[i]=typeof v==='function'?v(slots[i]):v;}];},
    useRef(initial){const i=cursor++;if(!(i in slots))slots[i]={current:initial};return slots[i];},
    useCallback(fn){cursor++;return fn;},
    useEffect(effect,deps){const i=cursor++;if(!effects[i]||deps.some((v,k)=>!Object.is(v,effects[i].deps[k])))queued.push(()=>{effects[i]?.cleanup?.();effects[i]={deps,cleanup:effect()};});},
  };
  const Component=load(`components/training/${component}.tsx`,{'react':react,'react/jsx-runtime':{jsx,jsxs:jsx},
    '@/utils/api':api,'@/utils/annotationErrors':load('utils/annotationErrors.ts')}).default;
  return {render(props){cursor=0;queued=[];const tree=Component(props);queued.forEach(f=>f());return tree;},unmount(){effects.forEach(e=>e?.cleanup?.());}};
}
function editorGlobals(t) {
  const original={window:global.window,document:global.document},listeners=new Map();
  global.window={confirm:()=>true,addEventListener:(name,fn)=>listeners.set(name,fn),removeEventListener:(name,fn)=>{if(listeners.get(name)===fn)listeners.delete(name);}};
  global.document={activeElement:{focus(){}}};
  t.after(()=>{global.window=original.window;global.document=original.document;});
  return listeners;
}
const annotationTarget={dataset_id:38,item_id:123,media_path:'D:/fixture/sample.webp',json_path:'D:/fixture/sample.json',txt_path:'D:/fixture/sample.txt',format:'txt'};
const annotationSnapshot={...annotationTarget,revision:'first',tag_field:'tags',tags:'old',json:{exists:true,content:'{"tags":"old"}'},txt:{exists:true,content:'old'}};
const uiText=node=>Array.isArray(node)?node.map(uiText).join(''):typeof node==='string'?node:node?.props?uiText(node.props.children):'';

test('debug source links resolve exact sample identity and discard late responses',async()=>{
  const pending=[],edits=[];
  const h=annotationHarness('DebugSourceFiles',{resolveDatasetSourceItem:(id,uid,path,signal)=>new Promise(resolve=>pending.push({id,uid,path,signal,resolve})),datasetItemMediaUrl:(d,i)=>`/media/${d}/${i}`});
  const props=path=>({provenance:{sample_index:0,samples:[{dataset_id:38,dataset_unique_id:'uid',image_path:path}]},onEdit:target=>edits.push(target)});
  h.render({onEdit(){}});assert.equal(pending.length,0);
  h.render(props('old.webp'));h.render(props('new.webp'));
  assert.equal(pending[0].signal.aborted,true);
  pending[0].resolve({...annotationTarget,media_path:'WRONG'});await tick();
  assert.equal(walk(h.render(props('new.webp')),n=>n.type==='a').length,0);
  pending[1].resolve(annotationTarget);await tick();const tree=h.render(props('new.webp'));
  const link=walk(tree,n=>n.type==='a')[0];assert.equal(link.props.href,'/media/38/123');assert.equal(link.props.target,'_blank');
  for(const button of walk(tree,n=>n.type==='button'))button.props.onClick();
  assert.deepEqual(edits.map(x=>[x.item_id,x.format]),[[123,'json'],[123,'txt']]);
  assert.deepEqual([pending[1].id,pending[1].uid,pending[1].path],[38,'uid','new.webp']);
  h.unmount();assert.equal(pending[1].signal.aborted,true);
});

test('annotation save preserves revision, blocks duplicate saves/close and confirms only after commit',async t=>{
  const listeners=editorGlobals(t),writes=[];let finish,closed=0;
  const h=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:async()=>annotationSnapshot,
    saveDatasetAnnotations:(d,i,payload)=>{writes.push({d,i,payload});return new Promise(resolve=>finish=resolve);}});
  const props={target:annotationTarget,onClose:()=>closed++};
  h.render(props);await tick();let tree=h.render(props);
  walk(tree,n=>n.type==='textarea')[0].props.onChange({target:{value:'corrected'}});tree=h.render(props);
  let warned=0;listeners.get('beforeunload')({preventDefault(){warned++;}});assert.equal(warned,1);
  global.window.confirm=()=>false;walk(tree,n=>n.type==='button'&&uiText(n)==='Close')[0].props.onClick();assert.equal(closed,0);
  const save=walk(tree,n=>n.type==='button'&&uiText(n)==='Save JSON + TXT + DB')[0];save.props.onClick();save.props.onClick();
  assert.equal(writes.length,1);assert.deepEqual(writes[0],{d:38,i:123,payload:{revision:'first',format:'txt',content:'corrected'}});
  tree=h.render(props);assert.doesNotMatch(uiText(tree),/Saved JSON/);
  walk(tree,n=>n.props?.role==='dialog')[0].props.onKeyDown({key:'Escape',stopPropagation(){},preventDefault(){}});assert.equal(closed,0);
  assert.equal(walk(tree,n=>n.type==='button'&&uiText(n)==='Close')[0].props.disabled,true);
  finish({...annotationSnapshot,revision:'second',txt:{exists:true,content:'corrected'}});await tick();tree=h.render(props);
  assert.match(uiText(tree),/Saved JSON, TXT and DB/);assert.equal(walk(tree,n=>n.type==='button'&&uiText(n)==='Save JSON + TXT + DB')[0].props.disabled,true);
  global.window.confirm=()=>true;walk(tree,n=>n.type==='button'&&uiText(n)==='Close')[0].props.onClick();assert.equal(closed,1);h.unmount();
});

test('annotation conflict keeps draft and requires explicit discard before reload',async t=>{
  editorGlobals(t);let reads=0;
  const h=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:async()=>({...annotationSnapshot,revision:String(++reads)}),
    saveDatasetAnnotations:async()=>{throw {response:{data:{detail:'Annotations changed; reload'}}};}});
  const props={target:annotationTarget,onClose(){}};
  h.render(props);await tick();let tree=h.render(props);
  walk(tree,n=>n.type==='textarea')[0].props.onChange({target:{value:'my draft'}});tree=h.render(props);
  walk(tree,n=>n.type==='button'&&uiText(n)==='Save JSON + TXT + DB')[0].props.onClick();await tick();tree=h.render(props);
  assert.equal(walk(tree,n=>n.type==='textarea')[0].props.value,'my draft');assert.match(uiText(tree),/Annotations changed; reload/);assert.doesNotMatch(uiText(tree),/Saved JSON/);
  global.window.confirm=()=>false;walk(tree,n=>n.type==='button'&&uiText(n)==='Reload')[0].props.onClick();h.render(props);assert.equal(reads,1);
  global.window.confirm=()=>true;walk(tree,n=>n.type==='button'&&uiText(n)==='Reload')[0].props.onClick();h.render(props);await tick();tree=h.render(props);
  assert.equal(reads,2);assert.equal(walk(tree,n=>n.type==='textarea')[0].props.value,'old');h.unmount();
});

test('annotation editor rejects malformed JSON and refuses a moved indexed source',async t=>{
  editorGlobals(t);let writes=0;
  const target={...annotationTarget,format:'json'},props={target,onClose(){}};
  const h=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:async()=>annotationSnapshot,saveDatasetAnnotations:async()=>{writes++;}});
  h.render(props);await tick();let tree=h.render(props);
  walk(tree,n=>n.type==='textarea')[0].props.onChange({target:{value:'{'}});tree=h.render(props);
  walk(tree,n=>n.type==='button'&&uiText(n)==='Save JSON + TXT + DB')[0].props.onClick();await tick();tree=h.render(props);
  assert.equal(writes,0);assert.match(uiText(tree),/Invalid JSON/);h.unmount();
  const moved=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:async()=>({...annotationSnapshot,media_path:'different.webp'})});
  moved.render(props);await tick();tree=moved.render(props);assert.equal(walk(tree,n=>n.type==='textarea').length,0);assert.match(uiText(tree),/indexed source changed/);moved.unmount();
});

test('annotation editor aborts reads on unmount and handles structured errors as text',async t=>{
  editorGlobals(t);let request;
  const h=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:(d,i,signal)=>new Promise(resolve=>request={signal,resolve})});
  h.render({target:annotationTarget,onClose(){}});h.unmount();assert.equal(request.signal.aborted,true);request.resolve(annotationSnapshot);await tick();
  const {annotationError}=load('utils/annotationErrors.ts');
  assert.equal(annotationError({response:{data:{detail:[{msg:'bad'}]}}},'fallback'),'fallback');
  assert.equal(annotationError(new Error('offline'),'fallback'),'offline');
});

test('missing annotation files can be created without changing the initialized draft',async t=>{
  editorGlobals(t);let payload;
  const initial={...annotationSnapshot,json:{exists:false,content:'{"tags":"old"}'},txt:{exists:false,content:'old'}};
  const h=annotationHarness('DatasetAnnotationEditor',{getDatasetAnnotations:async()=>initial,
    saveDatasetAnnotations:async(d,i,data)=>{payload=data;return annotationSnapshot;}});
  const props={target:annotationTarget,onClose(){}};
  h.render(props);await tick();const tree=h.render(props);
  const button=walk(tree,n=>n.type==='button'&&uiText(n)==='Save JSON + TXT + DB')[0];
  assert.equal(button.props.disabled,false);button.props.onClick();await tick();
  assert.deepEqual(payload,{revision:'first',format:'txt',content:'old'});h.unmount();
});
test('changing runs aborts old structure reads and rejects late results', async () => {
  const pending=[];const h=panelHarness((run,architecture,signal)=>new Promise(resolve=>pending.push({run,signal,resolve})));
  h.render({id:1});h.render({id:2});assert.equal(pending[0].signal.aborted,true);
  pending[0].resolve({architecture:'OLD',kind:'unet',resolutions:[]});await tick();
  let tree=h.render({id:2});assert.equal(walk(tree,n=>n.type==='p').some(n=>JSON.stringify(n).includes('OLD')),false);
  pending[1].resolve({architecture:'NEW',kind:'unet',resolutions:[],modelPath:'new'});await tick();
  tree=h.render({id:2});assert.ok(walk(tree,n=>n.type==='p').some(n=>JSON.stringify(n).includes('NEW')));
  h.unmount();assert.equal(pending[1].signal.aborted,true);
});
test('architecture read errors remain recoverable through Refresh structure', async () => {
  let attempts=0;
  const h=panelHarness(async()=>{if(++attempts===1)throw Error('source missing');return {architecture:'RECOVERED',kind:'unet',resolutions:[]};});
  h.render({id:1});await tick();let tree=h.render({id:1});
  assert.ok(walk(tree,n=>n.props?.role==='alert').some(n=>n.props.children==='source missing'));
  walk(tree,n=>n.type==='button')[0].props.onClick();h.render({id:1});await tick();tree=h.render({id:1});
  assert.ok(walk(tree,n=>n.type==='p').some(n=>JSON.stringify(n).includes('RECOVERED')));h.unmount();
});

test('checkpoint tab resolves omitted list paths, cancels reads and retains downloads after metadata failure', async () => {
  const slots=[],effects=[];let cursor=0,queued=[],requests=[];
  const react={
    useState(initial){const i=cursor++;if(!(i in slots))slots[i]=initial;return [slots[i],v=>{slots[i]=typeof v==='function'?v(slots[i]):v;}];},
    useEffect(effect,deps){const i=cursor++;if(!effects[i]||deps.some((v,k)=>!Object.is(v,effects[i].deps[k])))queued.push(()=>{effects[i]?.cleanup?.();effects[i]={deps,cleanup:effect()};});},
  };
  const List=load('components/training/CheckpointList.tsx',{'react':react,'react/jsx-runtime':{jsx,jsxs:jsx},
    'lucide-react':{Download:'icon',FileText:'icon'},'./checkpointDownloads':{checkpointFilename:p=>p.split('/').pop()},
    '@/utils/api':{getTrainingRun:(id,signal)=>new Promise(resolve=>requests.push({id,signal,resolve})),listTrainingCheckpoints:async()=>{throw Error('metadata offline');}}}).default;
  const render=(runId,active)=>{cursor=0;queued=[];const tree=List({runId,active,checkpoints:[]});queued.forEach(f=>f());return tree;};
  render(1,false);assert.equal(requests.length,0);render(1,true);render(2,true);
  assert.equal(requests[0].signal.aborted,true);
  requests[0].resolve({checkpoint_paths:['OLD_step_001.safetensors']});requests[1].resolve({checkpoint_paths:['NEW_step_002.safetensors']});await tick();
  const tree=render(2,true),text=JSON.stringify(tree);
  assert.match(text,/NEW_step_002/);assert.doesNotMatch(text,/OLD_step_001/);assert.match(text,/could not be fully refreshed/);
  assert.ok(walk(tree,n=>n.type==='button').some(n=>n.props.title==='Download NEW_step_002.safetensors'));
  render(2,false);assert.equal(requests[1].signal.aborted,true);
});
