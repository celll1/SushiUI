const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const root = path.resolve(__dirname, '..');
const plain = value => JSON.parse(JSON.stringify(value));
function compile(source, requireFn = () => { throw new Error('unexpected import'); }, globals = {}) {
  const result = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }, reportDiagnostics: true });
  assert.equal((result.diagnostics || []).filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  const output = { exports: {} };
  vm.runInNewContext(result.outputText, { module: output, exports: output.exports, require: requireFn, ...globals });
  return output.exports;
}
const idle={state:'idle'};
const request={source_path:'C:/full.safetensors',vae_path:'C:/decoder_vae',output_directory:'C:/new'};
const queued={state:'queued',phase:'queued',job_id:'a'.repeat(32),request};
const vaes=[{name:'frozen-EMA',path:'C:/ema',training:{run_id:1,encoder_trained:false,ema_applied:true}},
  {name:'frozen-live',path:'C:/live',training:{encoder_trained:false,ema_applied:false}},
  {name:'encoder-trained',path:'C:/bad',training:{encoder_trained:true}},
  {name:'unknown-provenance',path:'C:/unknown',training:{encoder_trained:null}}];
const checkpoints=[{filename:'run_step_1.safetensors',path:'C:/full.safetensors',evaluation:{path:'C:/evaluation.safetensors'}}];
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject};};
function harness(overrides={},initialProps={}) {
  let index=0,dirty=false,mounted=true,view,props,timerId=0,lateWrites=0,observed=idle;
  const slots=[],effects=[],timers=new Map(),busy=[],starts=[],cancels=[],signals=[];
  const same=(a,b)=>a&&b&&a.length===b.length&&a.every((v,i)=>Object.is(v,b[i]));
  const react={
    useState(initial) {const key=index++;const slot=slots[key]||(slots[key]={kind:'state',value:typeof initial==='function'?initial():initial});return [slot.value,value=>{if(!mounted){lateWrites++;return;}const next=typeof value==='function'?value(slot.value):value;if(!Object.is(next,slot.value)){slot.value=next;dirty=true;}}];},
    useRef(initial){const key=index++;return (slots[key]||(slots[key]={kind:'ref',value:{current:initial}})).value;},
    useCallback(fn,deps){const key=index++;let slot=slots[key];if(!slot||!same(slot.deps,deps))slot=slots[key]={kind:'callback',value:fn,deps};return slot.value;},
    useEffect(fn,deps){const key=index++;let slot=slots[key];if(!slot)slot=slots[key]={kind:'effect'};if(!same(slot.deps,deps)){slot.deps=deps;slot.fn=fn;effects.push(()=>{slot.cleanup?.();slot.cleanup=fn();});}}
  };
  const api={fetchVaes:async signal=>{signals.push(signal);return {vaes};},listTrainingCheckpoints:async()=>checkpoints,
    getMossDecoderRebindStatus:async signal=>{signals.push(signal);return observed;},
    startMossDecoderRebind:async body=>{starts.push(plain(body));observed={...queued,request:plain(body)};return observed;},
    cancelMossDecoderRebind:async id=>{cancels.push(id);observed={...observed,state:'cancelling'};return observed;},...overrides};
  const component=compile(fs.readFileSync(path.join(root,'src/components/training/MossDecoderRebindControls.tsx'),'utf8'),name=>{
    if(name==='react')return react;
    if(name==='react/jsx-runtime')return {jsx:(type,props)=>({type,props}),jsxs:(type,props)=>({type,props})};
    if(name==='@/utils/api')return api;
    if(name==='./mossOfflineJobPaths')return compile(fs.readFileSync(path.join(root,'src/components/training/mossOfflineJobPaths.ts'),'utf8'));
    throw new Error('Unexpected import '+name);
  },{AbortController,Error,setInterval:fn=>{const id=++timerId;timers.set(id,fn);return id;},clearInterval:id=>timers.delete(id)}).default;
  props={runId:1,runDirectory:'C:/training/run1',fullRun:true,exportBusy:false,onBusyChange:value=>busy.push(value),...initialProps};
  const nodes=(node,out=[])=>{if(!node||typeof node!=='object')return out;if(Array.isArray(node)){node.forEach(v=>nodes(v,out));return out;}out.push(node);nodes(node.props?.children,out);return out;};
  const text=node=>node==null||typeof node==='boolean'?'':typeof node!=='object'?String(node):Array.isArray(node)?node.map(text).join(''):text(node.props?.children);
  const render=()=>{let count=0;do{assert.ok(++count<40,'render loop');index=0;dirty=false;view=component(props);for(const effect of effects.splice(0))effect();}while(dirty);};
  const get=predicate=>{const found=nodes(view).find(predicate);assert.ok(found,'missing node in '+text(view));return found;};
  render();
  const result={starts,cancels,busy,signals,render,text:()=>text(view),get,
    field:label=>get(node=>node.props?.['aria-label']===label),button:label=>get(node=>node.type==='button'&&text(node).includes(label)),
    setField(label,value){result.field(label).props.onChange({target:{value}});render();},
    fill(value=request){result.setField('MOSS source path',value.source_path);result.setField('MOSS decoder path',value.vae_path);result.setField('MOSS decoder output directory',value.output_directory);},
    setJob(value){observed=value;},tick(){for(const fn of [...timers.values()])fn();},
    async flush(){for(let i=0;i<24;i++){await Promise.resolve();if(dirty&&mounted)render();}},
    setProps(value){props={...props,...value};render();},
    replay(){for(const slot of slots)if(slot.kind==='effect'){slot.cleanup?.();slot.cleanup=undefined;slot.deps=undefined;}render();},
    unmount(){mounted=false;for(const slot of slots)if(slot.kind==='effect')slot.cleanup?.();},
    get timers(){return timers.size;},get lateWrites(){return lateWrites;}
  };return result;
}

test('candidate selection uses SF evaluation and decoder-only EMA provenance',async()=>{
  const h=harness();await h.flush();
  assert.match(h.text(),/frozen-EMA.*EMA/);assert.match(h.text(),/frozen-live.*live/);
  assert.doesNotMatch(h.text(),/encoder-trained|unknown-provenance/);
  h.setField('MOSS source checkpoint','C:/evaluation.safetensors');h.setField('MOSS decoder export','C:/ema');h.setField('MOSS decoder output directory',' C:/new ');
  h.button('新しいFullを作成').props.onClick();await h.flush();
  assert.deepEqual(h.starts,[{source_path:'C:/evaluation.safetensors',vae_path:'C:/ema',output_directory:'C:/new'}]);
  assert.equal(h.button('新しいFullを作成').props.disabled,true);h.unmount();
});

test('manual paths survive late candidate responses and source errors',async()=>{
  const late=deferred();const h=harness({fetchVaes:()=>late.promise,listTrainingCheckpoints:async()=>{throw {response:{data:{detail:'source listing unavailable'}}};}});
  await h.flush();h.fill();late.resolve({vaes});await h.flush();
  assert.equal(h.field('MOSS decoder path').props.value,request.vae_path);assert.match(h.text(),/source listing unavailable/);
  assert.equal(h.button('新しいFullを作成').props.disabled,false);h.unmount();
});

test('VAE run does not treat decoder checkpoints as Full candidates',async()=>{
  let calls=0;const h=harness({listTrainingCheckpoints:async()=>{calls++;return checkpoints;}},{fullRun:false});await h.flush();
  assert.equal(calls,0);h.fill();h.button('新しいFullを作成').props.onClick();await h.flush();assert.equal(h.starts.length,1);h.unmount();
});

test('initial status and status failures hold the form until verified retry',async()=>{
  const late=deferred();let calls=0;
  const h=harness({getMossDecoderRebindStatus:()=>++calls===1?late.promise:Promise.resolve(idle)});
  h.fill();assert.equal(h.button('新しいFullを作成').props.disabled,true);
  late.reject(new Error('offline'));await h.flush();assert.match(h.text(),/offline/);assert.equal(h.busy.at(-1),true);
  h.button('状態を更新').props.onClick();await h.flush();assert.equal(h.button('新しいFullを作成').props.disabled,false);h.unmount();
});

test('global running job displays its paths and cancels its observed ID',async()=>{
  const h=harness({getMossDecoderRebindStatus:async()=>queued});await h.flush();
  assert.match(h.text(),/アプリ全体で共有/);assert.match(h.text(),/C:\/full.safetensors/);
  assert.equal(h.field('MOSS source path').props.value,'');h.button('このジョブを中止').props.onClick();await h.flush();
  assert.deepEqual(h.cancels,[queued.job_id]);h.unmount();
});

test('late GET cannot overwrite a newly submitted job',async()=>{
  const late=deferred();let calls=0;
  const h=harness({getMossDecoderRebindStatus:()=>++calls===2?late.promise:Promise.resolve(calls>2?queued:idle)});await h.flush();h.fill();
  h.tick();await h.flush();h.button('新しいFullを作成').props.onClick();await h.flush();late.resolve(idle);await h.flush();
  assert.equal(h.starts.length,1);assert.equal(h.button('新しいFullを作成').props.disabled,true);assert.match(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('lost POST response reconciles status before allowing another submission',async()=>{
  const late=deferred();let calls=0,posts=0;
  const h=harness({getMossDecoderRebindStatus:()=>++calls===1?Promise.resolve(idle):late.promise,
    startMossDecoderRebind:async()=>{posts++;throw new Error('connection lost');}});await h.flush();h.fill();h.button('新しいFullを作成').props.onClick();await h.flush();
  assert.match(h.text(),/送信結果を確認中/);assert.equal(h.button('新しいFullを作成').props.disabled,true);
  h.button('新しいFullを作成').props.onClick();await h.flush();assert.equal(posts,1);
  late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),/送信結果を確認中/);assert.match(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('rejected creation preserves input and shows structured API errors',async()=>{
  const h=harness({startMossDecoderRebind:async()=>{throw {response:{data:{detail:[{msg:'encoder changed'}]}}};}});await h.flush();h.fill();
  h.button('新しいFullを作成').props.onClick();await h.flush();assert.match(h.text(),/encoder changed/);
  for(const [label,key] of [['MOSS source path','source_path'],['MOSS decoder path','vae_path'],['MOSS decoder output directory','output_directory']])assert.equal(h.field(label).props.value,request[key]);h.unmount();
});

test('completed and failed job results are rendered without loading a pipeline',async()=>{
  const h=harness();await h.flush();h.setJob({...queued,state:'completed',path:'C:/new/model.safetensors'});h.tick();await h.flush();
  assert.equal(h.field('Rebound MOSS model path').props.value,'C:/new/model.safetensors');assert.equal(h.field('Rebound MOSS model path').props.readOnly,true);
  h.setJob({...queued,state:'failed',error:'normalization changed'});h.tick();await h.flush();assert.match(h.text(),/normalization changed/);h.unmount();
});

test('obsolete cancel refreshes a newer job without automatically cancelling it',async()=>{
  const newer={...queued,job_id:'b'.repeat(32)};let current=queued;const cancelled=[];
  const h=harness({getMossDecoderRebindStatus:async()=>current,cancelMossDecoderRebind:async id=>{cancelled.push(id);current=newer;throw {response:{data:{detail:'job changed'}}};}});await h.flush();
  h.button('このジョブを中止').props.onClick();await h.flush();assert.deepEqual(cancelled,[queued.job_id]);assert.match(h.text(),new RegExp(newer.job_id));h.unmount();
});

test('run changes and unmount abort reads and ignore outstanding responses',async()=>{
  const late=deferred(),hSignals=[];let calls=0;const h=harness({getMossDecoderRebindStatus:signal=>{hSignals.push(signal);return ++calls===1?late.promise:Promise.resolve(idle);}});
  h.setProps({runId:2});await h.flush();late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),new RegExp(queued.job_id));
  h.unmount();assert.equal(h.timers,0);assert.equal(h.lateWrites,0);assert.equal(hSignals[0].aborted,true);
});

test('late action completion after unmount never updates state',async()=>{
  const late=deferred();const h=harness({startMossDecoderRebind:()=>late.promise});await h.flush();h.fill();h.button('新しいFullを作成').props.onClick();await h.flush();
  h.unmount();late.resolve(queued);await h.flush();assert.equal(h.lateWrites,0);assert.equal(h.timers,0);
});

test('StrictMode replay keeps one poller and ignores replayed reads',async()=>{
  const h=harness();h.replay();await h.flush();assert.equal(h.timers,1);h.unmount();assert.equal(h.timers,0);assert.equal(h.lateWrites,0);
});

test('MOSS/VAE monitor wiring blocks destructive controls during rebind',()=>{
  const source=fs.readFileSync(path.join(root,'src/components/training/TrainingMonitor.tsx'),'utf8');
  assert.match(source,/MossDecoderRebindControls key=\{currentRun.id\}/);
  assert.match(source,/currentRun.training_method === "vae_decoder"/);
  assert.match(source,/sampleQueue\?\.architecture === "moss_image"/);
  assert.match(source,/disabled=\{isStarting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/);
  assert.match(source,/disabled=\{isDeleting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/);
});


test('unrelated global jobs block a second conversion without locking this run',async()=>{
  const h=harness({getMossDecoderRebindStatus:async()=>queued});await h.flush();h.fill();
  assert.equal(h.button('新しいFullを作成').props.disabled,true);assert.equal(h.busy.at(-1),false);h.unmount();
});

test('all three active job paths protect their containing run only',async()=>{
  for(const key of ['source_path','vae_path','output_directory']) {
    const observed={...queued,request:{...request,[key]:'c:\\TRAINING\\RUN1\\owned'}};
    const h=harness({getMossDecoderRebindStatus:async()=>observed});await h.flush();assert.equal(h.busy.at(-1),true,key);h.unmount();
  }
  const h=harness({getMossDecoderRebindStatus:async()=>({...queued,request:{...request,vae_path:'C:/training/run10/vae'}})});await h.flush();assert.equal(h.busy.at(-1),false);h.unmount();
});

test('forced refresh aborts a stuck status read and ignores its eventual answer',async()=>{
  const late=deferred();let calls=0;const signals=[];
  const h=harness({getMossDecoderRebindStatus:signal=>{signals.push(signal);return ++calls===1?late.promise:Promise.resolve(idle);}});
  h.button('状態を更新').props.onClick();await h.flush();assert.equal(signals[0].aborted,true);
  late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('overlapping clicks submit once and external exports hold conversion',async()=>{
  const late=deferred();let count=0;const h=harness({startMossDecoderRebind:()=>{count++;return late.promise;}},{exportBusy:true});await h.flush();h.fill();
  h.button('新しいFullを作成').props.onClick();assert.equal(count,0);
  h.setProps({exportBusy:false});const click=h.button('新しいFullを作成').props.onClick;click();click();await h.flush();assert.equal(count,1);
  late.resolve(queued);await h.flush();h.unmount();
});


test('recovered unknown ownership blocks a new export and cancellation while protecting related runs',async()=>{
  const unknown={...queued,state:'unknown',recovered:true,error:'worker identity cannot be verified',request:{...request,source_path:'C:/training/run1/base.safetensors'}};
  const h=harness({getMossDecoderRebindStatus:async()=>unknown});await h.flush();h.fill();
  assert.match(h.text(),/保存されたジョブ状態/);assert.match(h.text(),/worker identity cannot be verified/);assert.match(h.text(),/状態を確認できません/);
  assert.equal(h.button('新しいFullを作成').props.disabled,true);assert.equal(h.busy.at(-1),true);
  assert.equal(h.button('このジョブを中止').props.disabled,true);
  h.button('このジョブを中止').props.onClick();await h.flush();assert.equal(h.cancels.length,0);h.unmount();
});

test('a missing or unreadable journal cannot release run operation guards',async()=>{
  const h=harness({getMossDecoderRebindStatus:async()=>({state:'unknown',error:'journal cannot be read'})});await h.flush();h.fill();
  assert.equal(h.button('新しいFullを作成').props.disabled,true);assert.equal(h.busy.at(-1),true);h.unmount();
});

test('recovered completion keeps the published result and allows explicit new work',async()=>{
  const recovered={...queued,state:'completed',recovered:true,path:'C:/published/model.safetensors'};
  const h=harness({getMossDecoderRebindStatus:async()=>recovered});await h.flush();h.fill();
  assert.match(h.text(),/保存されたジョブ状態/);assert.equal(h.field('Rebound MOSS model path').props.value,recovered.path);
  assert.equal(h.button('新しいFullを作成').props.disabled,false);assert.equal(h.starts.length,0);h.unmount();
});

test('a verified interrupted job shows failure without automatically restarting its conversion',async()=>{
  const recovered={...queued,state:'failed',recovered:true,error:'CPU worker stopped before recording a terminal result'};
  const h=harness({getMossDecoderRebindStatus:async()=>recovered});await h.flush();h.fill();
  assert.match(h.text(),/CPU worker stopped/);assert.equal(h.button('新しいFullを作成').props.disabled,false);
  assert.equal(h.starts.length,0);assert.throws(()=>h.field('Rebound MOSS model path'));h.unmount();
});
