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
const request={source_path:'C:/full.safetensors',target_path:'C:/decoder/model.safetensors',adapter_path:'C:/adapter.safetensors',output_directory:'C:/new'};
const queued={state:'queued',phase:'queued',job_id:'a'.repeat(32),request};
const pair={state:'completed',path:'C:/decoder/model.safetensors',request:{source_path:'C:/full.safetensors',vae_path:'C:/vae',output_directory:'C:/decoder'}};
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
  const api={getMossDecoderRebindStatus:async signal=>{signals.push(signal);return pair;},listTrainingCheckpoints:async()=>checkpoints,
    getMossDecoderAdapterRebindStatus:async signal=>{signals.push(signal);return observed;},
    startMossDecoderAdapterRebind:async body=>{starts.push(plain(body));observed={...queued,request:plain(body)};return observed;},
    cancelMossDecoderAdapterRebind:async id=>{cancels.push(id);observed={...observed,state:'cancelling'};return observed;},...overrides};
  const component=compile(fs.readFileSync(path.join(root,'src/components/training/MossDecoderAdapterRebindControls.tsx'),'utf8'),name=>{
    if(name==='react')return react;
    if(name==='react/jsx-runtime')return {jsx:(type,props)=>({type,props}),jsxs:(type,props)=>({type,props})};
    if(name==='@/utils/api')return api;
    if(name==='./mossOfflineJobPaths')return compile(fs.readFileSync(path.join(root,'src/components/training/mossOfflineJobPaths.ts'),'utf8'));
    throw new Error('Unexpected import '+name);
  },{AbortController,Error,setInterval:fn=>{const id=++timerId;timers.set(id,fn);return id;},clearInterval:id=>timers.delete(id)}).default;
  props={runId:1,runDirectory:'C:/training/run1',runMethod:"lora",exportBusy:false,onBusyChange:value=>busy.push(value),...initialProps};
  const nodes=(node,out=[])=>{if(!node||typeof node!=='object')return out;if(Array.isArray(node)){node.forEach(v=>nodes(v,out));return out;}out.push(node);nodes(node.props?.children,out);return out;};
  const text=node=>node==null||typeof node==='boolean'?'':typeof node!=='object'?String(node):Array.isArray(node)?node.map(text).join(''):text(node.props?.children);
  const render=()=>{let count=0;do{assert.ok(++count<40,'render loop');index=0;dirty=false;view=component(props);for(const effect of effects.splice(0))effect();}while(dirty);};
  const get=predicate=>{const found=nodes(view).find(predicate);assert.ok(found,'missing node in '+text(view));return found;};
  render();
  const result={starts,cancels,busy,signals,render,text:()=>text(view),get,
    field:label=>get(node=>node.props?.['aria-label']===label),button:label=>get(node=>node.type==='button'&&text(node).includes(label)),
    setField(label,value){result.field(label).props.onChange({target:{value}});render();},
    fill(value=request){result.setField('Adapter source model path',value.source_path);result.setField('Adapter target model path',value.target_path);result.setField('Adapter input path',value.adapter_path);result.setField('Adapter output directory',value.output_directory);},
    setJob(value){observed=value;},tick(){for(const fn of [...timers.values()])fn();},
    async flush(){for(let i=0;i<24;i++){await Promise.resolve();if(dirty&&mounted)render();}},
    setProps(value){props={...props,...value};render();},
    replay(){for(const slot of slots)if(slot.kind==='effect'){slot.cleanup?.();slot.cleanup=undefined;slot.deps=undefined;}render();},
    unmount(){mounted=false;for(const slot of slots)if(slot.kind==='effect')slot.cleanup?.();},
    get timers(){return timers.size;},get lateWrites(){return lateWrites;}
  };return result;
}

test('completed decoder pair is adopted explicitly and does not rewrite adapter or destination',async()=>{
  const h=harness();await h.flush();h.fill({...request,source_path:'C:/manual',target_path:'C:/manual-target'});
  assert.equal(h.field('Adapter source model path').props.value,'C:/manual');
  h.button('このモデルの組を使う').props.onClick();h.render();
  assert.equal(h.field('Adapter source model path').props.value,pair.request.source_path);
  assert.equal(h.field('Adapter target model path').props.value,pair.path);
  assert.equal(h.field('Adapter input path').props.value,request.adapter_path);
  assert.equal(h.field('Adapter output directory').props.value,request.output_directory);h.unmount();
});

test('all adapter run kinds prefer evaluation-x candidates and submit all four trimmed paths',async()=>{
  for(const runMethod of ['lora','relora','controlnet']) {
    const h=harness({}, {runMethod});await h.flush();
    assert.match(h.text(),/SF evaluation-x/);h.button('このモデルの組を使う').props.onClick();h.render();
    h.setField('Adapter checkpoint','C:/evaluation.safetensors');h.setField('Adapter output directory',' C:/new ');
    h.button('新しいadapterを作成').props.onClick();await h.flush();
    assert.deepEqual(h.starts,[{...request,adapter_path:'C:/evaluation.safetensors'}]);h.unmount();
  }
});

test('Full candidates fill the source model and VAE runs never list adapter checkpoints',async()=>{
  const h=harness({}, {runMethod:'full_finetune'});await h.flush();
  h.setField('Adapter source checkpoint','C:/evaluation.safetensors');assert.equal(h.field('Adapter source model path').props.value,'C:/evaluation.safetensors');
  assert.throws(()=>h.field('Adapter checkpoint'));h.unmount();
  let calls=0;const v=harness({listTrainingCheckpoints:async()=>{calls++;return checkpoints;}},{runMethod:'vae_decoder'});await v.flush();
  assert.equal(calls,0);assert.throws(()=>v.field('Adapter checkpoint'));v.fill();v.button('新しいadapterを作成').props.onClick();await v.flush();assert.equal(v.starts.length,1);v.unmount();
});

test('late candidates preserve hand-entered paths and partial failures allow manual submission',async()=>{
  const late=deferred();const h=harness({getMossDecoderRebindStatus:()=>late.promise,listTrainingCheckpoints:async()=>{throw {response:{data:{detail:'listing unavailable'}}};}});
  await h.flush();h.fill();late.resolve({...pair,path:'C:/another'});await h.flush();
  assert.equal(h.field('Adapter target model path').props.value,request.target_path);assert.match(h.text(),/listing unavailable/);
  assert.equal(h.button('新しいadapterを作成').props.disabled,false);h.unmount();
});

test('unknown status holds the form and run until a verified refresh succeeds',async()=>{
  const late=deferred();let calls=0;
  const h=harness({getMossDecoderAdapterRebindStatus:()=>++calls===1?late.promise:Promise.resolve(idle)});h.fill();
  assert.equal(h.button('新しいadapterを作成').props.disabled,true);assert.equal(h.busy.at(-1),true);
  late.reject(new Error('offline'));await h.flush();assert.match(h.text(),/offline/);assert.equal(h.busy.at(-1),true);
  h.button('状態を更新').props.onClick();await h.flush();assert.equal(h.button('新しいadapterを作成').props.disabled,false);h.unmount();
});

test('the global job displays all canonical paths and cancels only its observed ID',async()=>{
  let current=queued;const h=harness({getMossDecoderAdapterRebindStatus:async()=>current,cancelMossDecoderAdapterRebind:async id=>{h.cancels.push(id);current={...queued,state:'cancelling'};return current;}});await h.flush();
  assert.match(h.text(),/アプリ全体で共有/);for(const value of Object.values(request))assert.ok(h.text().includes(value));
  assert.equal(h.field('Adapter source model path').props.value,'');h.button('このジョブを中止').props.onClick();await h.flush();
  assert.deepEqual(h.cancels,[queued.job_id]);assert.match(h.text(),/cancelling/);h.unmount();
});

test('late GET cannot clear a newly accepted job',async()=>{
  const late=deferred();let calls=0;
  const h=harness({getMossDecoderAdapterRebindStatus:()=>++calls===2?late.promise:Promise.resolve(calls>2?queued:idle)});await h.flush();h.fill();
  h.tick();await h.flush();h.button('新しいadapterを作成').props.onClick();await h.flush();late.resolve(idle);await h.flush();
  assert.equal(h.starts.length,1);assert.equal(h.button('新しいadapterを作成').props.disabled,true);assert.match(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('uncertain POST outcome blocks repeats until status reconciliation',async()=>{
  const late=deferred();let calls=0,posts=0;
  const h=harness({getMossDecoderAdapterRebindStatus:()=>++calls===1?Promise.resolve(idle):late.promise,
    startMossDecoderAdapterRebind:async()=>{posts++;throw new Error('connection lost');}});await h.flush();h.fill();
  h.button('新しいadapterを作成').props.onClick();await h.flush();assert.match(h.text(),/送信結果を確認中/);
  h.button('新しいadapterを作成').props.onClick();assert.equal(posts,1);
  late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),/送信結果を確認中/);assert.match(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('HTTP rejection preserves input and shows the structured backend refusal',async()=>{
  const h=harness({startMossDecoderAdapterRebind:async()=>{throw {response:{data:{detail:[{msg:'source identity differs'}]}}};}});await h.flush();h.fill();
  h.button('新しいadapterを作成').props.onClick();await h.flush();assert.match(h.text(),/source identity differs/);
  for(const [label,key] of [['Adapter source model path','source_path'],['Adapter target model path','target_path'],['Adapter input path','adapter_path'],['Adapter output directory','output_directory']])assert.equal(h.field(label).props.value,request[key]);h.unmount();
});

test('completed output is copyable and failed jobs do not retain a success result',async()=>{
  const h=harness();await h.flush();h.setJob({...queued,state:'completed',path:'C:/new/adapter.safetensors'});h.tick();await h.flush();
  const input=h.field('Rebound MOSS adapter path');assert.equal(input.props.value,'C:/new/adapter.safetensors');assert.equal(input.props.readOnly,true);
  let selected=0;input.props.onFocus({target:{select:()=>selected++}});assert.equal(selected,1);
  h.setJob({...queued,state:'failed',error:'shared weights changed'});h.tick();await h.flush();assert.match(h.text(),/shared weights changed/);assert.throws(()=>h.field('Rebound MOSS adapter path'));h.unmount();
});

test('obsolete cancel refreshes the replacement job and never cancels it automatically',async()=>{
  const newer={...queued,job_id:'b'.repeat(32)};let current=queued;const cancelled=[];
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>current,cancelMossDecoderAdapterRebind:async id=>{cancelled.push(id);current=newer;throw {response:{data:{detail:'job changed'}}};}});await h.flush();
  h.button('このジョブを中止').props.onClick();await h.flush();assert.deepEqual(cancelled,[queued.job_id]);assert.match(h.text(),new RegExp(newer.job_id));h.unmount();
});

test('run changes and unmount abort reads and discard outstanding status responses',async()=>{
  const late=deferred(),signals=[];let calls=0;
  const h=harness({getMossDecoderAdapterRebindStatus:signal=>{signals.push(signal);return ++calls===1?late.promise:Promise.resolve(idle);}});
  h.setProps({runId:2});await h.flush();late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),new RegExp(queued.job_id));
  h.unmount();assert.equal(h.timers,0);assert.equal(h.lateWrites,0);assert.equal(signals[0].aborted,true);
});

test('old POST completion cannot overwrite another run or write after unmount',async()=>{
  for(const unmount of [false,true]) {
    const late=deferred();const h=harness({startMossDecoderAdapterRebind:()=>late.promise});await h.flush();h.fill();h.button('新しいadapterを作成').props.onClick();await h.flush();
    if(unmount)h.unmount();else {h.setProps({runId:2});await h.flush();}
    late.resolve(queued);await h.flush();assert.equal(h.lateWrites,0);
    if(!unmount){assert.doesNotMatch(h.text(),new RegExp(queued.job_id));h.unmount();}assert.equal(h.timers,0);
  }
});

test('StrictMode replay retains one poller and aborts obsolete reads',async()=>{
  const h=harness();h.replay();await h.flush();assert.equal(h.timers,1);h.unmount();assert.equal(h.timers,0);assert.equal(h.lateWrites,0);
});

test('unrelated global jobs block a second conversion but leave this run available',async()=>{
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>queued});await h.flush();h.fill();
  assert.equal(h.button('新しいadapterを作成').props.disabled,true);assert.equal(h.busy.at(-1),false);h.unmount();
});

test('all four related job paths protect the run and sibling prefixes do not',async()=>{
  for(const key of Object.keys(request)) {
    const observed={...queued,request:{...request,[key]:'c:\\TRAINING\\RUN1\\owned'}};
    const h=harness({getMossDecoderAdapterRebindStatus:async()=>observed});await h.flush();assert.equal(h.busy.at(-1),true,key);h.unmount();
  }
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>({...queued,request:{...request,adapter_path:'C:/training/run10/adapter'}})});await h.flush();assert.equal(h.busy.at(-1),false);h.unmount();
});

test('unknown or incomplete global requests fail closed for destructive controls',async()=>{
  for(const value of [undefined,{}, {...request,adapter_path:''}]) {
    const h=harness({getMossDecoderAdapterRebindStatus:async()=>({...queued,request:value})});await h.flush();assert.equal(h.busy.at(-1),true);h.unmount();
  }
});

test('UNC and POSIX relation matching preserves path boundaries',async()=>{
  for(const [directory,path,busy] of [['\\\\server\\share\\run','//SERVER/share/RUN/a',true],['/runs/run','/runs/run2/a',false],['/runs/run','/runs/run/a',true]]) {
    const h=harness({getMossDecoderAdapterRebindStatus:async()=>({...queued,request:{...request,adapter_path:path}})},{runDirectory:directory});await h.flush();assert.equal(h.busy.at(-1),busy);h.unmount();
  }
});

test('forced status refresh aborts a stuck read and ignores its later answer',async()=>{
  const late=deferred();let calls=0;const signals=[];
  const h=harness({getMossDecoderAdapterRebindStatus:signal=>{signals.push(signal);return ++calls===1?late.promise:Promise.resolve(idle);}});
  h.button('状態を更新').props.onClick();await h.flush();assert.equal(signals[0].aborted,true);late.resolve(queued);await h.flush();assert.doesNotMatch(h.text(),new RegExp(queued.job_id));h.unmount();
});

test('overlapping submits and external conversion/export conflicts do not start twice',async()=>{
  const late=deferred();let posts=0;const h=harness({startMossDecoderAdapterRebind:()=>{posts++;return late.promise;}},{exportBusy:true});await h.flush();h.fill();
  h.button('新しいadapterを作成').props.onClick();assert.equal(posts,0);const before=h.field('Adapter source model path').props.value;
  h.button('このモデルの組を使う').props.onClick();h.render();assert.equal(h.field('Adapter source model path').props.value,before);
  h.setProps({exportBusy:false});const click=h.button('新しいadapterを作成').props.onClick;click();click();await h.flush();assert.equal(posts,1);late.resolve(queued);await h.flush();h.unmount();
});

test('phase changes remove obsolete counts and result explanations retain the weights-only boundary',async()=>{
  const h=harness();await h.flush();h.setJob({...queued,state:'running',phase:'verifying_shared_pair',current:9,total:999});h.tick();await h.flush();assert.match(h.text(),/9 \/ 999/);
  h.setJob({...queued,state:'running',phase:'validating_target_adapter'});h.tick();await h.flush();
  assert.doesNotMatch(h.text(),/999/);assert.match(h.text(),/変換結果を確認中/);assert.match(h.text(),/学習の再開状態/);h.unmount();
});

test('monitor mounts the converter on stopped/completed MOSS or VAE runs and guards each operation path',()=>{
  const source=fs.readFileSync(path.join(root,'src/components/training/TrainingMonitor.tsx'),'utf8');
  assert.match(source,/MossDecoderAdapterRebindControls key=\{currentRun.id\} runId=\{currentRun.id\} runDirectory=\{currentRun.output_dir\} runMethod=\{currentRun.training_method\}/);
  assert.match(source,/exportBusy=\{materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| isExporting/);
  for(const operation of ['Start','Delete','Export'])assert.match(source,new RegExp('const handle'+operation+' = async \\(\\) => \\{\\s*if \\(materializationBusy \\|\\| nativeIOBusy \\|\\| decoderRebindBusy \\|\\| decoderAdapterBusy\\) return;'));
  assert.match(source,/disabled=\{isStarting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/);
  assert.match(source,/disabled=\{isDeleting \|\| materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy\}/);
  assert.match(source,/disabled=\{materializationBusy \|\| nativeIOBusy \|\| decoderRebindBusy \|\| decoderAdapterBusy \|\| isExporting/);
});


test('pending or uncertain creation never presents an older job as a completed result',async()=>{
  const post=deferred(),reconcile=deferred();let calls=0;
  const complete={...queued,state:'completed',path:'C:/old/adapter.safetensors'};
  const h=harness({getMossDecoderAdapterRebindStatus:()=>++calls===1?Promise.resolve(complete):reconcile.promise,
    startMossDecoderAdapterRebind:()=>post.promise});await h.flush();h.fill();
  assert.equal(h.field('Rebound MOSS adapter path').props.value,complete.path);
  h.button('新しいadapterを作成').props.onClick();await h.flush();assert.throws(()=>h.field('Rebound MOSS adapter path'));
  post.reject(new Error('unknown outcome'));await h.flush();assert.throws(()=>h.field('Rebound MOSS adapter path'));
  assert.match(h.text(),/送信結果を確認中/);reconcile.resolve(queued);await h.flush();assert.throws(()=>h.field('Rebound MOSS adapter path'));h.unmount();
});

test('a failed status refresh hides stale completion and protects the run',async()=>{
  let offline=false;const complete={...queued,state:'completed',path:'C:/old/adapter.safetensors'};
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>{if(offline)throw new Error('offline');return complete;}});await h.flush();
  assert.equal(h.field('Rebound MOSS adapter path').props.value,complete.path);
  offline=true;h.tick();await h.flush();assert.throws(()=>h.field('Rebound MOSS adapter path'));assert.equal(h.busy.at(-1),true);h.unmount();
});


test('recovered unknown ownership blocks a new export and cancellation while protecting related runs',async()=>{
  const unknown={...queued,state:'unknown',recovered:true,error:'worker identity cannot be verified',request:{...request,source_path:'C:/training/run1/base.safetensors'}};
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>unknown});await h.flush();h.fill();
  assert.match(h.text(),/保存されたジョブ状態/);assert.match(h.text(),/worker identity cannot be verified/);assert.match(h.text(),/状態を確認できません/);
  assert.equal(h.button('新しいadapterを作成').props.disabled,true);assert.equal(h.busy.at(-1),true);
  assert.equal(h.button('このジョブを中止').props.disabled,true);
  h.button('このジョブを中止').props.onClick();await h.flush();assert.equal(h.cancels.length,0);h.unmount();
});

test('a missing or unreadable journal cannot release run operation guards',async()=>{
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>({state:'unknown',error:'journal cannot be read'})});await h.flush();h.fill();
  assert.equal(h.button('新しいadapterを作成').props.disabled,true);assert.equal(h.busy.at(-1),true);h.unmount();
});

test('recovered completion keeps the published result and allows explicit new work',async()=>{
  const recovered={...queued,state:'completed',recovered:true,path:'C:/published/adapter.safetensors'};
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>recovered});await h.flush();h.fill();
  assert.match(h.text(),/保存されたジョブ状態/);assert.equal(h.field('Rebound MOSS adapter path').props.value,recovered.path);
  assert.equal(h.button('新しいadapterを作成').props.disabled,false);assert.equal(h.starts.length,0);h.unmount();
});

test('a verified interrupted job shows failure without automatically restarting its conversion',async()=>{
  const recovered={...queued,state:'failed',recovered:true,error:'CPU worker stopped before recording a terminal result'};
  const h=harness({getMossDecoderAdapterRebindStatus:async()=>recovered});await h.flush();h.fill();
  assert.match(h.text(),/CPU worker stopped/);assert.equal(h.button('新しいadapterを作成').props.disabled,false);
  assert.equal(h.starts.length,0);assert.throws(()=>h.field('Rebound MOSS adapter path'));h.unmount();
});
