"""Bounded nonproduction startup comparisons; dry-run unless --execute is given."""
import time
ENTRY_CLOCK=(time.perf_counter(),time.process_time(),time.time())
import argparse
import ast
from copy import deepcopy
from contextlib import contextmanager
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType,SimpleNamespace


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def file_hash(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


class BoundaryReached(BaseException):pass
class Captured(BaseException):pass


def main(extension=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--owner-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variant',choices=['baseline','candidate'],required=extension is None)
    parser.add_argument('--baseline',default='a392d4d151c7be37c7057bafeda519c361b76d7e')
    parser.add_argument('--case',choices=['subset','full_metadata'],required=True)
    parser.add_argument('--prefill',choices=['both','text','latent'],default='both')
    parser.add_argument('--save-final',action='store_true')
    parser.add_argument('--compare-final',type=Path)
    parser.add_argument('--execute',action='store_true')
    if extension is not None:extension.add_arguments(parser)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    detailed=extension is None or args.measurement=='diagnostic'
    if extension is not None:extension.validate(args,root)
    e=args.evidence;out=args.output;out.mkdir(parents=True,exist_ok=True)
    initial=json.loads((e/'initial-private.json').read_text(encoding='utf-8'))
    protected=json.loads((e/'production-protected.json').read_text(encoding='utf-8')) if args.execute else None
    from urllib.request import urlopen
    def api(path):
        with urlopen('http://127.0.0.1:8000/api/v1/'+path,timeout=45) as response:return json.load(response)
    if args.execute:
        assert not api('training/active')['is_running']
        assert api('generation/status')['status'] in ('idle','completed','error','cancelled')
        assert protected and not (e/'resume-request.json').exists()
    os.environ['ROOT_DIR']=str(args.owner_root)
    os.environ['OMP_NUM_THREADS']='4'
    sys.path[:0]=[str(root/'backend'),str(root/'tools')]
    import torch
    torch.set_num_threads(4)
    if not args.execute:
        torch.cuda.is_available=lambda:False
        torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None
        torch._C._cuda_init=lambda *a,**k:None
    import yaml
    import numpy as np
    from core.training import base_trainer as bt,startup_timing as timing,concept_batch_order as concept
    from core.training import train_runner as runner
    from core.training import full_parameter_trainer as ft
    from core.training import latent_cache
    latent_cache.get_cache_base_dir=lambda:str(out/'isolated-encoder-cache')
    import database
    from PIL import Image
    from utils.taglist_cache import taglist_cache
    initialize_tags=taglist_cache.initialize
    taglist_cache.initialize=lambda root_dir,enable_gelbooru=False:initialize_tags(str(args.owner_root),enable_gelbooru=enable_gelbooru)
    rows=[];owners=[];diagnostic_s=0.;initial_hash=None;optimizer_initial_hash=None;phases=[]
    receipt=dict(complete=False,variant=args.variant,case=args.case,execute=args.execute,
        prefill=args.prefill,transfers=[],encodings=[],
        source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        probe_source_sha256=file_hash(__file__),
        baseline=args.baseline,seed_draw=185010,
        preview_counts=[],updates=[],diagnostic_s=0.,source_step=protected['step'] if protected else None)
    def tree_hash(value):
        digest=hashlib.sha256()
        def visit(item):
            if isinstance(item,torch.Tensor):
                tensor=item.detach().cpu().contiguous()
                digest.update(str((tensor.dtype,tuple(tensor.shape))).encode())
                digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            elif isinstance(item,dict):
                for key in sorted(item,key=str):digest.update(str(key).encode());visit(item[key])
            elif isinstance(item,(list,tuple)):
                for part in item:visit(part)
            elif isinstance(item,np.ndarray):
                digest.update(str((item.dtype,item.shape)).encode());digest.update(item.tobytes())
            elif isinstance(item,bytes):digest.update(item)
            else:digest.update(repr(item).encode())
        visit(value);return digest.hexdigest()
    def diagnostic(function,*a):
        nonlocal diagnostic_s
        if not detailed:return None
        start=time.perf_counter();result=function(*a);diagnostic_s+=time.perf_counter()-start;return result
    if args.execute:
        from core.training import optimizer_residency as residency
        original_park=residency.park_optimizer_state
        @contextmanager
        def checked_park(optimizers,parameters):
            optimizers,parameters=list(optimizers),tuple(parameters)
            owned={id(parameter) for parameter in parameters}
            states=[state for optimizer in optimizers for parameter,state in optimizer.state.items() if id(parameter) in owned]
            def devices(value):
                if isinstance(value,torch.Tensor):return [(str(value.device),value.numel()*value.element_size())]
                if isinstance(value,dict):return [row for item in value.values() for row in devices(item)]
                if isinstance(value,(list,tuple)):return [row for item in value for row in devices(item)]
                return []
            before_devices=devices(states);before_hash=diagnostic(tree_hash,states)
            row=dict(phases=list(phases),cuda_tensors=sum(device.startswith('cuda') for device,_ in before_devices),
                cuda_bytes=sum(size for device,size in before_devices if device.startswith('cuda')))
            try:
                with original_park(optimizers,parameters):
                    assert all(not device.startswith('cuda') for device,_ in devices(states))
                    assert diagnostic(tree_hash,states)==before_hash
                    yield
            finally:
                row['devices_exact']=devices(states)==before_devices
                row['values_checked']=detailed
                row['values_exact']=diagnostic(tree_hash,states)==before_hash if detailed else None
                receipt.setdefault('moment_parking',[]).append(row)
                assert row['devices_exact'] and (not detailed or row['values_exact'])
        residency.park_optimizer_state=checked_park
    real_timed=timing.timed_startup
    def measured(phase):
        def decorate(function):
            actual=real_timed(phase)(function)
            def call(*a,**kw):
                result=actual(*a,**kw)
                if phase=='concept_count_preview':receipt['preview_counts'].append(list(result));save(out/'progress.json',receipt)
                return result
            return call
        return decorate
    bt.timed_startup=measured
    if extension is None and args.variant=='baseline':
        from benchmark_training_startup import load_baseline
        old,_=load_baseline(root,receipt['baseline'])
        concept.build_concept_batch_plan=(old.build_concept_batch_plan if hasattr(old.build_concept_batch_plan,'__wrapped__')
            else real_timed('concept_execution_plan')(old.build_concept_batch_plan))
        for name in ('count_concept_epochs','count_concept_batches'):
            if hasattr(old,name):setattr(concept,name,getattr(old,name))
        source=subprocess.check_output(['git','show',receipt['baseline']+':backend/core/training/base_trainer.py'],cwd=root)
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='BaseTrainer')
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train')
        for nested in ast.walk(node):
            if isinstance(nested,ast.FunctionDef) and nested.name=='_preview_concept_counts':
                if not any(isinstance(decorator,ast.Call) and isinstance(decorator.func,ast.Name)
                    and decorator.func.id=='timed_startup' for decorator in nested.decorator_list):
                    nested.decorator_list.append(ast.Call(func=ast.Name(id='timed_startup',ctx=ast.Load()),args=[ast.Constant('concept_count_preview')],keywords=[]))
        namespace=dict(vars(bt))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<committed-startup-baseline>','exec'),namespace)
        bt.BaseTrainer.train=namespace['train']
    if extension is not None:extension.bind(args,root,bt,receipt,torch)
    original_timing=timing.StartupTiming.record
    phase_diagnostics={}
    def record(self,phase,event,**fields):
        original_timing(self,phase,event,**fields)
        if event=='begin':phase_diagnostics[phase]=diagnostic_s
        elif event=='end':
            fields['diagnostic_s']=diagnostic_s-phase_diagnostics.pop(phase,diagnostic_s)
            fields['wall_without_diagnostics_s']=max(0.,fields.get('wall_s',0.)-fields['diagnostic_s'])
        row=dict(phase=phase,event=event,elapsed_s=time.perf_counter()-ENTRY_CLOCK[0],**fields)
        rows.append(row)
        if extension is not None:extension.record(row)
        if event=='begin':phases.append(phase)
        elif event=='end' and phases and phases[-1]==phase:phases.pop()
        if phase=='first_optimizer_update':
            receipt['first_update_elapsed_s']=row['elapsed_s'];receipt['first_update_loss']=fields['loss']
            save(out/'progress.json',receipt)
    timing.StartupTiming.record=record
    source_config=yaml.safe_load((e/'production-config-original.yaml' if protected else e/'original-config.yaml').read_text(encoding='utf-8'))
    config=deepcopy(source_config);process=config['config']['process'][0];train=process['train']
    process['training_folder']=str(out);process.setdefault('save',{})['save_every']=0
    process['save']['hf_upload_enabled']=False
    source_checkpoint=(next(row['path'] for row in protected['files'] if row['path'].endswith('.safetensors')) if protected else 'latest')
    train['resume_from_checkpoint']=source_checkpoint
    train['debug_latents']=False;train['convergence_diagnostics_enable']=False
    assert train['multiscale_optimizer_epsilon']==1e-10
    if args.case=='subset':
        train.update(seed=185010,warmup_steps=0,base_resolutions=[1024])
    path=out/'derived-config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    fake_run=SimpleNamespace(**initial['run']);fake_run.output_dir=str(out);fake_run.run_name='startup_'+args.variant+'_'+args.case
    fake_run.id=None
    class FakeDB:
        def query(self,*a):return self
        def filter(self,*a):return self
        def first(self):return fake_run
        def commit(self):pass
        def refresh(self,*a):pass
        def rollback(self):pass
        def close(self):pass
    def training_db():yield FakeDB()
    session=database.DatasetsSessionLocal();session.connection().exec_driver_sql('PRAGMA query_only=ON')
    def datasets_db():yield session
    runner.get_training_db=training_db;runner.get_datasets_db=datasets_db;runner.ensure_training_schema=lambda:None
    database.TrainingSessionLocal=FakeDB
    runner.TrainingSessionLocal=FakeDB
    class Reporter:
        def __init__(self,*a):pass
        def publish(self,phase,step,total,*a,**kw):
            receipt['progress']=dict(phase=phase,step=step,total=total,utc=time.time());save(out/'progress.json',receipt)
            if args.execute and args.case=='full_metadata' and phase in ('text_encoder_cache','latent_cache') and step==0:
                assert receipt.get('optimizer_restored')==942,'Reached pixel boundary before optimizer restoration'
                raise BoundaryReached()
        def close(self):pass
    runner.TrainingProgressReporter=Reporter
    admitted=json.loads((e/'general-fixture-private.json').read_text(encoding='utf-8'))['records']
    if args.execute and args.case=='subset':
        from agent_image_policy import admit_general
        for entry in admitted:
            proof=admit_general(api(f'datasets/{entry["dataset_id"]}/items/{entry["item_id"]}'),entry['image_path'])
            if extension is not None:
                actual=file_hash(entry['image_path'])
                if actual!=entry['image_sha256']:raise ValueError('Admitted image bytes changed')
                receipt.setdefault('image_admission',[]).append(dict(proof,image_sha256=actual))
    allowed={str(Path(row['image_path']).resolve()) for row in admitted} if args.case=='subset' else set()
    real_open=Image.open
    def guarded_open(file,*a,**kw):
        if isinstance(file,(str,Path)) and str(Path(file).resolve()) not in allowed:
            raise AssertionError('Unadmitted real image read in validation probe')
        return real_open(file,*a,**kw)
    Image.open=guarded_open
    real_load=runner._load_dataset_cache
    production_root=Path(initial['run']['output_dir'])
    def load_cache(cache_path):
        if extension is not None:return None
        data=real_load(production_root/'.dataset_cache'/cache_path.name)
        if data is not None and args.case=='subset':
            data=dict(data,items=[item for item in data['items'] if str(Path(item['image_path']).resolve()) in allowed])
        return data
    runner._load_dataset_cache=load_cache
    runner._save_dataset_cache=lambda *a:None
    cache_sources=json.loads((e/'metadata-sources.json').read_text(encoding='utf-8'))['records']
    def frozen_items(db,dataset_id,*a,**kw):
        import pickle
        source=next(row for row in cache_sources if row['dataset_id']==dataset_id)
        assert file_hash(source['path'])==source['sha256'],'Frozen metadata source changed'
        class Scalars(pickle.Unpickler):
            def find_class(self,*a):raise ValueError('Non-scalar metadata refused')
        with Path(source['path']).open('rb') as stream:data=Scalars(stream).load()
        values=data['items']
        if args.case=='subset':values=[item for item in values if str(Path(item['image_path']).resolve()) in allowed]
        return values
    runner.get_dataset_items_fast=frozen_items
    real_process=runner._process_cached_items
    def processed(*a,**kw):
        result=real_process(*a,**kw)
        receipt['dataset_items']=receipt.get('dataset_items',0)+len(result)
        return result
    runner._process_cached_items=processed
    real_class=ft.FullParameterTrainer
    def factory(**kwargs):
        nonlocal initial_hash,optimizer_initial_hash
        kwargs['run_id']=None
        receipt['constructor_admission']=dict(weight_dtype=kwargs['weight_dtype'],training_dtype=kwargs['training_dtype'],epsilon=kwargs['train_config']['multiscale_optimizer_epsilon'])
        if not args.execute:
            save(out/'preflight.json',dict(receipt,complete=True,cuda_initialized=torch.cuda.is_initialized()));raise Captured()
        owner=real_class(**kwargs);owners.append(owner)
        if extension is not None and detailed:extension.observe_owner(owner,diagnostic,tree_hash)
        for name in ('move_main_model_to_cpu','move_main_model_to_gpu',
                     'move_text_encoder_to_cpu','move_text_encoder_to_gpu','move_vae_to_cpu','move_vae_to_gpu',
                     '_relocate_main_model_optimizer_state','_relocate_text_encoder_optimizer_state'):
            original=getattr(owner,name)
            def transfer(*a,_call=original,_name=name,**kw):
                started=time.perf_counter();result=_call(*a,**kw)
                receipt['transfers'].append(dict(method=_name,phases=list(phases),wall_s=time.perf_counter()-started))
                return result
            setattr(owner,name,transfer)
        for name in ('encode_caption','encode_image'):
            if not detailed:continue
            original=getattr(owner,name)
            def encode(*a,_call=original,_name=name,**kw):
                before=diagnostic(tree_hash,(torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()))
                if extension is not None and _name=='encode_image':owner._prefill_processed_input_hash=None
                started=time.perf_counter();result=_call(*a,**kw)
                preprocessing=None
                if extension is not None and _name=='encode_image':
                    preprocessing=owner._prefill_processed_input_hash
                    if preprocessing is None:raise ValueError('Missing processed-image proof')
                receipt['encodings'].append(dict(method=_name,phases=list(phases),wall_s=time.perf_counter()-started,
                    output_hash=diagnostic(tree_hash,result),preprocessing_hash=preprocessing,rng_before=before,
                    rng_after=diagnostic(tree_hash,(torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()))))
                return result
            setattr(owner,name,encode)
        if args.case=='full_metadata':
            original_sidecar=owner._resume_sidecar_path
            def protected_sidecar(step,suffix):
                if step==protected['step']:
                    source=next((Path(row['path']) for row in protected['files'] if row['path'].endswith(suffix)),None)
                    if source is not None:return source
                return original_sidecar(step,suffix)
            owner._resume_sidecar_path=protected_sidecar
        initial_hash=diagnostic(tree_hash,owner.transformer.state_dict())
        for method in ('save_checkpoint','save_optimizer_state','save_training_state','save_ema_state','_final_save_on_completion','_periodic_save_with_space_guard','_final_save_with_space_guard'):
            setattr(owner,method,lambda *a,**kw:None)
        original_load=owner.load_optimizer_state
        def load_optimizer(*a,**kw):
            nonlocal optimizer_initial_hash
            result=original_load(*a,**kw)
            optimizer_initial_hash=diagnostic(tree_hash,owner.optimizer.state_dict())
            receipt['optimizer_restored']=len(owner.optimizer.state)
            receipt['optimizer_source_verified']=bool(result)
            return result
        owner.load_optimizer_state=load_optimizer
        if args.case=='subset':
            owner.resume_from_checkpoint=None;owner.config['resume_from_checkpoint']=None
            setup=owner.setup_optimizer
            def setup_optimizer(*a,**kw):
                nonlocal optimizer_initial_hash
                result=setup(*a,**kw)
                opt=next(row['path'] for row in protected['files'] if row['path'].endswith('_optimizer.pt'))
                payload=torch.load(opt,map_location='cpu',mmap=True,weights_only=True)
                assert owner._load_one_optimizer_state(owner.optimizer,payload,'protected named optimizer')
                assert len(owner.optimizer.state)==942
                receipt['optimizer_restored']=len(owner.optimizer.state)
                optimizer_initial_hash=diagnostic(tree_hash,owner.optimizer.state_dict())
                return result
            owner.setup_optimizer=setup_optimizer
        actual_train=owner.train
        def execute_train(*a,**kw):
            kw.update(run_id=None,sample_every_n_steps=0,debug_latents=False,convergence_diagnostics_enable=False,
                      save_every_n_steps=0,update_total_steps_callback=lambda *a:None)
            if args.case=='subset':
                kw.update(total_steps=2,resume_from_checkpoint=None,base_resolutions=[1024],text_encoding_swap_interval=2,latent_encoding_swap_interval=2)
                if args.prefill=='text':kw['latent_encoding_mode']='pre_encoded_cache'
                elif args.prefill=='latent':kw['text_encoding_mode']='onthefly_gpu'
            return actual_train(*a,**kw)
        owner.train=execute_train
        return owner
    ft.FullParameterTrainer=factory
    runner._worker_entry_clock=ENTRY_CLOCK
    bt.resolve_run_seed=lambda seed:(185010,True) if int(seed)<0 else (int(seed),False)
    random.seed(185010);np.random.seed(185010);torch.manual_seed(185010)
    if args.execute:
        torch.cuda.manual_seed_all(185010);torch.cuda.reset_peak_memory_stats()
        from core.training.arch.anima import AnimaArchHandler
        step_function=AnimaArchHandler.train_step
        def step(handler,owner,context):
            if detailed:
                inputs={key:getattr(context,key,None) for key in ('latents','text_embeddings','anima_aux','timesteps','cfg_drop_mask')}
                inputs['rng']=(torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate())
                receipt.setdefault('input_hashes',[]).append(diagnostic(tree_hash,inputs))
            result=step_function(handler,owner,context)
            receipt['updates'].append(dict(prediction_loss=float(result[1]),reconstruction_loss=float(result[2])))
            return result
        AnimaArchHandler.train_step=step
        advance=bt.BaseTrainer._advance_optimizer_update
        def advanced(owner,*a,**kw):
            result=advance(owner,*a,**kw)
            if args.variant=='baseline' and receipt['updates']:
                row=receipt['updates'][-1]
                weight=float(owner.reconstruction_loss_weight)
                timing.finish_startup(len(receipt['updates']),(1-weight)*row['prediction_loss']+weight*row['reconstruction_loss'])
            return result
        bt.BaseTrainer._advance_optimizer_update=advanced
    sys.argv=[str(root/'backend/core/training/train_runner.py'),str(path),'185']
    try:
        runner.main()
    except Captured:
        assert not args.execute and not torch.cuda.is_initialized();return
    except BoundaryReached:
        receipt['metadata_boundary_reached']=True
    if not args.execute:return
    receipt['measured_end_s']=time.perf_counter()-ENTRY_CLOCK[0]
    receipt['diagnostic_s']=diagnostic_s
    receipt['elapsed_without_diagnostics_s']=receipt['measured_end_s']-diagnostic_s
    receipt['initial_weights_hash']=initial_hash;receipt['initial_optimizer_hash']=optimizer_initial_hash
    receipt['concept_plan_state']=getattr(owners[0],'_concept_batch_plan_state',None)
    receipt['peak_vram_allocated']=torch.cuda.max_memory_allocated();receipt['peak_vram_reserved']=torch.cuda.max_memory_reserved()
    if args.case=='subset':
        assert 'first_update_elapsed_s' in receipt
        receipt['final_weights_hash']=diagnostic(tree_hash,owners[0].transformer.state_dict())
        receipt['final_optimizer_hash']=diagnostic(tree_hash,owners[0].optimizer.state_dict())
        if detailed:assert receipt['final_weights_hash']!=initial_hash
        if args.save_final:
            from safetensors.torch import save_file
            state={name:tensor.detach().cpu().contiguous() for name,tensor in owners[0].transformer.state_dict().items()}
            save_file(state,str(out/'trained-final.safetensors'));del state
            receipt['saved_final_sha256']=file_hash(out/'trained-final.safetensors')
            torch.save(owners[0].optimizer.state_dict(),out/'trained-final.optimizer.pt')
            receipt['saved_optimizer_sha256']=file_hash(out/'trained-final.optimizer.pt')
        if args.compare_final:
            from safetensors import safe_open
            total=differing=0;square_sum=0.;maximum=0.;changed=[]
            with safe_open(str(args.compare_final),framework='pt',device='cpu') as reference:
                current=owners[0].transformer.state_dict()
                assert set(reference.keys())==set(current)
                for name,tensor in current.items():
                    old=reference.get_tensor(name);new=tensor.detach().cpu()
                    assert old.dtype==new.dtype and old.shape==new.shape
                    unequal=int((old!=new).sum());total+=new.numel();differing+=unequal
                    if unequal:
                        delta=(new.double()-old.double());local=float(delta.abs().max())
                        maximum=max(maximum,local);square_sum+=float(delta.square().sum())
                        changed.append(dict(name=name,max_abs=local,elements=unequal))
            receipt['numeric_comparison']=dict(max_abs=maximum,rms=(square_sum/max(1,total))**.5,
                elements=total,differing_elements=differing,changed_tensors=len(changed),largest=sorted(changed,key=lambda r:-r['max_abs'])[:12])
            reference_optimizer=torch.load(args.compare_final.with_suffix('.optimizer.pt'),map_location='cpu',weights_only=True,mmap=True)
            current_optimizer=owners[0].optimizer.state_dict()
            assert current_optimizer['param_groups']==reference_optimizer['param_groups']
            assert current_optimizer['state'].keys()==reference_optimizer['state'].keys()
            maximum=square_sum=0.;total=differing=0
            float_max=float_squares=0.;float_total=0
            for key,state in current_optimizer['state'].items():
                old_state=reference_optimizer['state'][key];assert state.keys()==old_state.keys()
                for name,value in state.items():
                    old=old_state[name]
                    if not isinstance(value,torch.Tensor):assert value==old;continue
                    new=value.detach().cpu();assert new.shape==old.shape and new.dtype==old.dtype
                    if name=='step':assert torch.equal(new,old)
                    delta=new.double()-old.double()
                    maximum=max(maximum,float(delta.abs().max()));square_sum+=float(delta.square().sum())
                    total+=new.numel();differing+=int((new!=old).sum())
                    if new.is_floating_point():
                        float_max=max(float_max,float(delta.abs().max()));float_squares+=float(delta.square().sum());float_total+=new.numel()
            receipt['optimizer_numeric_comparison']=dict(max_abs=maximum,rms=(square_sum/max(1,total))**.5,
                elements=total,differing_elements=differing,param_groups_exact=True,steps_exact=True)
            receipt['optimizer_floating_storage_comparison']=dict(max_abs=float_max,rms=(float_squares/max(1,float_total))**.5,
                elements=float_total,scope='Floating storage only; not dequantized INT8 optimizer moments')
    else:assert receipt.get('metadata_boundary_reached') and receipt.get('dataset_items')==154304
    receipt['startup_events']=rows
    # Process exit also releases driver/library allocations; retain allocator counters here.
    for owner in owners:
        try:owner.writer.close()
        except Exception:pass
    owners.clear();gc.collect();torch.cuda.empty_cache()
    if extension is not None:extension.finish(receipt)
    receipt.update(complete=True,ended=time.time())
    save(out/'receipt.json',receipt)
    print('STARTUP_PROBE_COMPLETE',args.variant,args.case,receipt['elapsed_without_diagnostics_s'],flush=True)


if __name__=='__main__':main()
