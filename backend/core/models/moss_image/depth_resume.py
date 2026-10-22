"""Named Full-state continuation across explicit native MOSS layer edits."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import math
import random
import numpy as np
import torch
from core.rewiring.spec import digest

FORMAT='moss-native-depth-resume-v1'
KEY='moss_depth_resume'
RECIPE_KEY='native_depth_resume'
PLAN_KEYS=('architecture','source_config','target_config','source_topology','target_topology','entries','source_to_target','parameter_map','fresh_parameters','fitted_parameters')


def plan_digest(plan):
    payload={key:plan.get(key) for key in PLAN_KEYS}
    if plan.get('source_operators') or plan.get('target_operators'):
        payload.update({key:plan.get(key) for key in ('source_operators','target_operators','replaced')})
    return digest(payload)


def _identity(path):
    stat=path.stat();return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]


def _sha(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def _chunks(payload):return payload.get('_sushi_fused_group_states',[payload])


def _owners(payload):
    owners={};classes=set()
    if not isinstance(payload,dict):raise ValueError('MOSS depth optimizer payload must be a mapping')
    chunks=_chunks(payload)
    if not isinstance(chunks,list) or not chunks:raise ValueError('MOSS depth resume requires optimizer chunks')
    for ci,chunk in enumerate(chunks):
        if not isinstance(chunk,dict) or not isinstance(chunk.get('state'),dict):raise ValueError('MOSS depth optimizer chunk must contain state')
        names=chunk.get('_sushi_param_names');groups=chunk.get('param_groups');kind=chunk.get('_sushi_opt_class')
        if not isinstance(kind,str) or not kind or not isinstance(names,list) or not isinstance(groups,list) or len(names)!=len(groups):raise ValueError('MOSS depth resume requires named optimizer state')
        classes.add(kind);ids=set()
        for gi,(paths,group) in enumerate(zip(names,groups)):
            if (not isinstance(paths,list) or not isinstance(group,dict) or not isinstance(group.get('params'),list)
                    or len(paths)!=len(group['params'])):raise ValueError('MOSS depth optimizer ownership is malformed')
            for name,number in zip(paths,group['params']):
                if not isinstance(name,str) or not name or name in owners or type(number) is not int or number<0 or number in ids:raise ValueError('Duplicate MOSS depth optimizer owner')
                ids.add(number);owners[name]=(ci,gi)
        if any(type(key) is not int or key not in ids or not isinstance(value,dict) for key,value in chunk['state'].items()):
            raise ValueError('MOSS depth optimizer state has unowned or malformed entries')
    if not owners:raise ValueError('MOSS depth resume requires trainable optimizer owners')
    if len(classes)!=1:raise ValueError('MOSS depth resume requires one optimizer algorithm across chunks')
    return owners,next(iter(classes))


def _validate_runtime(runtime):
    if type(runtime['run_seed']) is not int or runtime['torch_device'] not in ('cpu','cuda'):
        raise ValueError('Invalid MOSS depth source seed/device')
    try:
        cpu=runtime['torch_cpu']
        if not isinstance(cpu,torch.Tensor) or cpu.dtype!=torch.uint8 or cpu.ndim!=1:raise ValueError('CPU RNG must be bytes')
        torch.Generator('cpu').set_state(cpu)
        numpy=runtime['numpy']
        if not isinstance(numpy,(list,tuple)) or len(numpy)!=5:raise ValueError('Invalid NumPy RNG')
        np.random.RandomState().set_state((numpy[0],np.asarray(numpy[1],dtype=np.uint32),*numpy[2:]))
        random.Random().setstate(runtime['python'])
    except (ValueError,TypeError,RuntimeError,IndexError) as error:
        raise ValueError('Invalid MOSS depth source RNG state') from error
    cuda=runtime['torch_cuda']
    if runtime['torch_device']=='cuda' and (not isinstance(cuda,torch.Tensor) or cuda.dtype!=torch.uint8 or cuda.ndim!=1):
        raise ValueError('Invalid MOSS depth source CUDA RNG state')
    buffer=runtime['latent_buffer']
    if type(runtime['next_latent_swap_batch']) is not int or buffer is not None and not isinstance(buffer,dict):
        raise ValueError('Invalid MOSS depth source latent buffer')
    for key,pair in (buffer or {}).items():
        if (not isinstance(key,str) or not isinstance(pair,(tuple,list)) or len(pair)!=2
                or not isinstance(pair[0],torch.Tensor) or pair[0].ndim!=4 or not all(pair[0].shape) or not pair[0].is_floating_point() or not torch.isfinite(pair[0]).all()):
            raise ValueError('Invalid MOSS depth source latent buffer tensor')


def inspect_source(options,source,model):
    if not any(options.get(key) for key in ('resume_state','resume_optimizer','resume_ema')):return None
    if not options.get('resume_state') or not options.get('resume_optimizer'):raise ValueError('MOSS depth resume requires optimizer and training state together')
    root=Path(source['root'])
    if not root.is_file() or 'step' not in source['metadata']:raise ValueError('MOSS depth resume requires a complete Full step checkpoint')
    stem=root.name.removesuffix('.index.json').removesuffix('.safetensors')
    suffixes=dict(resume_state='_state.json',resume_optimizer='_optimizer.pt',resume_ema='_ema_state.pt')
    paths={}
    for key,suffix in suffixes.items():
        if not options.get(key):continue
        path=Path(options[key]).resolve(strict=True)
        if path!=root.parent/(stem+suffix):raise ValueError('MOSS depth sidecars must belong to the selected source checkpoint')
        paths[key]=path
    if (root.parent/(stem+suffixes['resume_ema'])).is_file() and 'resume_ema' not in paths:raise ValueError('MOSS source EMA shadow must accompany its depth resume')
    identities={key:_identity(path) for key,path in paths.items()}
    previous=options.get('_moss_depth_resume_files')
    if previous is not None and previous!=identities:raise ValueError('MOSS depth source sidecar changed during conversion')
    options['_moss_depth_resume_files']=identities
    state=json.loads(paths['resume_state'].read_text(encoding='utf-8'))
    from core.depth.resume import validate_boundary
    validate_boundary(state)
    if (type(state.get('gradient_accumulation_steps')) is not int
            or any(type(state.get(key)) is not int or state[key]<0 for key in ('optimizer_update_step','scheduler_step'))):
        raise ValueError('MOSS depth source update/scheduler position is missing or invalid')
    if str(state['global_step'])!=source['metadata']['step']:raise ValueError('MOSS depth source model and state steps differ')
    payload=torch.load(paths['resume_optimizer'],map_location='cpu',weights_only=True,mmap=True)
    owners,algorithm=_owners(payload);runtime=payload.get('_sushi_training_runtime')
    from core.training.checkpoint_runtime import validate_envelope
    validate_envelope(runtime,'moss-image-v1')
    if (not isinstance(runtime,dict) or runtime.get('schema_version')!=1 or runtime.get('contract')!='moss-image-v1'
            or not isinstance(runtime.get('gradients'),dict) or runtime['gradients']
            or type(runtime.get('gradient_accumulation_steps')) is not int
            or runtime.get('gradient_accumulation_steps')!=state['gradient_accumulation_steps']):raise ValueError('MOSS depth resume requires a compatible optimizer boundary runtime')
    _validate_runtime(runtime)
    recipe=runtime.get('recipe')
    if recipe is not None and not isinstance(recipe,dict):raise ValueError('Invalid MOSS depth source recipe')
    from core.depth.optimizer import infer_prefix
    probe=dict(architecture='moss_image',parameter_map={name:name for name,_ in model.named_parameters()})
    prefix=infer_prefix(owners,probe,options['resume_prefix'])
    if not any(name.startswith(prefix+'layers.') for name in owners):
        prefix='transformer.' if options['resume_prefix']=='auto' else options['resume_prefix']
    native=set(dict(model.named_parameters()))
    if any(name.startswith(prefix) and name[len(prefix):] not in native for name in owners):raise ValueError('MOSS depth source is not a named Full optimizer')
    from .depth_schedule_free import validate_source as validate_sf_source
    validate_sf_source(payload,recipe,state,model,prefix,source['metadata'])
    if (recipe or {}).get('schedule_free') is not None and 'resume_ema' in paths:raise ValueError('MOSS depth Schedule-Free cannot carry EMA')
    refiner=getattr(model,'latent_detail_refiner',None);local=state.get('local_refiner_state')
    if (refiner is None)!=(local is None) or local is not None and local.get('manifest')!=model.local_refiner_manifest:raise ValueError('MOSS depth source refiner state differs from the model')
    ema=None
    if 'resume_ema' in paths:
        ema=torch.load(paths['resume_ema'],map_location='cpu',weights_only=True,mmap=True)
        if (not isinstance(ema,dict) or not isinstance(ema.get('shadow'),dict) or set(ema['shadow'])!=set(owners)
                or type(ema.get('step_counter')) is not int or ema['step_counter']!=state.get('optimizer_update_step')
                or type(ema.get('decay')) not in (int,float) or not math.isfinite(ema['decay']) or not 0<=ema['decay']<1):
            raise ValueError('MOSS depth source EMA ownership/cadence differs')
        parameters=dict(model.named_parameters())
        for name,value in ema['shadow'].items():
            if (not isinstance(value,torch.Tensor) or not value.is_floating_point() or not torch.isfinite(value).all()
                    or name.startswith(prefix) and value.shape!=parameters[name[len(prefix):]].shape):
                raise ValueError('MOSS depth source EMA tensor differs')
    return dict(paths=paths,identities=identities,state=state,payload=payload,runtime=runtime,owners=owners,algorithm=algorithm,prefix=prefix,ema=ema)


def _mapping(plan,prefix):return {prefix+name:None if target is None else prefix+target for name,target in plan['parameter_map'].items()}


def _fresh_donors(plan,prefix,owners):
    result={};regions={row['id']:row for row in (plan['target_topology'] or {}).get('regions',())}
    for name in plan['fresh_parameters']:
        if name.startswith('layers.'):
            index,suffix=name[len('layers.'):].split('.',1);entry=plan['entries'][int(index)]
            donor=prefix+f"layers.{entry['donor']}.{suffix}"
        elif name.startswith('rewiring_multiscale.regions.'):
            region,tail=name.removeprefix('rewiring_multiscale.regions.').split('.',1)
            declaration=regions[region];step=re.match(r'steps\.(\d+)\.(.+)',tail)
            index=int(step[1]) if step else declaration['start_block']
            entry=plan['entries'][index];source=entry['source'] if entry['source'] is not None else entry['donor']
            donor=prefix+f'layers.{source}.proj.o.weight'
            if step:
                previous=prefix+f'rewiring_multiscale.regions.{region}.steps.{source}.{step[2]}'
                if previous in owners:donor=previous
        else:raise ValueError('MOSS depth added an unsupported structural parameter')
        if donor in owners:result[prefix+name]=donor
    return result


def _rewrite_recipe(recipe,plan,student,payload,receipt_id):
    result=deepcopy(recipe or {})
    for key in ('partition_training','unet_stochastic_depth','unet_token_routing','unet_folded_blockskip','qwen_text_training'):
        row=result.get(key)
        if row is None:continue
        if 'topology' in row:
            if row['topology']!=plan['source_topology']:raise ValueError('MOSS depth source recipe topology differs')
            row['topology']=deepcopy(plan['target_topology'])
        if key=='partition_training':
            from .partition import alignment,effective_halo
            row['alignment']=list(alignment(student)) if 'alignment' in row else row.get('alignment')
            if row['alignment'] is None:row.pop('alignment')
            if 'resolved_halo' in row:row['resolved_halo']=effective_halo({'dit_partition_'+k:v for k,v in row['options'].items()},student)
            if 'local_refiner' in row:row['local_refiner']['feature_tap']=student.latent_detail_refiner.spec.feature_tap
    groups=result.get('optimizer_groups')
    if groups is not None:
        chunks=_chunks(payload)
        if len(groups['layout'])!=len(chunks):raise ValueError('MOSS grouped source recipe differs from optimizer ownership')
        for rows,chunk in zip(groups['layout'],chunks):
            if len(rows)!=len(chunk['_sushi_param_names']):raise ValueError('MOSS grouped source recipe is malformed')
            for row,names in zip(rows,chunk['_sushi_param_names']):row['parameters']=list(names)
    result.pop('optimizer_warmstart',None)
    result[RECIPE_KEY]=dict(format=FORMAT,receipt_id=receipt_id)
    return result


def contract(model):
    record=getattr(model,'_depth_conversion',None);receipt=(record or {}).get('moss_resume')
    return None if receipt is None else dict(format=FORMAT,receipt_id=receipt['id'])


def create_writer(options,plan,student,stem,source,teacher):
    info=inspect_source(options,source,teacher)
    if info is None:return None
    from .partition import alignment
    ah,aw=alignment(student)
    if any(pair[0].shape[-2]%ah or pair[0].shape[-1]%aw for pair in (info['runtime']['latent_buffer'] or {}).values()):
        raise ValueError('MOSS depth saved latent buffer is not aligned with the target topology; start a new run with aligned inputs')
    prefix=info['prefix'];mapping=_mapping(plan,prefix);fresh=_fresh_donors(plan,prefix,info['owners'])
    reset={prefix+name for name in plan.get('fitted_parameters',())} if options['resume_reset_fitted'] else set()
    from core.depth.optimizer import remap_named_optimizer
    original=info['payload'];runtime=deepcopy(info['runtime'])
    outer={key:value for key,value in original.items() if key not in ('state','param_groups','_sushi_param_names','_sushi_opt_class','_sushi_training_runtime','_sushi_fused_group_states')}
    chunks=[remap_named_optimizer({key:value for key,value in chunk.items() if key!='_sushi_training_runtime'},plan,prefix=prefix,reset_fitted=options['resume_reset_fitted']) for chunk in _chunks(original)]
    for name,donor in fresh.items():
        ci,gi=info['owners'][donor];chunk=chunks[ci]
        number=1+max((int(i) for group in chunk['param_groups'] for i in group['params']),default=-1)
        chunk['param_groups'][gi]['params'].append(number);chunk['_sushi_param_names'][gi].append(name)
    payload=dict(outer,**({'_sushi_fused_group_states':chunks} if '_sushi_fused_group_states' in original else chunks[0]))
    target_owners,_=_owners(payload)
    parameters={prefix+name:p for name,p in student.named_parameters()}
    marker=dict(format=FORMAT,plan_sha256=plan_digest(plan),source_recipe=deepcopy(runtime.get('recipe')),target_owners=sorted(target_owners),
        algorithm=info['algorithm'],prefix=prefix,step=info['state']['global_step'],optimizer_update_step=info['state']['optimizer_update_step'],
        ema_decay=None if info['ema'] is None else info['ema']['decay'],reset_fitted=options['resume_reset_fitted'])
    from core.rewiring.transition import branch_name
    marker['structural_shapes']={name:list(p.shape) for name,p in parameters.items() if name in target_owners and branch_name(name)}
    identity=dict(format=FORMAT,plan_sha256=marker['plan_sha256'],source_step=marker['step'],target_checkpoint=stem+'.safetensors',
        sidecar_sha256={key:_sha(path) for key,path in info['paths'].items()})
    receipt=dict(identity,id=digest(identity),marker_sha256=digest(marker),algorithm=info['algorithm'],ema=info['ema'] is not None)
    plan['moss_resume']=receipt
    runtime['recipe']=_rewrite_recipe(runtime.get('recipe'),plan,student,payload,receipt['id'])
    runtime[KEY]=marker;payload['_sushi_training_runtime']=runtime
    gradient=runtime.get('gradient_state')
    if gradient is not None:
        source_owners=gradient['owners'];gradient['owners']={mapping.get(name,name):row for name,row in source_owners.items() if mapping.get(name,name) is not None}
        gradient['values']={mapping.get(name,name):row for name,row in gradient['values'].items() if mapping.get(name,name) is not None and mapping.get(name,name) not in reset}
        for name in fresh:gradient['owners'][name]=dict(shape=list(parameters[name].shape),dtype=str(parameters[name].dtype))
    state=deepcopy(info['state']);state.update(dit_depth_conversion=deepcopy(plan),dit_structure_transition=None)
    if 'dit_rewiring_spec' in state:state['dit_rewiring_spec']=deepcopy(plan['target_topology'])
    if state.get('local_refiner_state') is not None:state['local_refiner_state']['manifest']=deepcopy(student.local_refiner_manifest)
    ema=None
    if info['ema'] is not None:
        ema=dict(info['ema']);shadow={mapping.get(name,name):value for name,value in ema['shadow'].items() if mapping.get(name,name) is not None and mapping.get(name,name) not in reset}
        for name in set(target_owners)-set(shadow):shadow[name]=parameters[name].detach().float().clone()
        ema['shadow']=shadow
    def write(directory):
        for key,path in info['paths'].items():
            if _identity(path)!=info['identities'][key] or _sha(path)!=receipt['sidecar_sha256'][key]:raise ValueError('MOSS depth source sidecar changed during publication')
        (directory/(stem+'_state.json')).write_text(json.dumps(state,indent=2),encoding='utf-8')
        torch.save(payload,directory/(stem+'_optimizer.pt'))
        if ema is not None:torch.save(ema,directory/(stem+'_ema_state.pt'))
    return write


def _role_map(grouped):
    result={}
    for groups in grouped['layout']:
        for group in groups:
            for name in group['parameters']:
                if name in result:raise ValueError('Duplicate MOSS depth runtime group owner')
                result[name]=group['component']
    return result


def _validate_carried_ema(trainer,marker,receipt,parameters):
    if not receipt['ema']:return
    if not getattr(trainer,'use_ema',False):raise ValueError('MOSS depth EMA continuation requires EMA enabled')
    path=Path(trainer.output_dir)/f"{trainer.run_name}_step_{marker['step']:06d}_ema_state.pt"
    if not path.is_file():raise ValueError('MOSS depth EMA continuation requires its saved shadow')
    ema=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if (not isinstance(ema,dict) or ema.get('decay')!=marker['ema_decay'] or trainer.ema_decay!=marker['ema_decay']
            or ema.get('step_counter')!=marker['optimizer_update_step'] or not isinstance(ema.get('shadow'),dict)
            or set(ema['shadow'])!=set(marker['target_owners'])):raise ValueError('MOSS depth EMA state/cadence differs')
    for name,value in ema['shadow'].items():
        shape=marker.get('structural_shapes',{}).get(name)
        if shape is None and name in parameters:shape=list(parameters[name].shape)
        if not isinstance(value,torch.Tensor) or shape is None or list(value.shape)!=shape or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('MOSS depth EMA tensor differs')


def prepare_runtime(trainer,runtime,payload):
    model=trainer.transformer;plan=getattr(model,'_depth_conversion',None);receipt=(plan or {}).get('moss_resume');marker=runtime.get(KEY)
    if marker is None:
        if receipt is not None and (runtime.get('recipe') or {}).get(RECIPE_KEY)!=contract(model):raise ValueError('MOSS depth runtime continuation marker is missing')
        from core.rewiring.transition import model_receipt
        transition=model_receipt(trainer)
        if transition is not None and (runtime.get('recipe') or {}).get('schedule_free'):
            from .depth_schedule_free import prepare_transition
            shapes={'transformer.'+name:shape for name,shape in transition['source_structural_shapes'].items()}
            prepare_transition(trainer,payload,getattr(trainer,'_resume_optimizer_update_step',None),shapes)
        elif (runtime.get('recipe') or {}).get('schedule_free'):
            from .depth_schedule_free import prepare
            updates=getattr(trainer,'_resume_optimizer_update_step',None)
            prepare(trainer,payload,updates if type(updates) is int else payload.get('k'))
        return
    if (receipt is None or not isinstance(marker,dict) or marker.get('format')!=FORMAT or digest(marker)!=receipt['marker_sha256'] or marker.get('plan_sha256')!=plan_digest(plan)
            or marker.get('step')!=receipt['source_step']):raise ValueError('MOSS depth resume marker differs from its model')
    from core.training.base_trainer import all_optimizers
    optimizers=all_optimizers(trainer);names=trainer._build_ema_param_name_map()
    live_names=[[names[id(p)] for group in optimizer.param_groups for p in group['params']] for optimizer in optimizers]
    from core.rewiring.transition import model_receipt,branch_name
    if model_receipt(trainer) is not None:
        from .structure_transition import source_view
        source=source_view(trainer).transformer
        source_owners,algorithm=_owners(payload)
        if (set(source_owners)!=set(marker['target_owners']) or algorithm!=marker['algorithm']
                or any(type(optimizer).__name__!=algorithm for optimizer in optimizers)
                or any(not branch_name(name) for name in set(source_owners)^set(name for group in live_names for name in group))):
            raise ValueError('MOSS carried Full transition optimizer ownership/algorithm differs')
        expected=_rewrite_recipe(marker['source_recipe'],plan,source,payload,receipt['id'])
        if runtime.get('recipe')!=expected:raise ValueError('MOSS depth saved runtime recipe differs from its bound source')
        _validate_carried_ema(trainer,marker,receipt,{names[id(p)]:p for optimizer in optimizers for group in optimizer.param_groups for p in group['params']})
        if (marker['source_recipe'] or {}).get('schedule_free'):
            from .depth_schedule_free import prepare_transition
            shapes={marker['prefix']+name:shape for name,shape in model_receipt(trainer)['source_structural_shapes'].items()}
            if any(shapes.get(name)!=shape for name,shape in marker.get('structural_shapes',{}).items()):
                raise ValueError('MOSS carried Schedule-Free source tensor geometry differs')
            prepare_transition(trainer,payload,marker['optimizer_update_step'],shapes)
        return
    if (set(name for group in live_names for name in group)!=set(marker['target_owners'])
            or any(type(optimizer).__name__!=marker['algorithm'] for optimizer in optimizers)):raise ValueError('MOSS depth live optimizer ownership/algorithm differs')
    expected=_rewrite_recipe(marker['source_recipe'],plan,model,payload,receipt['id'])
    if runtime.get('recipe')!=expected:raise ValueError('MOSS depth saved runtime recipe differs from its bound source')
    current=trainer.arch.training_runtime_recipe(trainer);saved=deepcopy(runtime.get('recipe'))
    grouped=saved.get('optimizer_groups');active=current.get('optimizer_groups')
    if (grouped is None)!=(active is None):raise ValueError('MOSS depth optimizer grouping policy differs')
    if grouped is not None:
        if {k:v for k,v in grouped.items() if k!='layout'}!={k:v for k,v in active.items() if k!='layout'} or _role_map(grouped)!=_role_map(active):raise ValueError('MOSS depth optimizer group ownership differs')
        saved['optimizer_groups']=active
    if saved!=current:raise ValueError('MOSS depth runtime recipe differs outside the converted native graph')
    _validate_carried_ema(trainer,marker,receipt,{names[id(p)]:p for optimizer in optimizers for group in optimizer.param_groups for p in group['params']})
    runtime['recipe']=current;trainer._moss_depth_resume_validated=True
    schedule_free=(marker['source_recipe'] or {}).get('schedule_free') is not None
    if schedule_free:
        from .depth_schedule_free import prepare as prepare_sf
        prepare_sf(trainer,payload,marker['optimizer_update_step'])
    if not schedule_free and all(not chunk.get('state') for chunk in _chunks(payload)):
        empty=[]
        for optimizer in optimizers:
            state=optimizer.state_dict();state.update(_sushi_opt_class=type(optimizer).__name__,_sushi_param_names=[[names[id(p)] for p in group['params']] for group in optimizer.param_groups]);empty.append(state)
        if '_sushi_fused_group_states' in payload:payload['_sushi_fused_group_states']=empty
        else:payload.update(empty[0])


def restore_empty(trainer,payload,states,optimizers):
    if not getattr(trainer,'_moss_depth_resume_validated',False) or any(state.get('state') for state in states):return False
    for optimizer,state in zip(optimizers,states):optimizer.load_state_dict({key:value for key,value in state.items() if key!='_sushi_param_names'})
    return True


def validate_receipt(plan):
    receipt=plan.get('moss_resume')
    if receipt is None:return
    fields={'format','plan_sha256','source_step','target_checkpoint','sidecar_sha256','id','marker_sha256','algorithm','ema'}
    if (not isinstance(receipt,dict) or set(receipt)!=fields or receipt['format']!=FORMAT
            or type(receipt['source_step']) is not int or receipt['source_step']<0
            or type(receipt['ema']) is not bool or not isinstance(receipt['algorithm'],str)
            or not receipt['algorithm'] or receipt['plan_sha256']!=plan_digest(plan)):
        raise ValueError('Invalid MOSS depth resume receipt')
    name=receipt['target_checkpoint']
    if not isinstance(name,str) or Path(name).name!=name or not re.search(r'_step_0*'+str(receipt['source_step'])+r'\.safetensors$',name):
        raise ValueError('MOSS depth resume target checkpoint differs from its source step')
    hashes=receipt['sidecar_sha256'];expected={'resume_state','resume_optimizer'}|({'resume_ema'} if receipt['ema'] else set())
    if not isinstance(hashes,dict) or set(hashes)!=expected:raise ValueError('MOSS depth resume sidecar receipt is incomplete')
    for value in [receipt['id'],receipt['marker_sha256'],*hashes.values()]:
        if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):raise ValueError('Invalid MOSS depth resume digest')
    identity={key:receipt[key] for key in ('format','plan_sha256','source_step','target_checkpoint','sidecar_sha256')}
    if digest(identity)!=receipt['id']:raise ValueError('MOSS depth resume receipt identity differs')
