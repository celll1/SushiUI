"""Native MOSS depth edits retain codec owners and historical initialization evidence."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path


def source_description(path):
    from .model import _package_files
    from .loader import component_paths
    _,config,entry=_package_files(path)
    if entry.name.endswith('.index.json'):
        index=json.loads(entry.read_text(encoding='utf-8-sig'));names=set(index['weight_map'].values())
        if any(not isinstance(name,str) or Path(name).name!=name or ':' in name for name in names):raise ValueError('Invalid MOSS depth shard name')
        files=[entry.parent/name for name in sorted(names)]
    else:files=[entry]
    paths=component_paths(path,require_native_vae=False)
    return dict(files=files,config=config,moss_components={name:str(paths[name].resolve()) for name in ('text_encoder','vae','tokenizer')})


def validate_source(model):
    from core.adapters import count_quantized_linears,is_adapter_covered
    if count_quantized_linears(model) or any(is_adapter_covered(module) for module in model.modules()):
        raise ValueError('MOSS depth conversion requires floating weights without active adapters')
    conductor=getattr(model,'_layer_offload_conductor',None)
    if conductor is not None and not getattr(conductor,'_closed',False):raise ValueError('MOSS depth conversion requires inactive block offload')


def rebind(source,target,plan):
    previous=getattr(source,'_depth_conversion',None)
    if previous is not None:plan['moss_prior_depth']=deepcopy(previous)
    refiner=getattr(target,'latent_detail_refiner',None)
    if refiner is not None:
        from .local_refiner import feature_tap
        from core.models.components.local_refiner import make_manifest,manifest_entry,expected_shapes
        old=refiner.spec;new=replace(old,feature_tap=feature_tap(plan['target_topology']))
        if expected_shapes(old)!=expected_shapes(new):raise ValueError('Depth edit changes MOSS refiner tensor shapes')
        manifest=target.local_refiner_manifest;entry=manifest['entries'][0]
        plan['moss_source_refiner']=deepcopy(manifest)
        target.local_refiner_manifest=make_manifest([manifest_entry(new,prefix=entry['prefix'],seed=entry['seed'],stream=entry['stream'],owner=entry['owner'])])
        refiner.spec=new
    target.__dict__.pop('_moss_optimizer_warmstart_receipt',None)


def transitioned_topology(record):
    from .residual_unet import validate_topology_identity
    current=record['target_topology'];events=record.get('moss_topology_transitions',[])
    if not isinstance(events,list) or len(events)>32:raise ValueError('Invalid MOSS depth topology transition history')
    for event in events:
        if not isinstance(event,dict) or set(event)!={'source','target'} or event['source']!=current:
            raise ValueError('MOSS depth topology transition chain differs')
        for topology in event.values():
            if topology is not None:validate_topology_identity(topology,record['target_config'])
        current=event['target']
    return current


def rebind_transition(model,receipt):
    record=getattr(model,'_depth_conversion',None)
    if record is None or receipt['source']==receipt['target']:return
    from types import SimpleNamespace
    validate_history(SimpleNamespace(config=model.config,_depth_conversion=record,
        _residual_unet_spec=receipt['source']),check_topology=True)
    record=deepcopy(record)
    record.setdefault('moss_topology_transitions',[]).append(dict(source=deepcopy(receipt['source']),target=deepcopy(receipt['target'])))
    transitioned_topology(record)
    model._depth_conversion=record


def validate_history(model,*,check_topology=False):
    from .residual_unet import native_config
    from core.depth.plan import build_plan
    record=getattr(model,'_depth_conversion',None);current=native_config(model);seen=0
    topology=getattr(model,'_residual_unet_spec',None) if check_topology else None
    while record is not None:
        seen+=1
        if seen>32 or record.get('architecture')!='moss_image' or record.get('target_config')!=current:raise ValueError('Invalid MOSS depth history')
        if native_config(record['source_config'])['num_layers']!=record['source_count']:raise ValueError('MOSS depth history source count differs')
        effective=transitioned_topology(record)
        if check_topology and effective!=topology:raise ValueError('MOSS depth history topology differs')
        from .depth_resume import validate_receipt
        validate_receipt(record)
        entries=record['entries']
        insert=[dict(before=e['anchor'],donor=e['donor'],count=1) for e in entries if e['source'] is None]
        expected=build_plan('moss_image',record['source_config'],record['source_count'],dict(remove=record['removed'],insert=insert,phase_regions=record.get('phase_regions',[]),replace=record.get('replaced',[]),multiscale_regions=record.get('multiscale_regions',[])),record['source_topology'],record.get('source_operators',()))
        if expected['target_operators']!=record.get('target_operators',[]):raise ValueError('MOSS depth history operator mapping differs')
        for key in ('target_config','target_topology','entries','source_to_target','target_count'):
            if expected[key]!=record[key]:raise ValueError('MOSS depth history disagrees with its native edit plan')
        current=record['source_config'];topology=record['source_topology'];record=record.get('moss_prior_depth')


def matches_config(model,config):
    from .residual_unet import native_config
    validate_history(model)
    current=native_config(model);record=getattr(model,'_depth_conversion',None)
    while True:
        if current==config:return True
        if record is None:return False
        current=record['source_config'];record=record.get('moss_prior_depth')


def export_metadata(model,metadata,source_metadata):
    from core.models.components.local_refiner import metadata_for
    result=dict(metadata,model_type='moss_image',**metadata_for(model))
    result.pop('moss_optimizer_warmstart',None)
    prior={key:value for key,value in source_metadata.items() if key.startswith(('sushi.rewire.','sushi.hybrid.'))
        or key in ('sushi.dit_structure_transition','moss_optimizer_warmstart')}
    if prior:model._depth_conversion['moss_source_initialization']=deepcopy(prior)
    return result


def describe(model):
    record=getattr(model,'_depth_conversion',None)
    if record is None:return None
    validate_history(model)
    return dict(format='native-depth-v1',measurement_stage='conversion_initialization',quality_acceptance='not-established',
        source_count=record['source_count'],target_count=record['target_count'],
        removed=record['removed'],inserted=sum(e['source'] is None for e in record['entries']),
        compensation='linear_fold' if record.get('linear_folds') else (record.get('recipe') or {}).get('compensation'),
        linear_fold_count=len(record.get('linear_folds') or []),
        metrics=deepcopy(record.get('metrics')),source_sha256=record.get('source_sha256'))
