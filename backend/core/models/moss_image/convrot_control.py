"""Source-function replay for Control windows on the shared adapter executor."""
import json
from copy import deepcopy
import weakref
from pathlib import Path
from types import SimpleNamespace
from . import convrot_training as policy


def read_live(record):
    if record is None:return None
    try:return policy.read_record({policy.KEY:json.dumps(record)})
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS Control ConvRot declaration') from exc


def validate_base(model,control):
    trained=getattr(model,'_moss_convrot_report',None)
    if trained is not None and (not isinstance(trained,dict) or not isinstance(trained.get('mode'),str) or trained['mode'] not in policy.OPTIMIZED|{'dequant'}):
        raise ValueError('Invalid MOSS Control ConvRot training execution')
    expected=None if trained is None else read_live(trained.get('record'))
    for module in getattr(control,'controls',[control]):
        record=read_live(getattr(module,'_moss_convrot_record',None))
        bound=getattr(module,'_moss_convrot_bound',None)
        registered=bound is not None and bound.active and bound.model() is model
        if registered and bound.record!=record:raise ValueError('MOSS Control ConvRot declaration changed after registration')
        if trained is not None:
            if record!=expected:raise ValueError('MOSS Control ConvRot base differs from the training model')
            if trained['mode'] in policy.OPTIMIZED:policy.refiner_execution(model)
            elif record is not None and (set(record['targets'])!=set(policy.packed(model)) or any(not m._force_dequant for m in policy.packed(model).values())):
                raise ValueError('MOSS Control decoded ConvRot execution changed')
        elif record is not None or getattr(model,'_moss_convrot_generation',[]):
            if not registered:raise ValueError('MOSS Control requires registered ConvRot/native base execution')


def native_record(model):
    layers=policy.packed(model)
    if not layers:raise ValueError('MOSS Control ConvRot requires a packed base')
    flags={bool(m._force_dequant) for m in layers.values()}
    if len(flags)!=1:raise ValueError('MOSS Control mixed native ConvRot execution cannot be replayed')
    return dict(format=policy.FORMAT,base_function='dequantized' if flags=={True} else 'convrot_bf16',targets=sorted(layers))


def install_generation(session,adapter_files,model,control,component,metadata=None):
    if control is None:return lambda:None
    rows=getattr(control,'entries',None)
    if rows is None:rows=[dict(control=control,strength=1.,start=0,end=1000)]
    if metadata is not None and len(metadata)!=len(rows):raise ValueError('MOSS Control metadata count differs')
    records=[read_live(getattr(row['control'],'_moss_convrot_record',None)) for row in rows]
    if not any(record is not None for record in records) and not getattr(model,'_moss_convrot_generation',[]):return lambda:None
    from .fp8_base import KEY as FP8_KEY
    if (getattr(model,'_moss_fp8_record',None) is not None or getattr(model,'_moss_fp8_generation',[])
            or any(getattr(row['control'],'_moss_fp8_record',None) is not None for row in rows)
            or any(FP8_KEY in file.metadata for file in adapter_files)):
        raise ValueError('MOSS Control requests conflicting FP8 and ConvRot base functions')
    native=None;files=[];predicates={};bindings=[]
    def source():
        nonlocal native
        if native is None:native=native_record(model)
        return native
    for index,(row,record) in enumerate(zip(rows,records)):
        label=(metadata or [{}]*len(rows))[index].get('path',f'control-{index}')
        file=SimpleNamespace(metadata={policy.KEY:json.dumps(source() if record is None else record)},name='Control:'+Path(label).name,branch_name=f'control-{index}')
        files.append(file)
        predicates[id(file)]=lambda row=row:bool(row['strength']) and row['start']<=getattr(control,'position',0)<row['end']
    for index,original in enumerate(adapter_files):
        if policy.read_record(original.metadata) is not None:continue
        file=SimpleNamespace(metadata={policy.KEY:json.dumps(source())},name=original.name,branch_name=f'native-adapter-{index}')
        files.append(file);predicates[id(file)]=lambda original=original:session.file_active(original)
    policy.validate_generation([*adapter_files,*files],model)
    proxy=SimpleNamespace(file_active=lambda file:predicates[id(file)]())
    cleanup=policy.install_generation(proxy,files,model)
    def restore():
        cleanup()
        for module,previous,current in reversed(bindings):
            current.active=False
            if getattr(module,'_moss_convrot_bound',None) is current:
                while previous is not None and not previous.active:previous=previous.previous
                if previous is None:module.__dict__.pop('_moss_convrot_bound',None)
                else:module._moss_convrot_bound=previous
    try:
        for row,record in zip(rows,records):
            module=row['control'];previous=getattr(module,'_moss_convrot_bound',None)
            current=SimpleNamespace(model=weakref.ref(model),previous=previous,active=True,record=deepcopy(record));module._moss_convrot_bound=current
            bindings.append((module,previous,current))
        session.own_cleanup(component,restore)
    except BaseException:
        restore();raise
    return restore
