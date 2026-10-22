"""Owned FP8/native base replay for Control windows and mixed adapter requests."""
import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from . import fp8_base as fp8


def validate_base(model,control):
    modules=getattr(control,'controls',[control])
    trained=getattr(model,'_moss_fp8_record',None)
    for module in modules:
        record=getattr(module,'_moss_fp8_record',None)
        bound=getattr(module,'_moss_fp8_bound',None)
        registered=bound is not None and bound.active and bound.model() is model
        if trained is not None:
            if record!=trained:raise ValueError('MOSS Control FP8 base differs from the training model')
        elif record is not None or getattr(model,'_moss_fp8_generation',[]):
            if not registered:raise ValueError('MOSS Control requires registered FP8/native base execution')


def install_generation(session,adapter_files,model,control,component,metadata=None):
    if control is None:return lambda:None
    entries=getattr(control,'entries',None)
    if entries is None:entries=[dict(control=control,strength=1.,start=0,end=1000)]
    if metadata is not None and len(metadata)!=len(entries):raise ValueError('MOSS Control metadata count differs')
    files=[];predicates={};bindings=[]
    for index,row in enumerate(entries):
        module=row['control'];record=getattr(module,'_moss_fp8_record',None)
        label=(metadata or [{}]*len(entries))[index].get('path',f'control-{index}')
        file=SimpleNamespace(metadata={} if record is None else {fp8.KEY:json.dumps(record,sort_keys=True)},
            name='Control:'+Path(label).name,branch_name=f'control-{index}',step_range=(row['start'],row['end']),kind='control')
        files.append(file)
        predicates[id(file)]=lambda row=row:bool(row['strength']) and row['start']<=getattr(control,'position',0)<row['end']
    prepared=fp8.prepare_generation(files,model)
    force=bool(getattr(model,'_moss_fp8_generation',[]))
    if not prepared and not force:return lambda:None
    native=[file for file in adapter_files if fp8.read_record(file.metadata) is None]
    proxy=SimpleNamespace(file_active=lambda file:predicates[id(file)]() if id(file) in predicates else session.file_active(file))
    cleanup=fp8.install_generation(proxy,[*native,*files],model,prepared,namespace='moss-fp8-control',force=force)
    def restore():
        cleanup()
        for module,previous,current in reversed(bindings):
            current.active=False
            if getattr(module,'_moss_fp8_bound',None) is current:
                while previous is not None and not previous.active:previous=previous.previous
                if previous is None:module.__dict__.pop('_moss_fp8_bound',None)
                else:module._moss_fp8_bound=previous
    try:
        for row in entries:
            module=row['control'];previous=getattr(module,'_moss_fp8_bound',None)
            current=SimpleNamespace(model=weakref.ref(model),previous=previous,active=True);module._moss_fp8_bound=current
            bindings.append((module,previous,current))
        session.own_cleanup(component,restore)
    except BaseException:
        restore();raise
    return restore
