"""Intentional ReLoRA reset moments keep their saved group and LR ownership."""
import re
from pathlib import Path

KEY='moss_relora_named_reset'


def empty_names(state):
    groups=state.get('param_groups',[]);names=state.get('_sushi_param_names',[])
    if len(groups)!=len(names):raise ValueError('MOSS reset optimizer names are missing')
    seen=set();ids=set();empty=[]
    for group,labels in zip(groups,names):
        if len(group['params'])!=len(labels):raise ValueError('MOSS reset optimizer name count differs')
        for pid,name in zip(group['params'],labels):
            if not isinstance(name,str) or name in seen or pid in ids:raise ValueError('MOSS reset optimizer ownership is ambiguous')
            seen.add(name);ids.add(pid)
            entry=state['state'].get(pid)
            if entry is None or entry=={}:empty.append(name)
            elif not isinstance(entry,dict):raise ValueError('MOSS reset optimizer moments are malformed')
    if state['state'].keys()-ids:raise ValueError('MOSS reset optimizer has foreign moment IDs')
    return sorted(empty)


def capture(trainer,step,states):
    if (len(states)!=1 or not getattr(trainer,'merge_count',0)
        or getattr(trainer,'optimizer_reset_strategy',None)!='full_reset'):return {}
    missing=empty_names(states[0])
    if not missing:return {}
    last=getattr(trainer,'_moss_relora_last_merge_step',None)
    if type(last) is not int or not 0<last<=step:raise ValueError('MOSS reset optimizer has no valid merge boundary')
    return {KEY:dict(format='moss-relora-named-reset-v1',step=step,last_merge_step=last,
        merges=trainer.merge_count,optimizer=states[0]['_sushi_opt_class'],empty=missing)}


def restore(trainer,payload,states,optimizers):
    marker=payload.get(KEY)
    if len(states)!=1 or len(optimizers)!=1:
        if marker is not None:raise ValueError('MOSS named reset requires one optimizer')
        return False
    state=states[0]
    active=(getattr(trainer,'_moss_relora_restored_merges',0)>0
        and getattr(trainer,'optimizer_reset_strategy',None)=='full_reset')
    if marker is None:
        if active and (not state['state'] or empty_names(state)):raise ValueError('MOSS legacy empty ReLoRA optimizer requires a named reset record')
        return False
    keys={'format','step','last_merge_step','merges','optimizer','empty'}
    if (not active or not isinstance(marker,dict) or set(marker)!=keys
        or marker['format']!='moss-relora-named-reset-v1'
        or type(marker['step']) is not int or type(marker['last_merge_step']) is not int
        or not 0<marker['last_merge_step']<=marker['step']
        or type(marker['merges']) is not int or marker['merges']!=trainer.merge_count
        or marker['merges']!=trainer._moss_relora_restored_merges):
        raise ValueError('MOSS named reset record differs from this ReLoRA run')
    match=re.search(r'_step_(\d+)',Path(trainer._loaded_checkpoint_path).name)
    last=getattr(trainer,'_moss_relora_last_merge_step',None)
    if match is None or int(match.group(1))!=marker['step'] or last is not None and last!=marker['last_merge_step']:
        raise ValueError('MOSS named reset merge/checkpoint boundary differs')
    optimizer=optimizers[0];names=trainer._build_ema_param_name_map()
    current=[[names[id(p)] for p in group['params']] for group in optimizer.param_groups]
    if (marker['optimizer']!=type(optimizer).__name__ or state.get('_sushi_opt_class')!=marker['optimizer']
        or state.get('_sushi_param_names')!=current or marker['empty']!=empty_names(state) or not marker['empty']
        or len(state['param_groups'])!=len(optimizer.param_groups)):
        raise ValueError('MOSS named reset class/ownership/empty moments differ')
    for saved,live in zip(state['param_groups'],optimizer.param_groups):
        if any(saved.get(key)!=live.get(key) for key in ('name','component')):raise ValueError('MOSS named reset group identity differs')
        for pid,p in zip(saved['params'],live['params']):
            entry=state['state'].get(pid)
            if entry and not trainer._optimizer_state_entry_fits_param(entry,p):raise ValueError('MOSS named reset moment shape differs')
    optimizer.load_state_dict({key:value for key,value in state.items() if key!='_sushi_param_names'})
    from core.training.base_trainer import assert_loaded_state_host_resident
    assert_loaded_state_host_resident(trainer,[optimizer])
    trainer._moss_relora_last_merge_step=marker['last_merge_step']
    trainer._empty_runtime_optimizer_verified=True
    print(f"[MOSS ReLoRA] Restored {len(marker['empty'])} intentional empty moments with saved groups and learning rates")
    return True
