"""Optional checkpoint sidecars, published atomically with the converted model."""
from copy import deepcopy
import json
from pathlib import Path
import re

import torch

from .optimizer import remap_ema, remap_named_optimizer,infer_prefix


def validate_boundary(state):
    if (not isinstance(state,dict) or state.get('occurrence_gradients')
            or type(state.get('global_step')) is not int or state['global_step']<0
            or type(state.get('gradient_accumulation_steps',1)) is not int
            or state.get('gradient_accumulation_steps',1)<1
            or state['global_step'] % state.get('gradient_accumulation_steps',1)):
        raise ValueError('Depth resume requires a saved optimizer boundary without pending gradients')


def validate_request(options,stem):
    if not options.get('resume_state'):return
    state=json.loads(Path(options['resume_state']).read_text(encoding='utf-8'))
    validate_boundary(state)
    match=re.search(r'_step_(\d+)(?=_|$)',stem)
    if match is None or int(match.group(1))!=state['global_step']:
        raise ValueError('Resumed depth output name must include its saved _step_<global_step>')


def sidecar_writer(options, plan, student, stem,*,source=None,teacher=None):
    paths = {key:Path(options[key]).resolve(strict=True) for key in
             ('resume_optimizer','resume_ema','resume_state') if options.get(key)}
    if paths and plan['architecture']=='moss_image':
        if source is None or teacher is None:raise ValueError('MOSS depth resume requires its verified source model')
        validate_request(options,stem)
        from core.models.moss_image.depth_resume import create_writer
        return create_writer(options,plan,student,stem,source,teacher)
    if paths and 'resume_state' not in paths:
        raise ValueError('Optimizer or EMA continuation requires the matching training state JSON')
    state = json.loads(paths['resume_state'].read_text(encoding='utf-8')) if paths else None
    if state is not None:
        validate_request(options,stem)
        state['dit_depth_conversion'] = deepcopy(plan)
        if 'dit_rewiring_spec' in state:
            state['dit_rewiring_spec'] = deepcopy(plan['target_topology'])
        # The receipt describes the original operation; applying it again would be incorrect.
        state['dit_structure_transition'] = None
    identities = {key:(p.stat().st_size,p.stat().st_mtime_ns) for key,p in paths.items()}

    def write(directory):
        prefix = options['resume_prefix']
        if state is not None:
            (directory/(stem+'_state.json')).write_text(json.dumps(state,indent=2),encoding='utf-8')
        if 'resume_optimizer' in paths:
            payload = torch.load(paths['resume_optimizer'],map_location='cpu',weights_only=True,mmap=True)
            if payload.get('_sushi_ming_runtime',{}).get('gradients'):
                raise ValueError('Depth conversion requires a Ming boundary without pending gradients')
            if '_sushi_fused_group_states' in payload:
                chunks=payload['_sushi_fused_group_states']
                prefix=infer_prefix([name for chunk in chunks for group in chunk.get('_sushi_param_names',[]) for name in group],plan,prefix)
                payload = dict(payload,_sushi_fused_group_states=[remap_named_optimizer(s,plan,prefix=prefix,reset_fitted=options['resume_reset_fitted'])
                    for s in chunks])
            else:
                payload = remap_named_optimizer(payload,plan,prefix=prefix,reset_fitted=options['resume_reset_fitted'])
            torch.save(payload,directory/(stem+'_optimizer.pt'))
        if 'resume_ema' in paths:
            ema = torch.load(paths['resume_ema'],map_location='cpu',weights_only=True,mmap=True)
            ema_prefix=infer_prefix(ema['shadow'],plan,prefix)
            ema = dict(ema,shadow=remap_ema(ema['shadow'],plan,dict(student.named_parameters()),prefix=ema_prefix,reset_fitted=options['resume_reset_fitted']))
            torch.save(ema,directory/(stem+'_ema_state.pt'))
        if any((p.stat().st_size,p.stat().st_mtime_ns)!=identities[key] for key,p in paths.items()):
            raise ValueError('Depth resume source changed during publication')
    return write
