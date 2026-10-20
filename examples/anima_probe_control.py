"""Cooperative audit stopping and atomic, resumable training snapshots."""
import hashlib
import json
from pathlib import Path
import uuid


def pause_requested(output,update,stop_after=None):
    return (Path(output)/'pause.request.json').exists() or (stop_after is not None and update>=stop_after)


def save_snapshot(directory,model,optimizer,*,update,source_sha256,extra,metadata=None):
    import torch
    from safetensors.torch import save_file
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    stem=f'u{update:05d}_{uuid.uuid4().hex[:8]}'
    weights=directory/(stem+'.safetensors');state=directory/(stem+'.training.pt')
    if weights.exists() or state.exists():raise FileExistsError('Snapshot update already exists')
    def cpu(value):
        if torch.is_tensor(value):return value.detach().cpu().contiguous()
        if isinstance(value,dict):return {key:cpu(item) for key,item in value.items()}
        if isinstance(value,list):return [cpu(item) for item in value]
        if isinstance(value,tuple):return tuple(cpu(item) for item in value)
        return value
    save_file(cpu(model.state_dict()),str(weights)+'.tmp',metadata={
        'format':'experimental DiT overlay',**(metadata or {}),
        'source_sha256':source_sha256,'updates':str(update)})
    torch.save(cpu(dict(optimizer=optimizer.state_dict(),update=update,source_sha256=source_sha256,extra=extra)),str(state)+'.tmp')
    Path(str(weights)+'.tmp').replace(weights)
    Path(str(state)+'.tmp').replace(state)
    def digest(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    manifest=dict(update=update,source_sha256=source_sha256,weights=str(weights.resolve()),
        training_state=str(state.resolve()),weights_sha256=digest(weights),training_state_sha256=digest(state))
    temporary=directory/'latest.json.tmp'
    temporary.write_text(json.dumps(manifest,indent=2),encoding='utf-8');temporary.replace(directory/'latest.json')
    return manifest


def legacy_bound(weight):
    import torch
    kernels=weight.detach().double().permute(2,3,0,1).flatten(0,1)
    return float(torch.linalg.svdvals(kernels)[:,0].sum())


def configure_gain(model,scale,*,compensate=False,cap=3.):
    import torch
    pair=model.vae_latent_bridge;old=pair.declaration['old_channels']
    assert old==16 and pair.declaration['passthrough']=='full'
    weight=pair.output.projection.weight
    before=legacy_bound(weight[:,:old])
    with torch.no_grad():
        weight[:,:old].mul_(scale)
        if compensate:
            from core.models.components.split_linear import SplitLinear
            head=model.final_layer.linear
            if isinstance(head,SplitLinear):head.weight_kept.div_(scale)
            else:
                rows=torch.tensor([phase*80+c for phase in range(4) for c in range(old)],device=head.weight.device)
                head.weight[rows]=head.weight[rows]/scale
    after=legacy_bound(weight[:,:old])
    if after>cap:raise ValueError('Configured scale does not satisfy the convolution gain bound')
    return dict(scale=scale,head_compensation=compensate,cap=cap,before_upper_bound=before,
                after_upper_bound=after,noise_residual_and_input_unchanged=True,projections=0)


def project_gain(model,cap):
    import torch
    weight=model.vae_latent_bridge.output.projection.weight[:,:16]
    bound=legacy_bound(weight)
    if bound>cap:
        with torch.no_grad():weight.mul_(cap/bound)
        return True
    return False
