"""Matched original-codec capacity controls; no production model is mutated."""
import math

import torch

PROFILES=('28f','6f16c6f','2f24c2f','28f_cnn8','6f16c6f_cnn16','2f24c2f_cnn24')


def configure(model, profile, fine_width):
    from core.models.anima.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec,validate_spec,OPERATORS,preview_plan
    if profile not in PROFILES or len(model.blocks)!=28 or getattr(model,'_residual_unet_spec',None):
        raise ValueError('Capacity controls require an original flat28 Anima source')
    if getattr(model,'vae_latent_bridge',None) is not None or model.in_channels!=model.out_channels:
        raise ValueError('Capacity controls require native original-codec IO')
    if profile=='28f':
        return dict(profile=profile,topology=None,blocks_N=[4096]*28,cnn_blocks=[],fine_width=0)
    interval=(10,18) if profile=='28f_cnn8' else (6,22) if profile.startswith('6f') else (2,26)
    start,end=interval
    region=dict(id='middle',stream='main',parent=None,start_block=start,end_block=end,
        down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))
    spec=build_spec('anima',[dict(name='main',block_count=28)],[region],native_config(model),
                    detail_skip='adaptive_parent_v1')
    cnn='_cnn' in profile
    if cnn:
        spec=validate_spec(dict(spec,multiscale_regions=[dict(region='middle',width=fine_width)]))
    restore_topology(model,spec)
    preview=preview_plan(spec,64,64)
    return dict(profile=profile,topology=spec,blocks_N=[b['tokens'] for b in preview['blocks']],
        cnn_blocks=list(range(start,end)) if cnn else [],fine_width=fine_width if cnn else 0,
        initialization='Inherited native blocks; pooled residual-delta boundary; adaptive skip0; fine conv2/feedback0')


def freeze_conditioner(model, groups=None):
    from examples.anima_random_native_control import fingerprint
    model.llm_adapter.requires_grad_(False).eval()
    if groups is not None:
        assert not {id(p) for p in model.llm_adapter.parameters()} & {
            id(p) for group in groups for p in group['params']}
        assert not any(group.get('component')=='adapter' or group.get('name')=='llm_adapter' for group in groups)
    assert all(p.grad is None for p in model.llm_adapter.parameters())
    return fingerprint(model.llm_adapter)


def fine_groups(model, groups, factor):
    if not math.isfinite(factor) or factor<=0:
        raise ValueError('Fine LR multiplier must be finite and positive')
    ids={id(p) for n,p in model.named_parameters() if n.startswith('rewiring_multiscale.')}
    if not ids:return groups
    result=[]
    for group in groups:
        fine=[p for p in group['params'] if id(p) in ids]
        other=[p for p in group['params'] if id(p) not in ids]
        if other:result.append(dict(group,params=other))
        if fine:result.append(dict(group,params=fine,name=group['name']+'_fine_cnn',lr=group['lr']*factor))
    before=[id(p) for g in groups for p in g['params']]
    after=[id(p) for g in result for p in g['params']]
    assert len(after)==len(set(after))==len(before) and set(after)==set(before)
    return result


def native_metadata(model, report):
    from core.models.anima.residual_unet import native_config,model_topology_metadata
    from core.rewiring.spec import canonical_json
    return dict(transformer_config=canonical_json(native_config(model)),**model_topology_metadata(model),
        model_profile=report['model_profile'],source_sha256=report['source_sha256'],
        structure_profile=report['structure']['profile'],format='Experimental native DiT; original VAE/TE companion required')


class FineObservations:
    def __init__(self, model):
        self.parameters={n:p for n,p in model.named_parameters() if n.startswith('rewiring_multiscale.')}
        self.initial={n:p.detach().cpu().clone() for n,p in self.parameters.items()}
        self.enabled=False
        self.activations={}
        self.handles=[]
        compact=getattr(model,'rewiring_multiscale',None)
        if compact is not None:
            for region,stage in compact.regions.items():
                selected=[('encoder',stage.encoder),('decoder',stage.decoder)]
                keys=list(stage.steps)
                for index in (keys[0],keys[-1]):
                    selected.extend((f'{index}.{name}',getattr(stage.steps[index],name)) for name in ('conv2','feedback'))
                for name,module in selected:
                    self.handles.append(module.register_forward_hook(self.capture(region+'.'+name)))

    def capture(self,name):
        def hook(module,args,output):
            if not self.enabled:return
            from torch.nn import functional as F
            value=output.detach().float()
            detail=value-F.interpolate(F.avg_pool2d(value,2),size=value.shape[-2:],mode='nearest')
            self.activations[name]=dict(rms=float(value.square().mean().sqrt()),
                                        child_difference_rms=float(detail.square().mean().sqrt()))
        return hook

    @staticmethod
    def role(name):
        return next((key for key in ('feedback','conv2','conv1','condition','coarse','encoder','decoder')
                     if key in name.split('.')), 'normalization')

    def gradients(self):
        sums={}
        for name,p in self.parameters.items():
            if p.grad is not None:
                role=self.role(name)
                sums[role]=sums.get(role,0.)+float(p.grad.detach().float().square().sum())
        return {key:value**.5 for key,value in sums.items()}

    def weights(self):
        sums={}
        for name,p in self.parameters.items():
            delta=p.detach().cpu().float()-self.initial[name].float()
            role=self.role(name)
            sums[role]=sums.get(role,0.)+float(delta.square().sum())
        return {key:value**.5 for key,value in sums.items()}

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        self.initial.clear()


def lr_multiplier(update, updates, warmup, cosine_tail):
    if update<=warmup:return (update-1)/max(warmup,1)
    if not cosine_tail:return 1.
    fraction=(update-warmup)/max(updates-warmup,1)
    return .1+.9*(1+math.cos(math.pi*min(fraction,1.)))/2
