"""Exact pixel-grid corrections for legacy MOSS Parent fine features."""
import torch
from torch import nn
from torch.nn import functional as F

FORMAT='spatial_v1'


def allocate(pair):
    if 'moss_parent_input' not in pair.declaration:return
    if pair.declaration['moss_parent_input']!=FORMAT:raise ValueError('Unknown MOSS Parent input port')
    d,c=pair.hidden,pair.channels
    pair.parent_input_halo=nn.Parameter(torch.zeros(d,c,3,3))
    pair.parent_input_bias=nn.Parameter(torch.zeros(d))
    if pair.declaration.get('noise_policy') is not None:pair.parent_input_noise=nn.Parameter(torch.zeros(d,c,3,3))


@torch.no_grad()
def prepare(model,source):
    module=getattr(model,'parent_token_io',None)
    if module is None:return None
    fine=module.features.fine_input;a=source.input.projection
    if type(fine) is not nn.Linear or fine.bias is not None or fine.in_features!=a.out_channels:
        raise ValueError('MOSS spatial Parent input differs from its source channels')
    weight=fine.weight.detach().double().cpu()
    kernel=torch.einsum('dc,cnij->dnij',weight,a.weight.double().cpu())
    center=kernel[:,:,1,1].clone();kernel[:,:,1,1]=0
    bias=weight@a.bias.double().cpu()
    with torch.device('meta'):replacement=nn.Linear(a.in_channels,fine.out_features,bias=False)
    replacement.weight=nn.Parameter(center.to(fine.weight).clone(),requires_grad=fine.weight.requires_grad)
    replacement.train(fine.training)
    noise=None
    if hasattr(source,'noise_alignment'):
        alignment=source.noise_alignment;old=source.declaration['old_channels']
        delta=-alignment.incoming.double().cpu();delta[:,:,1,1]+=alignment.white[:,:,0,0].double().cpu()
        noise=torch.einsum('dc,cnij->dnij',weight[:,:old],delta)
    values=[kernel,bias,replacement.weight]+([] if noise is None else [noise])
    if any(not torch.isfinite(value).all() for value in values):raise ValueError('MOSS spatial Parent folding is nonfinite')
    return dict(fine=replacement,halo=kernel,bias=bias,noise=noise)


@torch.no_grad()
def apply(model,pair,plan):
    if plan is None:return
    pair.parent_input_halo.copy_(plan['halo']);pair.parent_input_bias.copy_(plan['bias'])
    if plan['noise'] is not None:pair.parent_input_noise.copy_(plan['noise'])
    model.parent_token_io.features.fine_input=plan['fine']


def bind(model,context,index,batch,partition):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None or pair.declaration.get('moss_parent_input') is None:return
    from .vae_alignment import DirectBoundary
    from core.rewiring.parent_grid import _state
    from core.models.components.vae_registry import _unpack_2x2
    parent=getattr(model,'parent_token_io',None)
    if parent is None or not isinstance(context,DirectBoundary):raise ValueError('MOSS spatial Parent correction requires its codec boundary')
    raw=context.raw if context.canvas is None else _unpack_2x2(context.canvas)
    estimate=context.estimate if context.canvas is None else context.full_estimate
    raw=raw[index:index+1].to(pair.parent_input_halo)
    sigma=context.sigma[index:index+1].reshape(-1,1,1,1).to(raw)
    local=F.conv2d(raw,pair.parent_input_halo,padding=1)+(1-sigma)*pair.parent_input_bias[None,:,None,None]
    if hasattr(pair,'parent_input_noise'):
        if estimate is None:raise ValueError('MOSS spatial Parent noise correction lost its estimate')
        noise=F.conv2d(estimate[index:index+1].to(pair.parent_input_noise),pair.parent_input_noise,padding=1)
        local=local+sigma*noise.to(local)
    if partition is not None:
        box=partition.box;local=local[...,box.top*2:box.bottom*2,box.left*2:box.right*2]
    _state(parent)['local_correction']=local.permute(0,2,3,1).unsqueeze(1).expand(batch,1,-1,-1,-1)


def validate(model):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None or pair.declaration.get('moss_parent_input') is None:return
    parent=getattr(model,'parent_token_io',None)
    topology=getattr(model,'_residual_unet_spec',None) or {}
    if (parent is None or not topology.get('parent_grid') or parent.patch!=2
            or parent.features.fine_input.in_features!=pair.channels
            or parent.features.fine_input.out_features!=pair.hidden):
        raise ValueError('MOSS spatial Parent correction requires its saved fine-input topology')
