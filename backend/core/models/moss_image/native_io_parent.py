"""Fold legacy codec input into the learned parent fine-feature path."""
from contextlib import contextmanager
import torch
from torch import nn
from core.models.components.parent_grid import ParentGrid,phase_gain
from core.rewiring.parent_grid import ParentTokenIO

FORMAT='moss-native-parent-fold-v1'
RETAIN_FORMAT='moss-native-parent-retain-v1'


def alignment_grid(declaration,topology):
    hidden=declaration.get('hidden_grid')
    if hidden is None:return None
    from core.models.components.latent_adapter import validate_declaration
    from core.models.components.parent_grid import ParentGrid
    d=validate_declaration(dict(declaration));grid=ParentGrid.read(hidden)
    if (not topology or grid!=ParentGrid.read(topology.get('parent_grid'))
            or grid.target_stride!=d['new_scale']*2
            or grid.source_stride!=d.get('source_token_stride',d['old_scale']*2)):
        raise ValueError('Native IO hidden grid disagrees with saved Parent topology or codec strides')
    return dict(hidden_grid=grid.declaration(),source_token_stride=grid.source_stride,
        old_scale=d['old_scale'],new_scale=d['new_scale'])


@torch.no_grad()
def prepare(model,record):
    module=getattr(model,'parent_token_io',None)
    spec=getattr(model,'_residual_unet_spec',None) or {}
    alignment=alignment_grid(model.vae_latent_bridge.declaration,spec)
    if module is None and not spec.get('parent_grid'):return None
    if not isinstance(module,ParentTokenIO) or module.grid!=ParentGrid.read(spec.get('parent_grid')):
        raise ValueError('Native IO requires a declared spatial parent port')
    fine=module.features.fine_input;phase=module.features.phase
    if model.vae_latent_bridge.declaration.get('channel_io')=='target_channels_v1':
        channels=record['channels'];hidden=model.config.dim
        if (type(fine) is not nn.Linear or fine.bias is not None or fine.weight.shape!=(hidden,channels)
                or phase.shape!=(module.features.factor**2,hidden) or module.patch!=2
                or module.layout.in_channel_order!='outer' or module.layout.out_channel_order!='outer'):
            raise ValueError('Target IO Parent features differ from native codec coordinates')
        return dict(fine=fine,phase=phase,retained=True,receipt=dict(format=RETAIN_FORMAT,
            from_channels=channels,to_channels=channels,width=hidden,factor=module.features.factor,
            bias='unchanged',spatial_halos='not-applicable',**({} if alignment is None else dict(alignment=alignment))))
    bridge=model.vae_latent_bridge.input.projection
    old,new=bridge.weight.shape[:2];hidden=model.config.dim
    if (new!=record['channels'] or type(fine) is not nn.Linear or fine.bias is not None or fine.weight.shape!=(hidden,old)
            or phase.shape!=(module.features.factor**2,hidden) or module.patch!=2
            or module.layout.in_channel_order!='outer' or module.layout.out_channel_order!='outer'):
        raise ValueError('Native IO parent feature geometry differs from its codec')
    weight=fine.weight.detach().double()@bridge.weight[:,:,1,1].to(dtype=torch.float64,device=fine.weight.device)
    offset=fine.weight.detach().double()@bridge.bias.to(dtype=torch.float64,device=fine.weight.device)
    gains=phase_gain(torch.arange(len(phase),device=phase.device),hidden).double()
    folded=phase.detach().double()+gains*offset.to(phase.device)
    weight=weight.to(fine.weight);folded=folded.to(phase)
    if not torch.isfinite(weight).all() or not torch.isfinite(folded).all():raise ValueError('Native IO parent folding overflowed')
    with torch.device('meta'):replacement=nn.Linear(new,hidden,bias=False)
    replacement.weight=nn.Parameter(weight.clone(),requires_grad=fine.weight.requires_grad)
    replacement.train(fine.training)
    return dict(fine=replacement,phase=nn.Parameter(folded.clone(),requires_grad=phase.requires_grad),
        receipt=dict(format=FORMAT,from_channels=old,to_channels=new,width=hidden,factor=module.features.factor,
            bias='phase-carrier',spatial_halos='discarded',
            **({} if alignment is None else dict(alignment=alignment))))


def apply(model,plan):
    if plan is None:return
    model.parent_token_io.features.fine_input=plan['fine']
    model.parent_token_io.features.phase=plan['phase']


def read(record,source,target,topology):
    from core.models.components.parent_grid import ParentGrid
    fields={'format','from_channels','to_channels','width','factor','bias','spatial_halos'}
    if (not isinstance(record,dict) or set(record) not in (fields,fields|{'alignment'}) or record.get('format') not in (FORMAT,RETAIN_FORMAT)
            or record.get('bias')!=('unchanged' if record.get('format')==RETAIN_FORMAT else 'phase-carrier')
            or record.get('spatial_halos')!=('not-applicable' if record.get('format')==RETAIN_FORMAT else 'discarded')
            or record.get('format')==RETAIN_FORMAT and record.get('from_channels')!=record.get('to_channels')
            or any(type(record.get(k)) is not int or record[k]<1 for k in ('from_channels','to_channels','width','factor'))
            or record['from_channels']*4!=source['latent_channels'] or record['to_channels']*4!=target['latent_channels']
            or record['width']!=source['dim'] or not topology or not topology.get('parent_grid')
            or record['factor']!=ParentGrid.read(topology['parent_grid']).ratio[0]):
        raise ValueError('Invalid native IO parent folding receipt')
    if 'alignment' in record:
        a=record['alignment']
        if (not isinstance(a,dict) or set(a)!={'hidden_grid','source_token_stride','old_scale','new_scale'}
                or any(type(a.get(k)) is not int or a[k]<1 for k in ('source_token_stride','old_scale','new_scale'))):
            raise ValueError('Invalid native IO hidden-grid receipt')
        grid=ParentGrid.read(a['hidden_grid'])
        if (grid!=ParentGrid.read(topology['parent_grid']) or grid.source_stride!=a['source_token_stride']
                or grid.target_stride!=a['new_scale']*2 or grid.source_stride%a['old_scale']):
            raise ValueError('Native IO hidden-grid receipt disagrees with topology/codec')
    return dict(record)


@torch.no_grad()
def regression_rows(module,features,head,target):
    """Linearize phase selection/averaging before fitting channel-independent heads."""
    b,n,width=features.shape
    if width<1 or target.ndim!=4 or target.shape[0]!=b or target.shape[1]%4:
        raise ValueError('Parent regression requires packed native targets')
    basis=features.new_zeros(b,n,4,width,4)
    for phase in range(4):basis[:,:,phase,:,phase]=features
    mapped=module.readout(basis.flatten(2),head)
    count=target.shape[-2]*target.shape[-1]
    if mapped.shape!=(b,count,width*16):raise ValueError('Parent regression readout geometry differs')
    design=mapped.reshape(b,count,4,width,4).permute(0,1,4,2,3).flatten(-2)
    expected=target.flatten(2).transpose(1,2).reshape(b,count,-1,4).transpose(2,3)
    return design,expected


@contextmanager
def base_forward_context(model):
    # Direct base calls bypass root hooks but still execute the Parent head hooks.
    module=getattr(model,'parent_token_io',None)
    if module is None:
        yield
        return
    from core.rewiring.parent_grid import _calls
    token=_calls.set(_calls.get()+((module,dict(packets=[],head=None)),))
    try:yield
    finally:_calls.reset(token)
