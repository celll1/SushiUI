"""Native-width channel bases shared by calibrated codec boundaries."""
from dataclasses import dataclass
from math import isqrt
import weakref

import torch
from torch.nn import functional as F

POLICY = 'native_channel_basis_v1'


def select_declaration(declaration, config, *, architecture):
    from api.param_defaults import TRAINING_DEFAULTS
    mode = config.get('vae_swap_channel_policy',TRAINING_DEFAULTS['vae_swap_channel_policy'])
    if mode not in ('auto','target','legacy'):
        raise ValueError('Unknown VAE swap channel policy')
    if mode == 'legacy':
        raise ValueError('Legacy VAE-swap channel layouts are restore-only; use target for a fresh swap')
    if architecture == 'anima':
        return declaration
    if declaration.get('grid_transport') is not None:
        raise ValueError('Native channel initialization requires native diffusion grids')
    result = dict(declaration,channel_io=POLICY)
    result.pop('passthrough',None)
    return result


def _resolve(root, path):
    from .latent_io import _resolve as resolve
    if path.startswith('unet.') and not hasattr(root,'unet'):
        path = path[5:]
    return resolve(root,path)[2]


def _phases(value, before, after, *, sum_preserving=False):
    if before == after:
        return value
    a,b = isqrt(before),isqrt(after)
    if a*a != before or b*b != after:
        raise ValueError('Changing native patch phases requires square spatial patches')
    shape = value.shape
    result = F.interpolate(value.reshape(-1,1,a,a),size=(b,b),mode='bilinear',align_corners=False)
    if sum_preserving:result = result*(before/after)
    return result.reshape(*shape[:-1],after)


def fold_input(weight, basis, spec, *, target_shape):
    old,new = basis.shape
    extra,repeat = spec.extra_in_channels,spec.in_repeat
    if spec.in_kind == 'conv':
        value = weight.reshape(weight.shape[0],repeat,old+extra,*weight.shape[2:])
        latent = torch.einsum('drck,cn->drnk',value[:,:,:old].flatten(3),basis)
        value = torch.cat((latent,value[:,:,old:].flatten(3)),2)
        if value.shape[-1] != torch.tensor(target_shape[2:]).prod():
            if len(weight.shape)!=4 or len(target_shape)!=4:
                raise ValueError('Native input kernel changes require a spatial convolution')
            before = weight.shape[-1]*weight.shape[-2]
            value = _phases(value,before,target_shape[-1]*target_shape[-2],sum_preserving=True)
        return value.reshape(target_shape)
    phases = weight.shape[1]//(repeat*(old+extra))
    value = weight.reshape(weight.shape[0],repeat,old+extra,phases) if spec.in_channel_order=='outer' else weight.reshape(weight.shape[0],repeat,phases,old+extra).transpose(2,3)
    latent = torch.einsum('drck,cn->drnk',value[:,:,:old],basis)
    value = torch.cat((latent,value[:,:,old:]),2)
    value = _phases(value,phases,target_shape[1]//(repeat*(new+extra)),sum_preserving=True)
    if spec.in_channel_order=='inner':value=value.transpose(2,3)
    return value.reshape(target_shape)


def fold_output(weight, basis, spec, *, target_shape, old_channels):
    transposed=spec.out_kind=='conv_transpose' and weight.ndim>2
    if transposed:
        weight=weight.transpose(0,1)
        target_shape=(target_shape[1],target_shape[0],*target_shape[2:])
    phases = weight.shape[0]//old_channels
    tail = weight.shape[1:]
    value = weight.reshape(old_channels,phases,-1) if spec.out_channel_order!='inner' else weight.reshape(phases,old_channels,-1).transpose(0,1)
    value = torch.einsum('cn,cpd->npd',basis,value)
    # Phase resize does not alter the output feature/kernel axis.
    value = _phases(value.transpose(1,2),phases,target_shape[0]//basis.shape[1]).transpose(1,2)
    if spec.out_channel_order=='inner':value=value.transpose(0,1)
    value=value.reshape(target_shape)
    return value.transpose(0,1) if transposed else value


@dataclass
class ProjectionSeed:
    owner: object
    spec: object
    incoming: torch.Tensor
    outgoing: torch.Tensor
    output_bias: object
    old_channels: int
    uniform_groups: tuple = ()

    @classmethod
    def capture(cls, owner, spec, channels, *, uniform_groups=()):
        if getattr(owner,'parent_token_io',None) is not None:
            raise ValueError('Initialize native codec channels before attaching saved parent token IO')
        incoming,outgoing = _resolve(owner,spec.in_module),_resolve(owner,spec.out_module)
        return cls(weakref.ref(owner),spec,incoming.weight.detach().double().cpu().clone(),
            outgoing.weight.detach().double().cpu().clone(),
            None if getattr(outgoing,'bias',None) is None else outgoing.bias.detach().double().cpu().clone(),channels,uniform_groups)

    def prepare(self, basis):
        owner=self.owner()
        if owner is None:raise RuntimeError('Native channel calibration lost its projection owner')
        incoming,outgoing=_resolve(owner,self.spec.in_module),_resolve(owner,self.spec.out_module)
        iw=fold_input(self.incoming,basis,self.spec,target_shape=incoming.weight.shape)
        if self.uniform_groups:
            before=self.incoming.reshape(self.incoming.shape[0],self.spec.in_repeat,self.old_channels,-1)
            after=iw.reshape(iw.shape[0],self.spec.in_repeat,basis.shape[1],-1)
            for group in self.uniform_groups:
                after[:,group]=before[:,group].sum(1,keepdim=True)/basis.shape[1]
        ow=fold_output(self.outgoing,basis,self.spec,target_shape=outgoing.weight.shape,old_channels=self.old_channels)
        if self.output_bias is not None:
            bias=fold_output(self.output_bias[:,None],basis,self.spec,
                target_shape=(outgoing.bias.numel(),1),old_channels=self.old_channels).flatten()
        result=[(incoming.weight,iw),(outgoing.weight,ow)]
        if self.output_bias is not None:result.append((outgoing.bias,bias))
        return result


@dataclass
class AuxiliaryInputSeed:
    owner: object
    module_name: str
    payload_name: str
    weights: dict
    channels: int
    phases: int
    order: str
    coordinates: int

    @classmethod
    def capture(cls,owner,module_name,payload_name,channels,*,phases,order,coordinates):
        module,payload=getattr(owner,module_name,None),getattr(owner,payload_name,None)
        if module is None and payload is None:return None
        weights={name:(getattr(module,name).weight if module is not None else payload['state'][name+'.weight'])
                 .detach().double().cpu().clone() for name in ('key','value','query')}
        if any(value.shape[1]!=channels*phases+coordinates for value in weights.values()):
            raise ValueError('Native side-input projection disagrees with source codec channels')
        return cls(weakref.ref(owner),module_name,payload_name,weights,channels,phases,order,coordinates)

    def prepare(self,basis):
        from .wiring import LatentIOSpec
        owner=self.owner()
        if owner is None:raise RuntimeError('Native side-input calibration lost its owner')
        module,payload=getattr(owner,self.module_name,None),getattr(owner,self.payload_name,None)
        spec=LatentIOSpec('','','packed_linear','packed_linear',self.order,self.order,self.phases,0,1,False)
        updates=[]
        for name,weight in self.weights.items():
            target=(getattr(module,name).weight if module is not None else payload['state'][name+'.weight'])
            latent=fold_input(weight[:,:self.channels*self.phases],basis,spec,
                target_shape=(target.shape[0],basis.shape[1]*self.phases))
            updates.append((target,torch.cat((latent,weight[:,self.channels*self.phases:]),1)))
        return updates


def bind_seed(pair, seed, *, trainer=None):
    if seed is not None:
        pair._native_projection_seeds = getattr(pair,'_native_projection_seeds',[]) + [seed]
    if trainer is not None:
        try:pair._native_ema_owner=weakref.ref(trainer)
        except TypeError:pair._native_ema_owner=lambda:trainer


def projection_spec(model, wiring, architecture):
    if wiring.latent_io is not None:return wiring.latent_io
    if architecture == 'sensenova':
        from .wiring import LatentIOSpec
        return LatentIOSpec('fm_modules.vision_model_mot_gen.embeddings.patch_embedding',
            'fm_modules.fm_head.conv2','conv','conv','','outer',1,0,1,True)
    raise ValueError(f'{architecture} requires its declared native channel projection port')


@torch.no_grad()
def initialize_pair(pair, incoming, outgoing):
    declaration=getattr(pair,'declaration',None)
    old,new=((declaration['old_channels'],declaration['new_channels']) if declaration is not None
             else (pair.source.latent_channels,pair.target.latent_channels))
    if (incoming.source_channels,incoming.target_channels,outgoing.source_channels,outgoing.target_channels)!=(new,old,old,new):
        raise ValueError('Native channel calibration directions disagree with codec geometry')
    seeds=getattr(pair,'_native_projection_seeds',None)
    if not seeds:raise ValueError('Native channel calibration requires bound native projection seeds')
    owner=getattr(pair,'_native_ema_owner',lambda:None)()
    if owner is not None and getattr(owner,'use_ema',False) and getattr(owner,'_ema_step_counter',0):
        raise ValueError('Native channel calibration requires an unstarted EMA initializer')
    a=incoming.projection.weight.detach().double().cpu()
    b=outgoing.projection.weight.detach().double().cpu()
    biases=[incoming.projection.bias.detach().double().cpu(),outgoing.projection.bias.detach().double().cpu()]
    if not all(torch.isfinite(value).all() for value in (a,b,*biases)):
        raise ValueError('Native channel calibration coefficients must be finite')
    center=(slice(None),slice(None),*([1]*(a.ndim-2)))
    u,s,vh=torch.linalg.svd(a[center],full_matrices=False)
    if getattr(pair,'noise_alignment',None) is not None and s[-1]<=s[0]*1e-12:
        raise ValueError('Gaussian native initialization requires full-rank source calibration')
    basis=u@vh
    complement=torch.eye(new,dtype=torch.float64)-basis.T@basis
    iw=torch.einsum('cn,ckz->nkz',basis,a.flatten(2)).reshape(new,new,*a.shape[2:])
    ow=torch.einsum('ocz,cn->onz',b.flatten(2),basis).reshape(new,new,*b.shape[2:])
    noise_out=ow.clone()
    iw[center]+=complement
    ow[center]+=complement
    ib=basis.T@biases[0]
    updates=[update for seed in seeds for update in seed.prepare(basis)]
    if any(parameter.shape!=value.shape or not torch.isfinite(value).all() for parameter,value in updates):
        raise ValueError('Native projection initialization disagrees with allocated finite IO')
    for parameter,value in updates:parameter.copy_(value.to(parameter))
    pair.input.initialize(iw.flatten(1).T,ib)
    pair.output.initialize(ow.flatten(1).T,outgoing.projection.bias)
    if hasattr(pair,'conditioning_basis'):pair.conditioning_basis.copy_(basis)
    noise=getattr(pair,'noise_alignment',None)
    if noise is not None:
        noise.incoming.copy_(iw)
        noise.outgoing.copy_(noise_out)
        noise.white.copy_(torch.eye(new).reshape(new,new,1,1))
        noise.calibrated.fill_(True);noise._ready=True
    pair._native_basis_receipt=dict(source_channels=old,target_channels=new,
        projected=old>new,source_center_rank=int((s>s[0]*1e-12).sum()),source_basis=basis.tolist())
    if owner is not None and getattr(owner,'use_ema',False):
        changed={id(parameter) for parameter,_ in updates}|{id(parameter) for parameter in pair.parameters()}
        for name,parameter in owner._ema_param_order:
            if id(parameter) in changed:
                shadow=owner.ema_shadow[name]
                shadow.copy_(parameter.detach().to(shadow))
    del pair._native_projection_seeds
    if hasattr(pair,'_native_ema_owner'):del pair._native_ema_owner
