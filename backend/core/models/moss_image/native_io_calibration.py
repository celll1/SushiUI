"""Two-stage plain patch IO regression with independent held-out receipts."""
from contextlib import contextmanager
import math
import torch


class RidgeProjection:
    def __init__(self, *, bias=False):
        self.bias=bias
        self.gram=self.rhs=None
        self.rows=0

    @torch.no_grad()
    def add(self, features, target):
        if features.ndim<2 or target.ndim<2 or features.shape[:-1]!=target.shape[:-1]:
            raise ValueError('Native IO regression requires paired feature rows')
        x,y=features.detach().double().reshape(-1,features.shape[-1]),target.detach().double().reshape(-1,target.shape[-1])
        if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Native IO regression requires nonempty finite samples')
        if self.bias:x=torch.cat((x,torch.ones_like(x[:,:1])),1)
        gram,rhs=x.T@x,x.T@y
        if self.gram is None:self.gram,self.rhs=gram,rhs
        else:
            if self.gram.shape!=gram.shape or self.rhs.shape!=rhs.shape:raise ValueError('Native IO regression geometry changed')
            self.gram.add_(gram);self.rhs.add_(rhs)
        self.rows+=len(x)

    @torch.no_grad()
    def finish(self, ridge):
        if type(ridge) not in (int,float) or not math.isfinite(ridge) or not 0<ridge<=1 or self.gram is None:
            raise ValueError('Native IO regression requires samples and ridge in (0,1]')
        diagonal=self.gram.diag();energy=(diagonal[:-1] if self.bias else diagonal).mean()
        if not torch.isfinite(energy) or energy<=0:raise ValueError('Native IO regression has no feature energy')
        penalty=torch.ones_like(diagonal)
        if self.bias:penalty[-1]=0
        result=torch.linalg.solve(self.gram+torch.diag(penalty*energy*ridge),self.rhs).T
        if not torch.isfinite(result).all():raise ValueError('Native IO regression produced nonfinite coefficients')
        return result


@contextmanager
def capture(model):
    records={'embedding':[],'readout':[],'summary':{},'parent_head':[],'case':None}
    target=getattr(getattr(model,'vae_latent_bridge',None),'declaration',{}).get('channel_io')=='target_channels_v1'
    def input_capture(layer,args,out):
        if target:
            from .native_io_target import embedding
            case=records['case'];index=0 if case is None else len(records['embedding'])%len(case['state'])
            out=embedding(model,case,index,out)
        records['embedding'].append(out.detach())
    handles=[model.video_embedder.register_forward_hook(input_capture),
        model.final_linear_video.register_forward_pre_hook(lambda m,args:records['readout'].append(args[0].detach()))]
    parent=getattr(model,'parent_token_io',None)
    if parent is not None:
        def parent_head(layer,args,out):
            from core.rewiring.parent_grid import _state
            head=_state(parent).get('readout')
            if head is None:raise ValueError('Parent calibration lost its completed head')
            records['parent_head'].append(dict(head))
        handles.append(model.final_linear_video.register_forward_hook(parent_head))
    summary=getattr(model,'moss_partition_global_adapter',None)
    if summary is not None:
        if summary.channel_io is not None:
            def corrected(layer,args,kwargs):
                values=layer.channel_projected(args[0],sigma=kwargs.get('sigma'),noise_estimate=kwargs.get('noise_estimate'))
                records['summary'].update({name:value.detach() for name,value in zip(('key','value','query'),values)})
            handles.append(summary.register_forward_pre_hook(corrected,with_kwargs=True))
        else:
            def hook(name):
                def save(m,args,out):records['summary'][name]=out.detach()
                return save
            handles.extend(getattr(summary,name).register_forward_hook(hook(name)) for name in ('key','value','query'))
    try:yield records
    finally:
        for handle in handles:handle.remove()


def rows(states):
    return states.flatten(2).transpose(1,2)


def validate_cases(cases,model,channels,*,cancel_check=None):
    from .native_io_storage import PacketSequence
    disk=isinstance(cases,PacketSequence)
    if not isinstance(cases,(list,tuple,PacketSequence)) or not cases:raise ValueError('Native IO requires nonempty train and validation cases')
    result=[]
    for item in cases:
        if cancel_check is not None:cancel_check()
        if not isinstance(item,dict) or set(item)-{'state','timestep','text','mask'} or not {'state','timestep','text'}<=item.keys():
            raise ValueError('Invalid native IO calibration case')
        state,text=item['state'],item['text'];time=torch.as_tensor(item['timestep'],dtype=torch.float32)
        if (not torch.is_tensor(state) or not torch.is_tensor(text) or state.ndim!=4 or text.ndim!=3
                or state.device.type!='cpu' or text.device.type!='cpu' or not state.is_floating_point() or not text.is_floating_point()
                or min(state.shape)<1 or state.shape[1]!=channels or text.shape[0]!=state.shape[0]
                or text.shape[1]<1 or text.shape[2]!=model.config.text_dim
                or not torch.isfinite(state).all() or not torch.isfinite(text).all()
                or time.device.type!='cpu' or time.numel() not in (1,len(state)) or not torch.isfinite(time).all()
                or torch.any((time<0)|(time>1000))):
            raise ValueError('Native IO cases require finite CPU native packed states, matching text and native timesteps')
        mask=item.get('mask')
        if mask is not None and (not torch.is_tensor(mask) or mask.device.type!='cpu' or mask.shape!=text.shape[:2]
                or not torch.all((mask==0)|(mask==1)) or not mask.bool().any(1).all()):
            raise ValueError('Invalid native IO calibration text mask')
        if not disk:result.append(dict(state=state.detach().float().clone(),text=text.detach().clone(),
            timestep=time.reshape(-1).clone(),mask=None if mask is None else mask.detach().clone()))
    return PacketSequence(cases.storage,cases.entries,normalize=True) if disk else result


def case_digest(item):
    import hashlib
    digest=hashlib.sha256()
    for key in ('state','text','timestep','mask'):
        value=item[key]
        digest.update(key.encode())
        if value is None:
            digest.update(b'none');continue
        value=value.detach().to(dtype=torch.float64,device='cpu',copy=True).contiguous()
        value[value==0]=0
        digest.update(str(tuple(value.shape)).encode());digest.update(value.numpy().tobytes())
    return digest.digest()


def prediction(model,item,*,base_only=False):
    forward=model._forward_training_base if base_only and hasattr(model,'latent_detail_refiner') else model
    from contextlib import nullcontext
    from .native_io_parent import base_forward_context
    with base_forward_context(model) if base_only and hasattr(model,'latent_detail_refiner') else nullcontext():
        result=forward(item['state'],item['timestep'],item['text'],item['mask']).sample.float()
    if result.shape!=item['state'].shape or not torch.isfinite(result).all():
        raise ValueError('Native IO calibration prediction has invalid shape or nonfinite values')
    return result


def error_metrics(model,cases,targets,cancel_check):
    error=energy=0.;count=0
    for item,target in zip(cases,targets):
        cancel_check();actual=prediction(model,item).double();target=target.double()
        error+=float((actual-target).square().sum());energy+=float(target.square().sum());count+=target.numel()
    return dict(mse=error/count,relative_mse=None if energy==0 else error/energy,values=count,cases=len(cases))


@torch.no_grad()
def _calibrate(model, training, validation, *, ridge, cancel_check=None, progress=None, _storage=None):
    """Convert a working model in-place; callers preserve the source checkpoint."""
    from .native_io_conversion import convert
    if any(p.device.type!='cpu' or p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError('Native IO calibration requires FP32 CPU parameters')
    if type(ridge) not in (int,float) or not math.isfinite(ridge) or not 0<ridge<=1:raise ValueError('Invalid native IO ridge')
    convert(model,validate_only=True)
    channels=model.vae_latent_bridge.declaration['new_channels']*4
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    training=validate_cases(training,model,channels,cancel_check=cancel_check)
    validation=validate_cases(validation,model,channels,cancel_check=cancel_check)
    training_hashes=set()
    for item in training:
        cancel_check();training_hashes.add(case_digest(item))
    for item in validation:
        cancel_check()
        if case_digest(item) in training_hashes:raise ValueError('Native IO validation repeats a training case')
    progress=(lambda value:None) if progress is None else progress
    incoming=RidgeProjection(bias=True);global_fit=RidgeProjection()
    targets=[] if _storage is None else _storage.sequence()
    base_targets=targets if not hasattr(model,'latent_detail_refiner') else ([] if _storage is None else _storage.sequence())
    summary=getattr(model,'moss_partition_global_adapter',None)
    global_fit=RidgeProjection(bias=summary is not None and (summary.channel_io is not None or summary.projection_bias))
    with capture(model) as tapped:
        from itertools import chain
        for index,item in enumerate(chain(training,validation)):
            progress(dict(phase='teacher_capture',current=index,total=len(training)+len(validation)))
            cancel_check();tapped['embedding'].clear();tapped['readout'].clear();tapped['summary'].clear()
            tapped['case']=item
            targets.append(prediction(model,item).detach().clone())
            if index<len(training):
                incoming.add(rows(item['state']),torch.cat(tapped['embedding'],0))
                if summary is not None:
                    from types import SimpleNamespace
                    from .partition_global import MossPartitionGlobalAdapter
                    features=MossPartitionGlobalAdapter.features(SimpleNamespace(channels=channels),item['state'])
                    global_fit.add(features.flatten(1,2),torch.cat([tapped['summary'][name] for name in ('key','value','query')],-1))
            if index<len(training) and hasattr(model,'latent_detail_refiner'):
                base_targets.append(prediction(model,item,base_only=True).detach().clone())
    progress(dict(phase='input_fit'))
    input_weight=incoming.finish(ridge)
    global_weight=global_fit.finish(ridge) if summary is not None else None
    held_targets=targets[len(training):]
    cancel_check();receipt=convert(model)
    summary=getattr(model,'moss_partition_global_adapter',None)
    progress(dict(phase='validation_central'))
    before=error_metrics(model,validation,held_targets,cancel_check)
    weight=input_weight[:,:-1].to(model.video_embedder.weight)
    bias=input_weight[:,-1].to(model.video_embedder.bias)
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError('Native IO regression overflowed input precision')
    model.video_embedder.weight.copy_(weight);model.video_embedder.bias.copy_(bias)
    if summary is not None:
        for name,weight in zip(('key','value','query'),global_weight.chunk(3,dim=0)):
            layer=getattr(summary,name);weight=weight.to(layer.weight)
            if not torch.isfinite(weight).all():raise ValueError('Native IO regression overflowed summary precision')
            if global_fit.bias:
                layer.weight.copy_(weight[:,:-1]);layer.bias.copy_(weight[:,-1])
            else:layer.weight.copy_(weight)
    outgoing=RidgeProjection()
    with capture(model) as tapped:
        for index,(item,target) in enumerate(zip(training,base_targets)):
            progress(dict(phase='readout_capture',current=index,total=len(training)))
            cancel_check();tapped['readout'].clear();tapped['embedding'].clear();tapped['parent_head'].clear()
            prediction(model,item,base_only=True)
            parent=getattr(model,'parent_token_io',None)
            if parent is None:outgoing.add(torch.cat(tapped['readout'],0),rows(target))
            else:
                from .native_io_parent import regression_rows
                if len(tapped['readout'])!=len(target) or len(tapped['parent_head'])!=len(target):
                    raise ValueError('Parent calibration requires one readout per image')
                for features,head,expected in zip(tapped['readout'],tapped['parent_head'],target.split(1)):
                    design,values=regression_rows(parent,features,head,expected)
                    outgoing.add(design,values)
    progress(dict(phase='readout_fit'))
    weight=outgoing.finish(ridge)
    if getattr(model,'parent_token_io',None) is not None:weight=weight.reshape(-1,4,model.config.dim).flatten(0,1)
    weight=weight.to(model.final_linear_video.weight)
    if not torch.isfinite(weight).all():raise ValueError('Native IO regression overflowed readout precision')
    model.final_linear_video.weight.copy_(weight)
    progress(dict(phase='validation_fitted'))
    after=error_metrics(model,validation,held_targets,cancel_check)
    return dict(receipt,calibration=dict(format='moss-plain-io-ridge-v1',ridge=float(ridge),
        input_rows=incoming.rows,output_rows=outgoing.rows,global_rows=global_fit.rows,
        training_cases=len(training),validation_cases=len(validation),
        validation_seed=before,validation_fitted=after,quality_acceptance='not-established'))


@torch.no_grad()
def calibrate(model, training, validation, *, ridge, cancel_check=None, progress=None, _storage=None):
    from core.models.components.native_codec_io import ATTR
    from .native_io_structure import snapshot,restore
    structure=snapshot(model)
    missing=object()
    original={name:model._modules.get(name,missing) for name in ('video_embedder','final_linear_video','vae_latent_bridge','moss_partition_global_adapter')}
    config=model._internal_dict
    attrs={name:model.__dict__.get(name,missing) for name in (ATTR,'_moss_codec_artifact_identity')}
    summary=getattr(model,'moss_partition_global_adapter',None)
    projections=None if summary is None else {name:getattr(summary,name) for name in ('key','value','query')}
    channels=None if summary is None else summary.channels
    try:return _calibrate(model,training,validation,ridge=ridge,cancel_check=cancel_check,progress=progress,_storage=_storage)
    except BaseException:
        for name,value in original.items():
            if value is missing:model._modules.pop(name,None)
            else:setattr(model,name,value)
        model._internal_dict=config
        restore(model,structure)
        for name,value in attrs.items():
            if value is missing:model.__dict__.pop(name,None)
            else:model.__dict__[name]=value
        if summary is not None:
            for name,value in projections.items():setattr(summary,name,value)
            summary.channels=channels
        raise


def _manifest_pixels(path, width, height):
    import hashlib,io
    import numpy as np
    from PIL import Image
    source=path.read_bytes()
    with Image.open(io.BytesIO(source)) as opened:
        rgb=opened.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
    pixels=np.asarray(rgb,dtype=np.float32).copy()/127.5-1
    return (torch.from_numpy(pixels).permute(2,0,1)[None],
        hashlib.sha256(source).hexdigest(),hashlib.sha256(pixels.tobytes()).hexdigest())


@torch.no_grad()
def prepare_cases(parts, manifest_path, *, cancel_check=None, progress=None, _storage=None):
    import hashlib,json
    from pathlib import Path
    from .conditioning import encode_images,encode_prompts,codec_stride
    manifest_path=Path(manifest_path).resolve()
    raw=manifest_path.read_bytes();manifest=json.loads(raw)
    keys={'version','seed','width','height','max_sequence_length','sigmas','cases'}
    if not isinstance(manifest,dict) or set(manifest)!=keys or type(manifest['version']) is not int or manifest['version']!=1:
        raise ValueError('Invalid native IO calibration manifest')
    seed=manifest['seed'];width,height=manifest['width'],manifest['height'];length=manifest['max_sequence_length']
    stride=codec_stride(parts['vae']);sigmas=manifest['sigmas'];items=manifest['cases']
    if (type(seed) is not int or not 0<=seed<2**63 or type(length) is not int or not 1<=length<=4096
            or any(type(size) is not int or size<stride or size%stride for size in (width,height))
            or not isinstance(sigmas,list) or not 1<=len(sigmas)<=32
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in sigmas)
            or len(set(sigmas))!=len(sigmas) or not isinstance(items,list) or not 2<=len(items)<=256):
        raise ValueError('Invalid native IO manifest geometry, seed or sample plan')
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    prepared=[];splits={};records=[]
    for item in items:
        cancel_check()
        if (not isinstance(item,dict) or set(item)!={'image','prompt','split'}
                or not isinstance(item['image'],str) or not item['image'] or not isinstance(item['prompt'],str)
                or item['split'] not in ('train','validation')):
            raise ValueError('Native IO manifest cases require image, prompt and explicit split')
        image=(manifest_path.parent/item['image']).resolve()
        pixels,digest,identity=_manifest_pixels(image,width,height)
        del pixels
        if identity in splits and splits[identity]!=item['split']:
            raise ValueError('Native IO train and validation images overlap after pixel fitting')
        splits[identity]=item['split'];prepared.append((item,image,digest,identity))
        records.append(dict(image=str(image),source_sha256=digest,pixel_sha256=identity,
            prompt_sha256=hashlib.sha256(item['prompt'].encode()).hexdigest(),split=item['split']))
    if set(splits.values())!={'train','validation'}:raise ValueError('Native IO requires separate train and validation images')
    progress=(lambda value:None) if progress is None else progress
    training=[] if _storage is None else _storage.sequence()
    validation=[] if _storage is None else _storage.sequence()
    for index,(item,image,digest,identity) in enumerate(prepared):
        progress(dict(phase='encoding',current=index,total=len(prepared)))
        cancel_check()
        pixels,current_digest,current_identity=_manifest_pixels(image,width,height)
        if (current_digest,current_identity)!=(digest,identity):
            raise ValueError('Native IO calibration image changed after validation')
        clean=encode_images(parts['vae'],pixels,sample=False).float()
        del pixels
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],[item['prompt']],
            device='cpu',max_sequence_length=length)
        packet=None if _storage is None else _storage.save(dict(clean=clean,text=text,mask=mask))
        for sigma in sigmas:
            cancel_check()
            domain=f'moss-plain-io-calibration-v1:{seed}:{identity}:{float(sigma).hex()}'
            noise_seed=int.from_bytes(hashlib.sha256(domain.encode()).digest()[:8],'big')%(2**63)
            selected=training if item['split']=='train' else validation
            if _storage is not None:selected.add_case(packet,sigma,noise_seed)
            else:
                noise=torch.randn(clean.shape,generator=torch.Generator('cpu').manual_seed(noise_seed),dtype=torch.float32)
                case=dict(state=clean*(1-sigma)+noise*sigma,timestep=torch.tensor([sigma*1000]),text=text,mask=mask)
                selected.append(case)
    return training,validation,dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),seed=seed,
        width=width,height=height,max_sequence_length=length,sigmas=sigmas,posterior='mode',
        pixel_fit='rgb_lanczos_stretch',noise_domain='moss-plain-io-calibration-v1',cases=records)
