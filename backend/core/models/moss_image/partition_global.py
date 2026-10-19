"""Full-canvas summaries on MOSS's one-token packed spatial grid."""
import json
import torch
from torch import nn
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.partition import PartitionBox
from core.models.components.global_summary_attention import global_summary_attention

NAME='moss_partition_global_adapter'
KEY='sushi.moss.partition_global'


def value(config,name):
    key='dit_partition_global_'+name;old='qwen_partition_global_'+name
    a,b=config.get(key),config.get(old)
    if a is not None and b is not None and a!=b:raise ValueError(key+' conflicts with '+old)
    return a if a is not None else b if b is not None else D[key]


def validate(config,method):
    enabled=value(config,'adapter_enabled')
    if type(enabled) is not bool:raise ValueError('MOSS global-summary enabled must be boolean')
    if not enabled:return
    if method not in ('full_finetune','lora','relora','controlnet'):raise ValueError('MOSS global-summary training requires Full, LoRA, ReLoRA or Control')
    if method!='controlnet' and not config.get('train_unet',D['train_unet']):
        raise ValueError('MOSS global summaries require train_unet=true except for Control')
    for name,maximum in (('rank',512),('tokens',256)):
        current=value(config,name)
        if type(current) is not int or not 1<=current<=maximum:raise ValueError('Invalid MOSS global-summary '+name)


class MossPartitionGlobalAdapter(nn.Module):
    def __init__(self,channels,hidden,rank,tokens,*,dtype=torch.float32,channel_io=None,channel_noise=False,projection_bias=False):
        super().__init__()
        if any(type(v) is not int or v<1 for v in (channels,hidden,rank,tokens)) or rank>512 or tokens>256:
            raise ValueError('Invalid MOSS global-summary geometry')
        self.channels,self.hidden,self.rank,self.tokens=channels,hidden,rank,tokens
        if channel_io not in (None,'target_channels_v1') or type(channel_noise) is not bool or channel_noise and channel_io is None or channel_io and channels%4:
            raise ValueError('Invalid MOSS target-channel summary layout')
        if type(projection_bias) is not bool or projection_bias and channel_io is not None:
            raise ValueError('Global-summary projection bias requires plain IO')
        self.projection_bias=projection_bias
        self.channel_io,self.channel_noise=channel_io,channel_noise
        self.master_dtype=dtype
        self.key=nn.Linear(channels+2,rank,bias=projection_bias,dtype=dtype)
        self.value=nn.Linear(channels+2,rank,bias=projection_bias,dtype=dtype)
        self.query=nn.Linear(channels+2,rank,bias=projection_bias,dtype=dtype)
        self.summary_queries=nn.Parameter(torch.randn(tokens,rank,dtype=dtype)/rank**.5)
        self.out=nn.Linear(rank,hidden,bias=False,dtype=dtype)
        nn.init.zeros_(self.out.weight)
        if channel_io is not None:
            self.input_halo=nn.Parameter(torch.zeros(3,rank,channels//4,4,4,dtype=dtype))
            self.input_bias=nn.Parameter(torch.zeros(3,rank,dtype=dtype))
            if channel_noise:self.input_noise=nn.Parameter(torch.zeros(3,rank,channels//4,4,4,dtype=dtype))

    def _apply(self,fn,recurse=True):
        def preserve(tensor):
            moved=fn(tensor)
            return tensor.to(device=moved.device) if tensor.is_floating_point() and moved.dtype!=self.master_dtype else moved
        return super()._apply(preserve,recurse=recurse)

    def declaration(self):
        value=dict(format='moss-packed-global-v1',channels=self.channels,hidden=self.hidden,rank=self.rank,tokens=self.tokens,
            positions='normalized-full-packed-canvas',application='all-native-forwards')
        if self.channel_io is not None:value.update(channel_io=self.channel_io,channel_noise=self.channel_noise)
        if self.projection_bias:value['projection_bias']=True
        return value

    def features(self,latents):
        if latents.ndim!=4 or latents.shape[1]!=self.channels or min(latents.shape)<1:
            raise ValueError('MOSS global summaries require nonempty packed BCHW latents')
        batch,_,height,width=latents.shape
        def axis(size):
            return torch.zeros(1,device=latents.device) if size==1 else torch.linspace(-1,1,size,device=latents.device)
        y,x=torch.meshgrid(axis(height),axis(width),indexing='ij')
        coords=torch.stack((y,x),-1).expand(batch,-1,-1,-1)
        return torch.cat((latents.permute(0,2,3,1).float(),coords),-1)

    def forward(self,latents,box=None,*,sigma=None,noise_estimate=None):
        grid=self.features(latents);height,width=grid.shape[1:3]
        box=PartitionBox(0,0,height,width) if box is None else box
        if not isinstance(box,PartitionBox) or not 0<=box.top<box.bottom<=height or not 0<=box.left<box.right<=width:
            raise ValueError('MOSS global-summary box lies outside its full packed canvas')
        full=grid.flatten(1,2).to(self.key.weight.dtype)
        if self.channel_io is None:
            projected=[self.key(full),self.value(full)]
            local=grid[:,box.top:box.bottom,box.left:box.right].flatten(1,2).to(self.query.weight.dtype)
            return self.out(global_summary_attention(self.summary_queries,projected[0],projected[1],self.query(local)))
        projected=self.channel_projected(latents,sigma=sigma,noise_estimate=noise_estimate,_full=full)
        query=projected[2].reshape(len(latents),height,width,self.rank)[:,box.top:box.bottom,box.left:box.right].flatten(1,2)
        return self.out(global_summary_attention(self.summary_queries,projected[0],projected[1],query))


    def channel_projected(self,latents,*,sigma,noise_estimate=None,_full=None):
        if self.channel_io is None:raise ValueError('Corrected summary projections require target-channel IO')
        full=_full
        if full is None:full=self.features(latents).flatten(1,2).to(self.key.weight.dtype)
        projected=[self.key(full),self.value(full),self.query(full)]
        from core.models.components.vae_registry import _unpack_2x2
        from torch.nn import functional as F
        if sigma is None:raise ValueError('MOSS target-channel summaries require the actual diffusion timestep')
        fraction=torch.as_tensor(sigma,device=latents.device,dtype=torch.float32).reshape(-1,1,1,1)
        if fraction.shape[0] not in (1,len(latents)) or not torch.isfinite(fraction).all() or torch.any((fraction<0)|(fraction>1)):
            raise ValueError('Invalid MOSS summary diffusion timestep')
        raw=_unpack_2x2(latents)
        if self.channel_noise and (noise_estimate is None or noise_estimate.shape!=raw.shape):
            raise ValueError('MOSS target-channel summaries require a full-canvas noise estimate')
        for i in range(3):
            extra=F.conv2d(raw.to(self.input_halo),self.input_halo[i],stride=2,padding=1)
            extra=extra+(1-fraction)*self.input_bias[i][None,:,None,None]
            if self.channel_noise:extra=extra+fraction*F.conv2d(noise_estimate.to(self.input_noise),self.input_noise[i],stride=2,padding=1)
            projected[i]=projected[i]+extra.flatten(2).transpose(1,2).to(projected[i])
        return projected


def channel_options(record):
    return dict(channel_io=record.get('channel_io'),channel_noise=record.get('channel_noise',False),projection_bias=record.get('projection_bias',False))


def declaration(metadata,config):
    if KEY not in metadata:return None
    try:
        record=json.loads(metadata[KEY])
        with torch.device('meta'):
            adapter=MossPartitionGlobalAdapter(config['latent_channels'],config['dim'],record['rank'],record['tokens'],**channel_options(record))
        if record!=adapter.declaration():raise ValueError()
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('Invalid MOSS global-summary declaration') from exc
    return record


def install(model,metadata):
    record=declaration(metadata,model.config)
    if record is not None:
        from .partition import validate_topology
        validate_topology(getattr(model,'_residual_unet_spec',None))
        with torch.device('meta'):
            model.add_module(NAME,MossPartitionGlobalAdapter(record['channels'],record['hidden'],record['rank'],record['tokens'],**channel_options(record)))


def validate_loaded(model):
    adapter=getattr(model,NAME,None)
    if adapter is not None and adapter.channel_io is not None:
        pair=getattr(model,'vae_latent_bridge',None)
        if (getattr(pair,'declaration',{}).get('channel_io')!=adapter.channel_io
                or pair.declaration['new_channels']*4!=adapter.channels or hasattr(pair,'input_noise')!=adapter.channel_noise):
            raise ValueError('MOSS target-channel summary layout disagrees with its saved codec')
    if adapter is not None and (any(type(getattr(adapter,name)) is not nn.Linear for name in ('key','value','query','out'))
            or any((getattr(adapter,name).bias is not None)!=adapter.projection_bias for name in ('key','value','query'))
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in adapter.parameters())):
        raise ValueError('MOSS global-summary weights require finite FP32 dense parameters')


def metadata_for(model):
    validate_loaded(model)
    adapter=getattr(model,NAME,None)
    return {} if adapter is None else {KEY:json.dumps(adapter.declaration(),sort_keys=True)}


def configure_training(trainer):
    model=trainer.transformer;existing=getattr(model,NAME,None)
    if not value(trainer.config,'adapter_enabled'):
        if existing is not None:raise ValueError('MOSS checkpoint contains global summaries but training disabled them')
        return
    control=any(cls.__name__=='ControlNetTrainer' for cls in type(trainer).__mro__)
    validate(trainer.config,'controlnet' if control else 'full_finetune')
    if not hasattr(model,'_moss_global_source_identity'):model._moss_global_source_identity=identity(existing)
    rank,tokens=value(trainer.config,'rank'),value(trainer.config,'tokens')
    if existing is not None:
        if (existing.rank,existing.tokens)!=(rank,tokens):raise ValueError('MOSS global-summary dimensions changed')
        return
    model.add_module(NAME,MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,rank,tokens))


def resize_input(model,channels):
    previous=getattr(model,NAME,None)
    if previous is None or previous.channels==channels:return
    count=min(previous.channels,channels);weights={}
    for name,value in previous.state_dict().items():
        if name in ('key.weight','value.weight','query.weight'):
            target=value.new_zeros(value.shape[0],channels+2)
            target[:,:count]=value[:,:count];target[:,-2:]=value[:,-2:]
            weights[name]=target
        else:weights[name]=value.detach().clone()
    with torch.device('meta'):
        replacement=MossPartitionGlobalAdapter(channels,previous.hidden,previous.rank,previous.tokens,projection_bias=previous.projection_bias)
    replacement.load_state_dict(weights,strict=True,assign=True)
    for name,parameter in replacement.named_parameters():parameter.requires_grad_(dict(previous.named_parameters())[name].requires_grad)
    model.add_module(NAME,replacement.train(previous.training))


def preflight_source(config,metadata,shape):
    record=declaration(metadata,shape)
    if record is not None and (not value(config,'adapter_enabled') or (record['rank'],record['tokens'])!=(value(config,'rank'),value(config,'tokens'))):
        raise ValueError('MOSS saved global summaries require matching enabled training dimensions')


def residual(model,latents,coordinates=None,full_canvas=None,*,control=None,control_strength=1.,sigma=None,noise_estimate=None):
    adapter=getattr(model,NAME,None)
    from .control_global import entries as control_entries
    entries=[*getattr(model,'_moss_global_generation',[]),*control_entries(control,model,control_strength)]
    active=[entry for entry in entries if entry['active']()]
    geometry=adapter if adapter is not None else active[0]['module'] if active else None
    if geometry is None:
        if full_canvas is not None and not entries and not (coordinates is not None and getattr(model,'vae_latent_bridge',None) is not None):raise ValueError('MOSS global canvas requires a declared adapter')
        return None
    from .partition import validate_topology
    validate_topology(getattr(model,'_residual_unet_spec',None))
    if coordinates is None:
        if full_canvas is not None:raise ValueError('MOSS full-frame summaries cannot override their canvas')
        canvas,box=latents,None
    else:
        from .partition import Coordinates
        if not isinstance(coordinates,Coordinates) or full_canvas is None or full_canvas.shape!=(len(latents),geometry.channels,coordinates.full_height,coordinates.full_width):
            raise ValueError('MOSS partition summaries require the original full packed canvas')
        if latents.shape[-2:]!=(coordinates.box.height,coordinates.box.width):raise ValueError('MOSS summary local grid disagrees with partition')
        canvas,box=full_canvas,coordinates.box
    direct=any(module is not None and module.channel_io is not None for module in [adapter,*[entry['module'] for entry in active]])
    estimate=None
    if direct:
        pair=getattr(model,'vae_latent_bridge',None)
        if pair is None or pair.declaration.get('channel_io')!='target_channels_v1':raise ValueError('MOSS target-channel summaries require their native codec layout')
        from core.models.components.vae_registry import _unpack_2x2
        estimate=noise_estimate if noise_estimate is not None else pair.estimate(_unpack_2x2(canvas),sigma)
    options=dict(sigma=sigma,noise_estimate=estimate)
    base=None if adapter is None else adapter(canvas,box,**options)
    result=base
    for entry in active:
        trained=entry['module'].to(device=canvas.device)(canvas,box,**options)
        # Avoid unit-strength cancellation before quantized projections.
        if len(active)==1 and entry['strength']==1. and entry.get('gate') is None:return trained
        delta=trained if base is None else trained-base
        gate=entry.get('gate')
        if gate is not None:
            gate=torch.nn.functional.interpolate(gate.to(device=canvas.device,dtype=torch.float32),size=canvas.shape[-2:],mode='area')
            if box is not None:gate=gate[...,box.top:box.bottom,box.left:box.right]
            delta=delta*gate.flatten(2).transpose(1,2)
        delta=delta*entry['strength']
        result=delta if result is None else result+delta
    return result


PAYLOAD_KEY='moss_partition_global_payload'


def identity(adapter):
    if adapter is None:return 'none'
    import hashlib
    from .relora import tensor_digest
    digest=hashlib.sha256(json.dumps(adapter.declaration(),sort_keys=True).encode())
    for name,tensor in sorted(adapter.state_dict().items()):
        digest.update(name.encode());digest.update(tensor_digest(tensor).encode())
    return digest.hexdigest()


def register_training(adapter,layers):
    trainer=adapter.trainer;module=getattr(trainer.transformer,NAME,None)
    if module is None:return 0
    from core.adapters.full_module import FullModulePayload
    from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
    module.requires_grad_(True).train()
    adapter.register_lora_layer(layers,NAME,FullModulePayload(module),LORA_COMPONENT_UNET)
    return 1


def codec_identity(model):
    from .vae_alignment import codec_source_identity
    return codec_source_identity(model)


def payload_record(source,codec=None):
    return dict(format='moss-global-payload-v1',source=source) if codec is None else dict(format='moss-global-codec-payload-v1',source=source,codec=codec)


def validate_codec(record,model):
    if record.get('codec')!=codec_identity(model):raise ValueError('MOSS global-summary frozen codec source differs')


def payload_metadata(trainer):
    module=getattr(trainer.transformer,NAME,None)
    if module is None:return {}
    return dict(metadata_for(trainer.transformer),**{PAYLOAD_KEY:json.dumps(payload_record(
        trainer.transformer._moss_global_source_identity,codec_identity(trainer.transformer)),sort_keys=True)})


def read_payload(metadata,tensors,config=None):
    weights={key[len(NAME)+1:]:value for key,value in tensors.items() if key.startswith(NAME+'.')}
    present=(KEY in metadata,PAYLOAD_KEY in metadata,bool(weights))
    if not any(present):return None
    if not all(present):raise ValueError('MOSS global payload requires declaration, source identity and complete weights')
    from core.rewiring.spec import read_checkpoint_metadata
    from .partition import validate_topology
    validate_topology(read_checkpoint_metadata(metadata))
    if metadata.get('moss_dit_lora')!='true':
        raise ValueError('MOSS global LoRA payload requires DiT ownership')
    try:
        record=json.loads(metadata[PAYLOAD_KEY])
        if record.get('format')=='moss-global-codec-payload-v1':
            if set(record)!={'format','source','codec'} or not isinstance(record['codec'],str) or len(record['codec'])!=64 or any(c not in '0123456789abcdef' for c in record['codec']):raise ValueError()
        elif set(record)!={'format','source'} or record['format']!='moss-global-payload-v1':raise ValueError()
        source=record['source']
        if source!='none' and (not isinstance(source,str) or len(source)!=64 or any(c not in '0123456789abcdef' for c in source)):raise ValueError()
        raw=json.loads(metadata[KEY])
        shape=config or dict(latent_channels=raw['channels'],dim=raw['hidden'])
        declared=declaration(metadata,shape)
        with torch.device('meta'):
            module=MossPartitionGlobalAdapter(declared['channels'],declared['hidden'],declared['rank'],declared['tokens'],**channel_options(declared))
        expected=module.state_dict()
        if set(weights)!=set(expected) or any(value.dtype!=torch.float32 or value.shape!=expected[key].shape or not torch.isfinite(value).all() for key,value in weights.items()):raise ValueError()
        module.load_state_dict(weights,strict=True,assign=True)
        module.eval().requires_grad_(False)
    except (TypeError,KeyError,ValueError,RuntimeError) as exc:raise ValueError('Invalid MOSS global-summary payload') from exc
    return module,record


def validate_resume(trainer,metadata,tensors):
    loaded=read_payload(metadata,tensors,trainer.transformer.config)
    module=getattr(trainer.transformer,NAME,None)
    if (loaded is not None)!=(module is not None):raise ValueError('MOSS global-summary resume ownership differs')
    if loaded is not None:
        saved,record=loaded
        validate_codec(record,trainer.transformer)
        if saved.declaration()!=module.declaration() or record['source']!=trainer.transformer._moss_global_source_identity:
            raise ValueError('MOSS global-summary resume requires the same source and dimensions')


def prepare_resume(trainer,path):
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        weights={key:handle.get_tensor(key) for key in handle.keys() if key.startswith(NAME+'.')}
        validate_resume(trainer,handle.metadata() or {},weights)


class GenerationTransaction:
    def __init__(self,session,files,model,topology):
        self.session,self.model=session,model;self.entries=[];self.installed=False
        source=None
        for file in files:
            payload=read_payload(file.metadata,file.tensors,model.config if file.apply_to_unet else None)
            if payload is None or not file.apply_to_unet:continue
            module,record=payload
            validate_codec(record,model)
            if source is None:source=identity(getattr(model,NAME,None))
            if record['source']!=source:raise ValueError('MOSS global LoRA source summary differs from this model')
            strength=file.strength*file.unet_layer_weights.get(NAME,1.)
            import math
            if not math.isfinite(strength):raise ValueError('MOSS global-summary strength must be finite')
            self.entries.append(dict(module=module,file=file,strength=strength,source=source,
                active=lambda file=file,strength=strength:bool(strength) and session.global_file_active(file)))
        if self.entries and (not hasattr(session,'_moss_global_owned') or not callable(getattr(session,'global_file_active',None))):
            raise ValueError('MOSS global payload requires the MOSS adapter session')
        if self.entries or getattr(model,NAME,None) is not None:
            from .partition import validate_topology
            validate_topology(topology)
        if self.entries and getattr(model,'latent_detail_refiner',None) is not None:
            raise ValueError('MOSS global summaries do not support a local refiner')

    def install(self):
        if not self.entries:return
        existing=getattr(self.model,'_moss_global_generation',None)
        if existing is not None and not isinstance(existing,list):raise ValueError('Invalid MOSS global generation ownership')
        self.installed=True
        try:
            if existing is None:self.model._moss_global_generation=[]
            self.model._moss_global_generation.extend(self.entries)
            self.session._moss_global_owned.extend(self.entries)
        except BaseException:
            self.restore();raise

    def restore(self):
        if not self.installed:return
        for container in (getattr(self.model,'_moss_global_generation',[]),self.session._moss_global_owned):
            container[:]=[item for item in container if not any(item is own for own in self.entries)]
        if not getattr(self.model,'_moss_global_generation',[]):
            if hasattr(self.model,'_moss_global_generation'):del self.model._moss_global_generation
        self.installed=False


def describe(model,control=None,control_strength=1.):
    from .control_global import entries as control_entries
    adapter=getattr(model,NAME,None);entries=[*getattr(model,'_moss_global_generation',[]),*control_entries(control,model,control_strength)]
    if adapter is None and not entries:return None
    record=dict(declaration=None if adapter is None else adapter.declaration(),applied=False)
    if entries:record['adapters']=[dict(artifact=entry['file'].name,strength=entry['strength'],source=entry['source'],
        declaration=entry['module'].declaration(),step_range=entry['file'].step_range,applied=False) for entry in entries]
    return record


def record_application(model,record,control=None,control_strength=1.):
    if record is None:return
    if getattr(model,NAME,None) is not None:record['applied']=True
    from .control_global import entries as control_entries
    entries=[*getattr(model,'_moss_global_generation',[]),*control_entries(control,model,control_strength)]
    for entry,reported in zip(entries,record.get('adapters',[])):
        if entry['active']():reported['applied']=record['applied']=True
