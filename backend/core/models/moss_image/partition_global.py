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
    if method!='full_finetune':raise ValueError('MOSS global-summary training currently requires Full; adapter payload restoration remains pending')
    from .partition import value as partition_value
    if not partition_value(config,'training_enabled') or not config.get('train_unet',D['train_unet']):
        raise ValueError('MOSS global summaries require partition training and train_unet=true')
    for name,maximum in (('rank',512),('tokens',256)):
        current=value(config,name)
        if type(current) is not int or not 1<=current<=maximum:raise ValueError('Invalid MOSS global-summary '+name)


class MossPartitionGlobalAdapter(nn.Module):
    def __init__(self,channels,hidden,rank,tokens,*,dtype=torch.float32):
        super().__init__()
        if any(type(v) is not int or v<1 for v in (channels,hidden,rank,tokens)) or rank>512 or tokens>256:
            raise ValueError('Invalid MOSS global-summary geometry')
        self.channels,self.hidden,self.rank,self.tokens=channels,hidden,rank,tokens
        self.master_dtype=dtype
        self.key=nn.Linear(channels+2,rank,bias=False,dtype=dtype)
        self.value=nn.Linear(channels+2,rank,bias=False,dtype=dtype)
        self.query=nn.Linear(channels+2,rank,bias=False,dtype=dtype)
        self.summary_queries=nn.Parameter(torch.randn(tokens,rank,dtype=dtype)/rank**.5)
        self.out=nn.Linear(rank,hidden,bias=False,dtype=dtype)
        nn.init.zeros_(self.out.weight)

    def _apply(self,fn,recurse=True):
        def preserve(tensor):
            moved=fn(tensor)
            return tensor.to(device=moved.device) if tensor.is_floating_point() and moved.dtype!=self.master_dtype else moved
        return super()._apply(preserve,recurse=recurse)

    def declaration(self):
        return dict(format='moss-packed-global-v1',channels=self.channels,hidden=self.hidden,rank=self.rank,tokens=self.tokens,
            positions='normalized-full-packed-canvas',application='all-native-forwards')

    def features(self,latents):
        if latents.ndim!=4 or latents.shape[1]!=self.channels or min(latents.shape)<1:
            raise ValueError('MOSS global summaries require nonempty packed BCHW latents')
        batch,_,height,width=latents.shape
        def axis(size):
            return torch.zeros(1,device=latents.device) if size==1 else torch.linspace(-1,1,size,device=latents.device)
        y,x=torch.meshgrid(axis(height),axis(width),indexing='ij')
        coords=torch.stack((y,x),-1).expand(batch,-1,-1,-1)
        return torch.cat((latents.permute(0,2,3,1).float(),coords),-1)

    def forward(self,latents,box=None):
        grid=self.features(latents);height,width=grid.shape[1:3]
        box=PartitionBox(0,0,height,width) if box is None else box
        if not isinstance(box,PartitionBox) or not 0<=box.top<box.bottom<=height or not 0<=box.left<box.right<=width:
            raise ValueError('MOSS global-summary box lies outside its full packed canvas')
        full=grid.flatten(1,2).to(self.key.weight.dtype)
        local=grid[:,box.top:box.bottom,box.left:box.right].flatten(1,2).to(self.query.weight.dtype)
        return self.out(global_summary_attention(self.summary_queries,self.key(full),self.value(full),self.query(local)))


def declaration(metadata,config):
    if KEY not in metadata:return None
    try:
        record=json.loads(metadata[KEY])
        with torch.device('meta'):
            adapter=MossPartitionGlobalAdapter(config['latent_channels'],config['dim'],record['rank'],record['tokens'])
        if record!=adapter.declaration():raise ValueError()
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('Invalid MOSS global-summary declaration') from exc
    return record


def install(model,metadata):
    record=declaration(metadata,model.config)
    if record is not None:
        if any(getattr(model,name,None) is not None for name in ('_residual_unet_spec','vae_latent_bridge','latent_detail_refiner')):
            raise ValueError('MOSS global summaries require a native unequipped codec/model')
        with torch.device('meta'):
            model.add_module(NAME,MossPartitionGlobalAdapter(record['channels'],record['hidden'],record['rank'],record['tokens']))


def validate_loaded(model):
    adapter=getattr(model,NAME,None)
    if adapter is not None and (any(type(getattr(adapter,name)) is not nn.Linear for name in ('key','value','query','out'))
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
    validate(trainer.config,'full_finetune')
    rank,tokens=value(trainer.config,'rank'),value(trainer.config,'tokens')
    if existing is not None:
        if (existing.rank,existing.tokens)!=(rank,tokens):raise ValueError('MOSS global-summary dimensions changed')
        return
    model.add_module(NAME,MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,rank,tokens))


def preflight_source(config,metadata,shape):
    record=declaration(metadata,shape)
    if record is not None and (not value(config,'adapter_enabled') or (record['rank'],record['tokens'])!=(value(config,'rank'),value(config,'tokens'))):
        raise ValueError('MOSS saved global summaries require matching enabled training dimensions')


def residual(model,latents,coordinates=None,full_canvas=None):
    adapter=getattr(model,NAME,None)
    if adapter is None:
        if full_canvas is not None:raise ValueError('MOSS global canvas requires a declared adapter')
        return None
    if getattr(model,'_residual_unet_spec',None) is not None or getattr(model,'vae_latent_bridge',None) is not None or getattr(model,'latent_detail_refiner',None) is not None:
        raise ValueError('MOSS global summaries require native topology and codec without a refiner')
    if coordinates is None:
        if full_canvas is not None:raise ValueError('MOSS full-frame summaries cannot override their canvas')
        return adapter(latents)
    from .partition import Coordinates
    if not isinstance(coordinates,Coordinates) or full_canvas is None or full_canvas.shape!=(len(latents),adapter.channels,coordinates.full_height,coordinates.full_width):
        raise ValueError('MOSS partition summaries require the original full packed canvas')
    if latents.shape[-2:]!=(coordinates.box.height,coordinates.box.width):raise ValueError('MOSS summary local grid disagrees with partition')
    return adapter(full_canvas,coordinates.box)
