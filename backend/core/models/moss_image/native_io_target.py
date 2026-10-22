"""Central plain-codec seed from already target-width MOSS projections."""
import torch
from torch import nn
from .partition_global import MossPartitionGlobalAdapter,validate_loaded


@torch.no_grad()
def prepare(model,record):
    pair=model.vae_latent_bridge;incoming=model.video_embedder;outgoing=model.final_linear_video
    channels,hidden=record['channels'],model.config.dim
    if (pair.declaration.get('channel_io')!='target_channels_v1' or pair.channels!=channels or pair.hidden!=hidden or pair.patch!=2
            or model.config.latent_channels!=channels*4
            or incoming.weight.shape!=(hidden,channels*4) or incoming.bias is None
            or outgoing.weight.shape!=(channels*4,hidden) or outgoing.bias is not None
            or pair.input_halo.shape!=(hidden,channels,4,4) or pair.input_bias.shape!=(hidden,)
            or pair.output_halo.shape!=(8,channels*4,hidden) or pair.output_bias.shape!=(channels,)
            or hasattr(pair,'input_noise') and pair.input_noise.shape!=(hidden,channels,4,4)
            or hasattr(pair,'output_noise') and pair.output_noise.shape!=(channels,channels,3,3)
            or any(not torch.isfinite(p).all() for p in pair.parameters())):
        raise ValueError('Native target IO source geometry or coefficients are invalid')
    weight=incoming.weight.detach().double()+pair.input_halo.detach().double()[:,:,1:3,1:3].flatten(1)
    bias=incoming.bias.detach().double()+pair.input_bias.detach().double()
    source=getattr(model,'moss_partition_global_adapter',None);summary=source
    if source is not None:
        validate_loaded(model)
        if source.channels!=channels*4:raise ValueError('Target IO summary channels differ from its codec')
        corrected=source.channel_io is not None
        with torch.device('meta'):
            summary=MossPartitionGlobalAdapter(source.channels,source.hidden,source.rank,source.tokens,
                projection_bias=corrected or source.projection_bias)
        summary.summary_queries=source.summary_queries;summary.out=source.out
        # New projections leave the source Parameters untouched for calibration rollback.
        for index,name in enumerate(('key','value','query')):
            old=getattr(source,name);value=old.weight.detach().double().clone()
            offset_ref=source.input_bias if corrected else old.bias
            offset=source.input_bias[index].detach().double() if corrected else None if old.bias is None else old.bias.detach().double()
            if corrected and old.bias is not None:offset=offset+old.bias.detach().double()
            if corrected:value[:,:-2]+=source.input_halo[index].detach().double()[:,:,1:3,1:3].flatten(1)
            with torch.device('meta'):layer=nn.Linear(value.shape[1],value.shape[0],bias=offset is not None)
            layer.weight=nn.Parameter(value.to(old.weight).clone(),requires_grad=old.weight.requires_grad)
            if offset is not None:layer.bias=nn.Parameter(offset.to(old.weight).clone(),requires_grad=offset_ref.requires_grad or corrected and old.bias is not None and old.bias.requires_grad)
            layer.train(old.training);setattr(summary,name,layer)
        summary.training=source.training
    values=[weight,bias,outgoing.weight]
    if summary is not None:values.extend(summary.parameters())
    if any(not torch.isfinite(v).all() for v in values):raise ValueError('Native target IO seed overflowed')
    return dict(width=channels,channels=channels,input=weight,bias=bias,output=outgoing.weight.detach().double(),summary=summary)


@torch.no_grad()
def embedding(model,item,index,out):
    from core.models.components.vae_registry import _unpack_2x2
    if item is None:raise ValueError('Target IO capture requires its calibration case')
    states=item['state'];time=item['timestep'].reshape(-1)
    if time.numel()==1:time=time.expand(len(states))
    raw=_unpack_2x2(states[index:index+1])
    extra=model.vae_latent_bridge.embed(raw[:,:,None],time[index:index+1]/1000)[:,0].flatten(1,2)
    if extra.shape!=out.shape:raise ValueError('Target IO embedding capture geometry differs')
    return out.detach()+extra.to(out)
