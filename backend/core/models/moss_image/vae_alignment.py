"""Native target-codec geometry and calibrated BCHW flow boundaries."""
from dataclasses import dataclass
import torch
from core.models.components.vae_registry import _pack_2x2,_unpack_2x2


def latent_geometry(model):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:
        from core.models.components.native_codec_io import declaration,install
        native=declaration(model)
        if native is None:return model.config.latent_channels,16
        install(model,native)
        return native['channels']*4,native['scale']*2
    from core.models.components.parent_grid import native_codec_declaration
    native_codec_declaration(pair.declaration)
    from core.models.components.latent_adapter import backbone_width
    if model.config.latent_channels!=backbone_width(pair.declaration)*4:
        raise ValueError('MOSS backbone width disagrees with its codec bridge')
    return pair.declaration['new_channels']*4,pair.declaration['new_scale']*2


@dataclass(frozen=True)
class PartitionBoundary:
    raw:object
    sigma:object
    estimate:object
    canvas:object


@dataclass(frozen=True)
class DirectBoundary(PartitionBoundary):
    embedding:object
    full_estimate:object=None


def input_boundary(model,states,timestep,*,partition=None,full_canvas=None):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:return states,None
    from core.models.components.latent_adapter import uses_exposure_noise
    if uses_exposure_noise(pair.declaration):
        raise ValueError('MOSS codec boundaries require estimated-noise alignment')
    if not pair.ready:raise ValueError('MOSS codec alignment is not calibrated')
    channels,_=latent_geometry(model)
    if states.ndim!=4 or states.shape[1]!=channels or not torch.isfinite(states).all():
        raise ValueError('MOSS codec state must match its finite native packed BCHW grid')
    times=torch.as_tensor(timestep,device=states.device,dtype=torch.float32).reshape(-1)
    if times.numel()==1:times=times.expand(states.shape[0])
    if times.shape!=(states.shape[0],) or not torch.isfinite(times).all() or torch.any((times<0)|(times>1000)):
        raise ValueError('MOSS codec timestep must be scalar or [B] in [0,1000]')
    raw=_unpack_2x2(states)
    sigma=times/1000
    if partition is not None:
        from .partition import Coordinates
        if (not isinstance(partition,Coordinates) or not torch.is_tensor(full_canvas)
                or full_canvas.device!=states.device or full_canvas.dtype!=states.dtype
                or full_canvas.shape!=(len(states),channels,partition.full_height,partition.full_width)
                or (partition.box.height,partition.box.width)!=states.shape[-2:]
                or not (0<=partition.box.top<partition.box.bottom<=partition.full_height and 0<=partition.box.left<partition.box.right<=partition.full_width)
                or not torch.isfinite(full_canvas).all()):
            raise ValueError('MOSS aligned partitions require their finite full external canvas')
        box=partition.box
        selected=full_canvas[...,box.top:box.bottom,box.left:box.right]
        if not states.is_set_to(selected) and not torch.equal(states,selected):raise ValueError('MOSS codec tile differs from its full external canvas')
        if pair.declaration.get('channel_io')=='target_channels_v1':
            from .target_channel_io import boundary
            return states,boundary(pair,raw,sigma,full_canvas=full_canvas,partition=partition)
        full_raw=_unpack_2x2(full_canvas)
        prior=getattr(pair,'noise_prior',None)
        prepared=full_raw.to(dtype=pair.input.projection.weight.dtype)
        incoming=None if prior is None else prior.estimate(prepared,sigma)
        estimate=incoming if prior is None or prepared.dtype==full_raw.dtype else prior.estimate(full_raw,sigma)
        canvas=_pack_2x2(pair.flow_state(prepared,sigma,estimate=incoming))
        box=partition.box
        mapped=canvas[...,box.top:box.bottom,box.left:box.right]
        local_estimate=None if estimate is None else estimate[...,box.top*2:box.bottom*2,box.left*2:box.right*2]
        return mapped,PartitionBoundary(raw,sigma,local_estimate,canvas)
    if pair.declaration.get('channel_io')=='target_channels_v1':
        from .target_channel_io import boundary
        return states,boundary(pair,raw,sigma)
    mapped=_pack_2x2(pair.flow_state(raw.to(dtype=pair.input.projection.weight.dtype),sigma))
    return mapped,(raw,sigma)


def output_boundary(model,prediction,context):
    if context is None or isinstance(context,DirectBoundary):return prediction
    raw,sigma=(context.raw,context.sigma) if isinstance(context,PartitionBoundary) else context
    estimate=context.estimate if isinstance(context,PartitionBoundary) else None
    pair=model.vae_latent_bridge
    mapped=pair.flow_velocity(_unpack_2x2(prediction).to(dtype=pair.output.projection.weight.dtype),convention='eps_minus_x0',x_t=raw,sigma=sigma,estimate=estimate)
    return _pack_2x2(mapped)


def apply_swap(trainer,resolved,*,handler,module=None):
    from dataclasses import replace
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.components.latent_io import resize_latent_io,ResizeReport
    from core.models.components.spatial_swap import initialize_image_swap
    from core.models.components.wiring import MOSS_IMAGE_LATENT_IO
    from .residual_unet import native_config
    model=trainer.transformer
    from core.models.components import native_codec_io
    native=native_codec_io.declaration(model)
    if native is not None:
        native_codec_io.install(model,native)
        native_codec_io.validate_codec(resolved,native)
        if not isinstance(trainer.vae,NormalizedImageVAE):
            raise ValueError('Native MOSS IO requires its normalized target codec')
        trainer.vae_identity=replace(resolved,state_dict=None)
        trainer.vae_latent_channels=native['channels']
        trainer.wiring=handler.resolve_wiring(trainer)
        return ResizeReport((),native['channels'],native['channels'],native['channels'],0,0)
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is not None:
        if module is None and resolved.source!=pair.declaration['source']:
            raise ValueError('Changing an aligned MOSS codec requires a fresh base')
        if not isinstance(trainer.vae,NormalizedImageVAE):
            raise ValueError('Saved MOSS alignment requires its normalized codec')
        trainer.vae_identity=replace(resolved,state_dict=None)
        trainer.vae_latent_channels=pair.declaration['new_channels']
        trainer.wiring=handler.resolve_wiring(trainer)
        channels=model.config.latent_channels//4
        return ResizeReport((),channels,channels,channels,0,0)
    if module is not None:raise ValueError('MOSS codec declaration is missing its alignment')
    if getattr(model,'_residual_unet_spec',None) is not None:
        raise ValueError('Start a new MOSS VAE swap from a native unequipped base')
    from core.training.adapters.base_adapter import reject_quantized_base
    reject_quantized_base(model,model_label='MOSS VAE swap')
    def resize(channels):
        report=resize_latent_io(model,MOSS_IMAGE_LATENT_IO,channels)
        model.register_to_config(latent_channels=channels*4)
        from .partition_global import resize_input
        resize_input(model,channels*4)
        return report
    source_wiring=handler.resolve_wiring(trainer)
    from core.models.components.gaussian_alignment import POLICY
    noise_policy=POLICY if resolved.scale_factor>source_wiring.vae_scale_factor and resolved.latent_channels>=model.config.latent_channels//4 else None
    return initialize_image_swap(trainer,resolved,handler=handler,model=model,
        old_channels=model.config.latent_channels//4,source_wiring=source_wiring,patch_size=2,
        resize=resize,pending_key='_moss_vae_calibration_source',topology_config=lambda:native_config(model),
        noise_policy=noise_policy)


def calibrate(trainer,datasets):
    from core.models.components.spatial_swap import calibrate_images
    pending=hasattr(trainer,'_moss_vae_calibration_source')
    fresh_clean=getattr(getattr(trainer.transformer,'vae_latent_bridge',None),'_pending_clean_initialization',False)
    if (pending or fresh_clean) and getattr(trainer,'use_ema',False) and getattr(trainer,'_ema_step_counter',0)!=0:
        raise ValueError('Fresh MOSS codec calibration requires an unstarted EMA initializer')
    @torch.no_grad()
    def complete():
        if not getattr(trainer,'use_ema',False):return
        model=trainer.transformer
        modules=[model.vae_latent_bridge,model.video_embedder,model.final_linear_video]
        summary=getattr(model,'moss_partition_global_adapter',None)
        if summary is not None:modules.append(summary)
        changed={id(p) for module in modules for p in module.parameters()}
        for name,param in trainer._ema_param_order:
            if id(param) in changed:
                shadow=trainer.ema_shadow[name]
                shadow.copy_(param.detach().to(shadow))
    calibrate_images(trainer,datasets,model=trainer.transformer,pending_key='_moss_vae_calibration_source')
    if pending or fresh_clean:
        from .fresh_clean_io import calibrate_clean_readout
        calibrate_clean_readout(trainer,datasets)
        complete()


def restore_run_topology_config(trainer):
    """Translate the original run recipe without discarding its saved parent IO."""
    from .residual_unet import native_config,validate_topology_identity
    from core.rewiring.spec import digest,rebase_spec
    from core.rewiring.parent_grid import configure_swap
    model=trainer.transformer;pair=getattr(model,'vae_latent_bridge',None)
    from core.rewiring.transition import requested as transitioning
    if pair is None or transitioning(trainer.config):return
    requested=trainer.config.get('dit_rewiring_spec')
    current=native_config(model)
    if requested is not None and requested['base_config_sha256']!=digest(current):
        source=dict(current,latent_channels=pair.declaration['old_channels']*4)
        validate_topology_identity(requested,source)
        requested=rebase_spec(requested,current)
    if pair.declaration.get('hidden_grid') and (requested is not None or trainer.config.get('dit_rewiring_mode')=='configure'):
        config=dict(trainer.config,dit_rewiring_spec=requested)
        requested=configure_swap(model,config,'moss_image',pair.declaration,lambda:current,install=False)
    if requested is not None:trainer.config['dit_rewiring_spec']=requested


def codec_contract(model):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:
        from core.models.components.native_codec_io import declaration
        native=declaration(model)
        if native is None:return None
        return dict(new_channels=native['channels'],new_scale=native['scale'],
            **{key:native[key] for key in ('norm','norm_pack','ndim','target_identity')})
    d=pair.declaration
    value={key:d.get(key) for key in ('new_channels','new_scale','norm','norm_pack','ndim','target_identity')}
    if d.get('output_prediction') is not None:value['output_prediction']=d['output_prediction']
    return value


def codec_tensor_record(tensor):
    from .relora import tensor_digest
    return str(tensor.dtype),list(tensor.shape),tensor_digest(tensor)


def codec_source_identity(model,records=None):
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None:
        from core.models.components.native_codec_io import declaration
        native=declaration(model)
        if native is None:return None
        import hashlib,json
        return hashlib.sha256(json.dumps(dict(native_io=native),sort_keys=True).encode()).hexdigest()
    if records is None:
        saved=getattr(model,'_moss_codec_artifact_identity',None)
        if saved is not None:return saved
        records={key:codec_tensor_record(value) for key,value in pair.state_dict().items()}
    import hashlib,json
    return hashlib.sha256(json.dumps(dict(declaration=pair.declaration,tensors=records),sort_keys=True).encode()).hexdigest()



def validate_lr_factors(config):
    import math
    from api.param_defaults import TRAINING_DEFAULTS as D
    for key in ('vae_swap_io_lr_factor','vae_swap_bridge_lr_factor'):
        value=config.get(key,D[key])
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=1000:
            raise ValueError('MOSS '+key+' must be finite and in (0,1000]')


def optimizer_policy(trainer):
    from .partition_offload import trainer_method
    from api.param_defaults import TRAINING_DEFAULTS as D
    pair=getattr(trainer.transformer,'vae_latent_bridge',None)
    if (trainer_method(trainer) not in ('full','full_finetune')
            or not bool(getattr(trainer,'train_unet',trainer.config.get('train_unet',D['train_unet'])))):return None
    if pair is None:
        from core.models.components.native_codec_io import declaration
        if declaration(trainer.transformer) is None:return None
        layout='plain_native_v1'
    else:layout=pair.declaration.get('channel_io','legacy')
    validate_lr_factors(trainer.config)
    return dict(format='moss-codec-optimizer-v1',layout=layout,
        io_factor=float(trainer.config.get('vae_swap_io_lr_factor',D['vae_swap_io_lr_factor'])),
        bridge_factor=float(trainer.config.get('vae_swap_bridge_lr_factor',D['vae_swap_bridge_lr_factor'])))


def optimizer_groups(trainer,parameters,lr):
    policy=optimizer_policy(trainer)
    if policy is None:return [dict(params=parameters,lr=lr,name='unet',component='unet')] if parameters else []
    names={id(p):name for name,p in trainer.transformer.named_parameters()}
    buckets={'unet':[],'moss_codec_io':[],'moss_codec_bridge':[]}
    for p in parameters:
        name=names[id(p)]
        if name.startswith(('video_embedder.','final_linear_video.')) or name in ('vae_latent_bridge.input_halo','vae_latent_bridge.output_halo','vae_latent_bridge.output_time'):
            bucket='moss_codec_io'
        elif name.startswith('vae_latent_bridge.'):bucket='moss_codec_bridge'
        else:bucket='unet'
        buckets[bucket].append(p)
    scales=dict(unet=1.,moss_codec_io=policy['io_factor'],moss_codec_bridge=policy['bridge_factor'])
    return [dict(params=values,lr=lr*scales[name],name=name,component='unet') for name,values in buckets.items() if values]
