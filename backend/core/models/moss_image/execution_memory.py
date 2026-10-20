"""Separate full-frame and checkpoint-replayed partition memory calibration."""
import hashlib,json
from dataclasses import asdict
from core.training.activation_workload import ActivationWorkload
from core.rewiring.checkpoint_policy import policy_value
from api.param_defaults import TRAINING_DEFAULTS as D


def activation_workload(trainer,states):
    from .partition import region_count,training_plan
    model=getattr(trainer.transformer,'module',trainer.transformer)
    count=region_count(trainer,states)
    height,width=states.shape[-2:]
    config=trainer.config
    from core.models.ming_image_01.checkpointing import block_limit
    base_count=getattr(model,'_training_gradient_checkpointing_blocks',len(model.layers))
    partition_count=block_limit(config,len(model.layers),partition=True) if count>1 else None
    resolved_count=base_count if partition_count is None else partition_count
    signature=dict(architecture='moss_image',topology=getattr(model,'_residual_unet_spec',None),
        dtype=str(states.dtype),training_dtype=str(getattr(trainer,'training_dtype',None)),
        channels=int(states.shape[1]),model=dict(model.config),
        checkpointing=bool(model.gradient_checkpointing),
        checkpoint_count=resolved_count,
        swapped=list(getattr(getattr(model,'_layer_offload_conductor',None),'swappable',())),
        checkpoint_policy=policy_value(config),regions=count,
        options={key:config.get(key,D[key]) for key in ('train_unet','train_text_encoder',
            'train_image_encoder','train_vision_encoder','use_reference_images','gradient_routing_ve',
            'blocks_to_swap','repa_enable','crop_decode_loss_enable','text_encoding_mode')})
    refiner=getattr(model,'latent_detail_refiner',None)
    if refiner is not None:signature['refiner']=asdict(refiner.spec)
    summary=getattr(model,'moss_partition_global_adapter',None)
    if summary is not None:signature['global_summary']=summary.declaration()
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is not None:signature['codec']=pair.declaration
    if count>1:
        plan=training_plan(trainer,states)
        largest=max(plan.regions,key=lambda item:item.input.tokens).input
        signature['full_canvas']=[height,width]
        height,width=largest.height,largest.width
    digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    return ActivationWorkload(int(height),int(width),1,int(states.shape[0]),
        'moss/'+('regions/' if count>1 else 'full/')+digest,sequential=count>1)
