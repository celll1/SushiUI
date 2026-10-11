"""Full-canvas auxiliary derivatives with one resident region graph."""
from dataclasses import dataclass
import torch
from core.training.compile_rng import capture
from .partition import IrisPartitionInput
from .training_guidance import objective


@dataclass
class SeamBackward:
    gradient:torch.Tensor
    states:list
    final_rng:tuple
    totals:torch.Tensor
    prediction_loss:torch.Tensor
    combined_loss:torch.Tensor
    metrics:dict


def prepare(trainer,*,plan,clean,noisy,model_time,embeddings,mask,summary_pixels,
            control,reducer,target,sigma,declaration,mix,selected,null_canvas,
            effective,weight,backward_scale,shared_graph,precision,skip_kwargs=None,region_kwargs=None):
    p=trainer.iris_3b_config.model.patch_size
    crop=lambda value,box:value[...,p*box.top:p*box.bottom,p*box.left:p*box.right]
    canvas=torch.empty_like(clean,dtype=torch.float32)
    states=[]
    with torch.no_grad():
        for index,region in enumerate(plan.regions):
            check=getattr(trainer,"_check_stop_requested",None)
            if check is not None:check()
            states.append(capture(trainer.device))
            with precision():
                prediction=trainer.transformer(crop(noisy,region.input).to(trainer.weight_dtype),
                    model_time,embeddings,y_mask=mask,control_context=control,
                    partition_input=IrisPartitionInput(plan.full_height,plan.full_width,region.input,summary_pixels),
                    **(region_kwargs[index] if region_kwargs is not None else skip_kwargs or {})).x
            box=region.core
            canvas[...,p*box.top:p*box.bottom,p*box.left:p*box.right]=crop(prediction,region.core_in_input).float()
    canvas.requires_grad_()
    _,per_item,metrics=objective(trainer,canvas,target,null_canvas,sigma.flatten(),
        declaration,mix,selected,effective_scale_override=effective,loss_reducer=reducer)
    recovered=noisy.float()-sigma*canvas
    recon=(recovered-clean.float()).square().mean((1,2,3))
    combined=(1-weight)*per_item+weight*recon
    total=combined.mean()
    for name in ('snr_regularization_loss','energy_regularization_loss'):
        regularizer=getattr(trainer,name,None)
        if regularizer is not None:
            total=total+regularizer(recovered,clean.float(),sigma.flatten())
    from core.training.ops.crop_decode_loss import compute_crop_decode_loss
    auxiliary,_=compute_crop_decode_loss(trainer,canvas,noisy,sigma.flatten(),clean,
        'flow','velocity',None,predicted_latent=recovered,main_loss=total,pixel_space=True)
    if auxiliary is not None:total=total+auxiliary
    final_rng=capture(trainer.device)
    scaled=total*backward_scale
    if getattr(trainer,"use_grad_scaler",False):scaled=trainer.grad_scaler.scale(scaled)
    scaled.backward(retain_graph=shared_graph)
    # The RGB leaf collects already-scaled derivatives; replay must not scale again.
    gradient=canvas.grad.detach()
    totals=torch.stack((total,per_item.mean(),recon.mean())).detach()
    return SeamBackward(gradient,states,final_rng,totals,per_item.detach(),combined.detach(),metrics)
