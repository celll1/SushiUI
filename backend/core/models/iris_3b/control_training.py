"""Native RGB control contexts and full-frame prediction-space outpaint reduction."""
import math
import torch
import torch.nn.functional as F
from api.param_defaults import TRAINING_DEFAULTS


def control_context(trainer,ctx,images):
    if not ctx.use_condition_images:
        if ctx.condition_loss_weight_map is not None:
            raise ValueError("Iris control loss maps require explicit control conditioning")
        return None
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    from .control_network import IrisLLLiteControl
    from .standard_control import IrisStandardControl
    adapter=getattr(trainer,"adapter",None);network=getattr(trainer,"controlnet",None)
    if not isinstance(adapter,Iris3BControlAdapter) or not isinstance(network,(IrisLLLiteControl,IrisStandardControl)):
        raise ValueError("Iris control requires its native control adapter/module")
    source=ctx.condition_images
    if (not isinstance(source,torch.Tensor) or source.ndim!=4 or source.shape[0]!=images.shape[0]
            or tuple(source.shape[-2:])!=tuple(images.shape[-2:])):
        raise ValueError("Iris control requires aligned full-frame condition geometry")
    return adapter.make_context(network,source)


class RGBControlReduction:
    def __init__(self,trainer,weights,images):
        if (not isinstance(weights,torch.Tensor) or tuple(weights.shape)!=(images.shape[0],1,*images.shape[-2:])
                or not weights.is_floating_point() or not torch.isfinite(weights).all() or (weights<0).any()):
            raise ValueError("Iris control requires finite nonnegative full-frame [B,1,H,W] loss weights")
        self.weights=weights.to(device=images.device,dtype=torch.float32)
        if not torch.isfinite(self.weights).all():raise ValueError("Iris control loss weights overflow FP32 reduction")
        self.normalize=getattr(trainer,"outpaint_loss_normalize",TRAINING_DEFAULTS["outpaint_loss_normalize"])
        self.seam_lambda=getattr(trainer,"outpaint_seam_grad_lambda",TRAINING_DEFAULTS["outpaint_seam_grad_lambda"])
        if type(self.normalize) is not bool:raise ValueError("Iris outpaint_loss_normalize requires a boolean")
        if (isinstance(self.seam_lambda,bool) or not isinstance(self.seam_lambda,(int,float))
                or not math.isfinite(self.seam_lambda) or self.seam_lambda<0):
            raise ValueError("Iris outpaint_seam_grad_lambda requires a finite nonnegative number")
        self.known=self.weights<.5
        self.generate=self.weights>.5
        self.ring=(F.max_pool2d(self.known.float(),3,1,1)>.5)&~self.known
        self.cross_x=self.known[...,1:]!=self.known[...,:-1]
        self.cross_y=self.known[...,1:,:]!=self.known[...,:-1,:]

    def __call__(self,prediction,target):
        expected=(self.weights.shape[0],3,*self.weights.shape[-2:])
        if (not isinstance(prediction,torch.Tensor) or not isinstance(target,torch.Tensor)
                or tuple(prediction.shape)!=expected or tuple(target.shape)!=expected
                or not prediction.is_floating_point() or not target.is_floating_point()
                or prediction.device!=self.weights.device or target.device!=prediction.device):
            raise ValueError("Iris control reduction requires matching RGB velocity and loss-map geometry")
        error=prediction.float()-target.float()
        loss=(error.square()*self.weights).flatten(1).mean(1)
        if self.normalize:loss=loss/self.weights.flatten(1).mean(1).clamp_min(1e-8)
        if self.seam_lambda:
            dx=error[...,1:]-error[...,:-1];dy=error[...,1:,:]-error[...,:-1,:]
            numerator=(dx.square()*self.cross_x).flatten(1).sum(1)+(dy.square()*self.cross_y).flatten(1).sum(1)
            denominator=(self.cross_x.flatten(1).sum(1)+self.cross_y.flatten(1).sum(1))*3+1e-8
            loss=loss+self.seam_lambda*numerator/denominator
        return loss

    def region(self,box):
        if self.seam_lambda:
            raise ValueError("Iris positive seam-gradient loss requires full-canvas partition replay")
        weights=self.weights[...,box.top:box.bottom,box.left:box.right]
        denominator=self.weights.flatten(1).mean(1).clamp_min(1e-8) if self.normalize else 1.
        def reduce(prediction,target):
            if prediction.shape!=target.shape or prediction.shape!=(weights.shape[0],3,*weights.shape[-2:]):
                raise ValueError("Iris Control region loss disagrees with core geometry")
            return ((prediction.float()-target.float()).square()*weights).flatten(1).mean(1)/denominator
        return reduce

    @staticmethod
    def _masked_mean(values,mask):
        count=mask.flatten(1).sum(1)
        mean=(values*mask).flatten(1).sum(1)/(count*3).clamp_min(1e-8)
        return torch.where(count>0,mean,torch.full_like(mean,float("nan")))

    def monitor(self,trainer,prediction,target,pred_x0,images,sigma):
        with torch.no_grad():
            errors=(prediction.float()-target.float()).square()
            clean=(pred_x0-images.float()).square()
            count=self.generate.sum()*3+1e-8
            trainer._last_gen_region_loss=((errors*self.generate).sum()/count).detach()
            ring_count=self.ring.sum()
            trainer._last_seam_ring_loss=(((errors*self.ring).sum()/(ring_count*3+1e-8)).detach(),ring_count.detach())
            s=sigma.flatten().detach().float()
            trainer._last_loss_vs_t=dict(t=s,snr=((1-s)/s.clamp_min(1e-8)).square(),
                eps_known=self._masked_mean(errors,self.known),eps_gen=self._masked_mean(errors,self.generate),
                eps_seam=self._masked_mean(errors,self.ring),x0_known=self._masked_mean(clean,self.known),
                x0_gen=self._masked_mean(clean,self.generate))


def loss_reduction(trainer,ctx,images):
    if ctx.condition_loss_weight_map is None:
        if ctx.use_condition_images:
            trainer._last_gen_region_loss=None;trainer._last_seam_ring_loss=None;trainer._last_loss_vs_t=None
        return None
    if not ctx.use_condition_images:raise ValueError("Iris control loss maps require explicit control conditioning")
    return RGBControlReduction(trainer,ctx.condition_loss_weight_map,images)
