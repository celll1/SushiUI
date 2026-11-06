"""Shared native readout fit for fresh target-channel image codecs."""
from contextlib import contextmanager
import torch


@contextmanager
def flat_calibration(model):
    pair=model.vae_latent_bridge
    if not getattr(pair,'_pending_clean_initialization',False):
        raise ValueError('Clean calibration requires an uninitialized fresh codec')
    saved={name:getattr(model,name,None) for name in ('_residual_unet_spec','token_lift_io','parent_token_io')}
    try:
        for name,value in saved.items():
            if value is not None:setattr(model,name,None)
        pair._calibrating_velocity=True
        yield
    finally:
        for name,value in saved.items():
            if value is not None:setattr(model,name,value)
        pair.__dict__.pop('_calibrating_velocity',None)


@torch.no_grad()
def fit_readout(model,examples,predict,*,readout,layout,ridge):
    from .native_io_calibration import CleanReadoutCalibration
    fit=CleanReadoutCalibration(layout)
    features={}
    hook=readout.register_forward_pre_hook(lambda m,args:features.update(hidden=args[0].detach()))
    try:
        with flat_calibration(model):
            for state,sigma,condition in examples:
                velocity=predict(model,state,sigma,condition)
                fit.add(features.pop('hidden'),state,velocity,sigma,kind='eps_minus_x0')
        coefficient=fit.finish(ridge)
    finally:hook.remove()
    pair=model.vae_latent_bridge
    width=readout.in_features
    readout.weight.copy_(coefficient[:,:width].to(readout.weight))
    pair.output_time.copy_(coefficient[:,width:].to(pair.output_time))
    pair.output_halo.zero_();pair.output_bias.zero_()
    for key in ('_clean_source_residual','_clean_calibration_images','_pending_clean_initialization'):
        pair.__dict__.pop(key,None)
    return dict(samples=fit.fit.samples,ridge=ridge,prediction='sample_v1',output_R=False)
