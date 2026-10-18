"""Read-only incoming-gradient diagnostics for MOSS MNT windows."""
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.probes.grad_timestep_cosine import GradTimestepCosineProbe


def validate(config):
    if type(config.get('grad_timestep_cosine_probe',D['grad_timestep_cosine_probe'])) is not bool:
        raise ValueError('MOSS grad_timestep_cosine_probe must be boolean')
    value=config.get('grad_timestep_cosine_sketch_dim',D['grad_timestep_cosine_sketch_dim'])
    if type(value) is not int or value<1:
        raise ValueError('MOSS grad_timestep_cosine_sketch_dim must be a positive integer')


class MossGradientCosine(GradTimestepCosineProbe):
    def __init__(self,trainer,sampler,**kwargs):
        self.owner=trainer;self.sampler=sampler;self.handles=[]
        self._median_law=None;self._median_value=None;self.scale=1.;self.valid=True
        super().__init__(t_split=.5,**kwargs)
        self.t_split=self.median()

    def median(self):
        law=getattr(self.sampler,'current',self.sampler)
        median=getattr(law,'median',None)
        if callable(median):return float(median())
        if law is not self._median_law:
            from core.training.timestep_sampler import quantile_table
            self._median_value=float(quantile_table(law)[512])
            self._median_law=law
        return self._median_value

    def begin_window(self):
        super().begin_window();self.valid=True

    def begin_pass(self,t_value):
        try:
            self.t_split=self.median()
            self.scale=float(self.owner.grad_scaler.get_scale()) if self.owner.use_grad_scaler else 1.
            if not math.isfinite(self.scale) or self.scale<=0:raise ValueError('Invalid diagnostic gradient scale')
            super().begin_pass(t_value)
        except Exception:
            self.valid=False;self._bucket=None

    def incoming(self,parameter,gradient):
        if self.valid:self.observe_gradient(parameter,gradient,scale=self.scale)

    def finish_window(self):
        if not self.valid:return {}
        return {key:max(-1.,min(1.,value)) if key.startswith('grad_cos_t_') and 'npass' not in key else value
            for key,value in super().finish_window().items() if math.isfinite(value)}


def close(trainer):
    probe=getattr(trainer,'_grad_t_cos_probe',None)
    if not isinstance(probe,MossGradientCosine):return
    for handle in probe.handles:handle.remove()
    probe.handles.clear();probe._proj.clear();probe.begin_window()
    probe._median_law=None;probe.owner=None;probe.sampler=None
    trainer._grad_t_cos_probe=None


def configure(trainer,sampler,mnt,batch_size):
    close(trainer);trainer._grad_t_cos_probe=None
    if not trainer.config.get('grad_timestep_cosine_probe',D['grad_timestep_cosine_probe']):return
    if mnt<=1 or batch_size!=1:
        print(f'{trainer.log_prefix} MOSS grad_timestep_cosine_probe needs MNT>1 and batch_size=1; disabled')
        return
    try:
        from .parameter_tracking import components
        views=components(trainer)
        mapping={id(p):name for name,module in views.items() for p in module.parameters()}
        probe=MossGradientCosine(trainer,sampler,components=mapping,
            sketch_dim=trainer.config.get('grad_timestep_cosine_sketch_dim',D['grad_timestep_cosine_sketch_dim']))
        trainer._grad_t_cos_probe=probe
        for module in views.values():
            for parameter in module.parameters():
                if parameter.ndim==2:
                    probe.handles.append(parameter.register_hook(lambda gradient,p=parameter:probe.incoming(p,gradient)))
        print(f'{trainer.log_prefix} MOSS gradient cosine armed: {len(probe.handles)} two-dimensional leaves')
    except Exception as exc:
        close(trainer)
        print(f'{trainer.log_prefix} MOSS gradient cosine unavailable: {exc}; disabled')
