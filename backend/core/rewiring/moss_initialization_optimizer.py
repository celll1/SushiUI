"""Initialization optimizers reuse native updates and shared BF16 rounding."""
import torch
from core.training.optimizers.stochastic_rounding import Fp32ScratchPool,fp32_master_update,attach_stochastic_rounding


class StochasticAdamW(torch.optim.AdamW):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs,foreach=False)
        self._rounding_pool=Fp32ScratchPool()

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:raise ValueError('Hybrid initialization does not use optimizer closures')
        groups=self.param_groups
        try:
            # Native AdamW clocks and moments belong to each tensor.
            for group in groups:
                for parameter in group['params']:
                    if parameter.grad is None:continue
                    self.param_groups=[dict(group,params=[parameter])]
                    with fp32_master_update(parameter,self._rounding_pool):super().step()
        finally:self.param_groups=groups


def create_optimizer(parameters,lr,options):
    if options['optimizer']=='adamw8bit':
        import bitsandbytes as bnb
        optimizer=bnb.optim.AdamW8bit(parameters,lr=lr,weight_decay=options['weight_decay'])
        if options['stochastic_rounding'] and not attach_stochastic_rounding(optimizer):
            raise ValueError('MOSS initialization optimizer cannot enable stochastic rounding')
        return optimizer
    cls=StochasticAdamW if options['stochastic_rounding'] else torch.optim.AdamW
    return cls(parameters,lr=lr,weight_decay=options['weight_decay'])