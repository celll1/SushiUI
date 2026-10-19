"""Sequential FP32 AdamW updates with BF16 stochastic writeback."""
import torch

from core.training.optimizers.stochastic_rounding import Fp32ScratchPool,fp32_master_update


class StochasticAdamW(torch.optim.AdamW):
    def __init__(self,parameters,**options):
        super().__init__(parameters,foreach=False,**options)
        self._scratch=Fp32ScratchPool()

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        groups=self.param_groups
        try:
            for group in groups:
                parameters=group['params']
                try:
                    self.param_groups=[group]
                    for parameter in parameters:
                        if parameter.grad is None:continue
                        group['params']=[parameter]
                        with fp32_master_update(parameter,self._scratch):
                            super().step()
                finally:
                    group['params']=parameters
        finally:
            self.param_groups=groups
        return loss
