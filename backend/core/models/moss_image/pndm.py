"""Native linear-flow PRK4 bootstrap followed by variable-step PLMS."""
from diffusers.schedulers.scheduling_lms_discrete import LMSDiscreteSchedulerOutput
from .lms import MossLMSScheduler


class MossPNDMScheduler(MossLMSScheduler):
    def step(self,model_output,timestep,sample,return_dict=True,*,rk_velocity=None):
        if rk_velocity is None:return super().step(model_output,timestep,sample,return_dict=return_dict)
        self._record_velocity(model_output,timestep)
        self.last_coefficients=None
        sigma=self.sigmas[self.step_index]
        previous=sample.float()+(self.sigmas[self.step_index+1]-sigma)*rk_velocity.float()
        clean=sample.float()-sigma*self.derivatives[-1]
        self._step_index+=1
        if not return_dict:return previous,clean
        return LMSDiscreteSchedulerOutput(prev_sample=previous,pred_original_sample=clean)
