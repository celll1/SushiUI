"""LMS integration of native MOSS flow velocity on the saved sigma grid."""
from diffusers import LMSDiscreteScheduler
from diffusers.schedulers.scheduling_lms_discrete import LMSDiscreteSchedulerOutput


class MossLMSScheduler(LMSDiscreteScheduler):
    @property
    def init_noise_sigma(self):
        return 1.0

    def scale_model_input(self,sample,timestep=None):
        return sample

    def _record_velocity(self,model_output,timestep):
        if self.step_index is None:self._init_step_index(timestep)
        self.derivatives.append(model_output.float())
        if len(self.derivatives)>4:self.derivatives.pop(0)

    def step(self,model_output,timestep,sample,return_dict=True):
        self._record_velocity(model_output,timestep)
        sigma=self.sigmas[self.step_index]
        velocity=self.derivatives[-1]
        # Partial starts have no history before begin_index.
        order=len(self.derivatives)
        coefficients=[self.get_lms_coefficient(order,self.step_index,index) for index in range(order)]
        delta=float(self.sigmas[self.step_index+1]-sigma)
        coefficients[0]=delta-sum(coefficients[1:])
        self.last_coefficients=coefficients
        # Preserve the constant field without cancelling large history terms.
        increment=delta*velocity
        for coefficient,older in zip(coefficients[1:],reversed(self.derivatives[:-1])):
            increment=increment+coefficient*(older-velocity)
        previous=sample.float()+increment
        clean=sample.float()-sigma*velocity
        self._step_index+=1
        if not return_dict:return previous,clean
        return LMSDiscreteSchedulerOutput(prev_sample=previous,pred_original_sample=clean)
