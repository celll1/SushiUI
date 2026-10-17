"""Pre-encode distinct text-adapter states before denoiser residency."""
from .conditioning import encode_prompts


class ConditioningTimeline:
    def __init__(self,session,encoder,tokenizer,prompts,*,steps,te_device,device,max_sequence_length,cancel):
        self.steps=steps;self.device=device;self.profiles=[];self.indices=[]
        self._active=None;self._rows=None
        identities={}
        try:
            encoder.to(te_device)
            for index in range(steps):
                cancel();session.set_step(index,steps)
                signature=session.execution_signature(('text_encoder',))
                if signature not in identities:
                    rows={}
                    for role,text in prompts.items():
                        cancel()
                        value,mask=encode_prompts(encoder,tokenizer,text,device=te_device,max_sequence_length=max_sequence_length)
                        rows[role]=value.detach().cpu();rows[role+'_mask']=mask.detach().cpu()
                    identities[signature]=len(self.profiles);self.profiles.append(rows)
                self.indices.append(identities[signature])
        finally:
            encoder.to('cpu');session.set_step(0,steps)

    def __call__(self,index,total):
        if total!=self.steps:raise ValueError('MOSS conditioning schedule differs from the denoising schedule')
        profile=self.indices[index]
        if profile!=self._active:
            self._rows={key:value.to(self.device) for key,value in self.profiles[profile].items()}
            self._active=profile
        return self._rows

    def receipt(self):
        return dict(format='adapter-state-timeline-v1',profiles=len(self.profiles),effective_steps=self.steps,step_profiles=self.indices)
