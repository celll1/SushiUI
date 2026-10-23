"""Pre-encode distinct text-adapter states before denoiser residency."""
from .conditioning import encode_prompts
from .performance import timed


class ConditioningTimeline:
    @timed('conditioning.prepare')
    def __init__(self,session,encoder,tokenizer,prompts,*,steps,te_device,device,max_sequence_length,cancel,references=None,processor=None,vision_encoder=None,residency=None):
        self.steps=steps;self.device=device;self.profiles=[];self.indices=[]
        self._active=None;self._rows=None
        references={} if references is None else references
        if not isinstance(references,dict) or set(references)-set(prompts):
            raise ValueError('MOSS conditioning references must name existing prompt roles')
        if any(not isinstance(rows,(list,tuple)) or len(rows)!=len(prompts[role]) for role,rows in references.items()):
            raise ValueError('MOSS conditioning references must align with each prompt batch')
        if vision_encoder is not None and processor is not None:
            raise ValueError('MOSS conditioning must select one reference encoder')
        self.reference_counts={role:[len(images) for images in rows] for role,rows in references.items()}
        identities={}
        try:
            if residency is None:encoder.to(te_device)
            else:residency.stage('text_encoder',te_device)
            if vision_encoder is not None:vision_encoder.to(te_device)
            for index in range(steps):
                cancel();session.set_step(index,steps)
                signature=session.execution_signature(('text_encoder',))
                if signature not in identities:
                    rows={}
                    for role,text in prompts.items():
                        cancel()
                        extra={} if role not in references else dict(reference_images=references[role],processor=processor)
                        if vision_encoder is not None and role in references:
                            from .external_vision import encode_reference_prompts
                            value,mask=encode_reference_prompts(encoder,tokenizer,text,references[role],vision_encoder,
                                device=te_device,max_sequence_length=max_sequence_length)
                        else:
                            value,mask=encode_prompts(encoder,tokenizer,text,device=te_device,max_sequence_length=max_sequence_length,**extra)
                        rows[role]=value.detach().cpu();rows[role+'_mask']=mask.detach().cpu()
                    identities[signature]=len(self.profiles);self.profiles.append(rows)
                self.indices.append(identities[signature])
        finally:
            try:
                if residency is None:encoder.to('cpu')
                else:residency.park('text_encoder')
            finally:
                try:
                    if vision_encoder is not None:vision_encoder.to('cpu')
                finally:session.set_step(0,steps)

    @timed('transfer.conditioning')
    def __call__(self,index,total):
        if total!=self.steps:raise ValueError('MOSS conditioning schedule differs from the denoising schedule')
        profile=self.indices[index]
        if profile!=self._active:
            self._rows={key:value.to(self.device) for key,value in self.profiles[profile].items()}
            self._active=profile
        return self._rows

    def receipt(self):
        result=dict(format='adapter-state-timeline-v1',profiles=len(self.profiles),effective_steps=self.steps,step_profiles=self.indices)
        if self.reference_counts:result['reference_images']=self.reference_counts
        return result
