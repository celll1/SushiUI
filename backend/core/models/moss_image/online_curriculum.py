"""Online crop warmup follows recorded complete-epoch batch counts."""
import hashlib
import json
from .curriculum_crop import CurriculumCropPlanner

FORMAT='moss-online-crop-curriculum-v1'


class OnlineCurriculumPlanner(CurriculumCropPlanner):
    def __init__(self,normal,warmup,config,normal_counts,warm_counts,mnt,planned):
        super().__init__(normal,warmup,0)
        self.options=dict(config);self.normal_counts=list(normal_counts);self.warm_counts=list(warm_counts)
        self.mnt=mnt;self.use_warm=bool(config['res_curriculum_warmup_steps'] and warmup.base_resolutions!=normal.base_resolutions)
        self._batches_per_epoch=list(planned);self._phases={};self._prior=None;self._history=None
        counts_hash=hashlib.sha256(json.dumps([normal_counts,warm_counts]).encode()).hexdigest()
        self.contract=dict(format=FORMAT,options=self.options,normal_resolutions=list(normal.base_resolutions),
            warmup_resolutions=list(warmup.base_resolutions),pixel_alignment=normal.divisibility,
            switch_policy='recorded-complete-cumulative-warmup-epochs',multi_noise_timesteps=mnt,
            epochs=len(normal_counts),base_counts_sha256=counts_hash,future_injections='unestimated')

    def phase(self,prior_batches):
        return 'warmup' if self.use_warm and prior_batches*self.mnt<self.options['res_curriculum_warmup_steps'] else 'normal'

    def spec_for(self,epoch,image_path,ow,oh):
        if epoch not in self._phases:raise ValueError('MOSS online curriculum epoch has not been selected')
        return (self.warmup if self._phases[epoch]=='warmup' else self.normal).spec_for(epoch,image_path,ow,oh)

    def fingerprint(self,dataset_fingerprint=None,num_epochs=0):
        value=[self.contract,self.normal.fingerprint(dataset_fingerprint,num_epochs),self.warmup.fingerprint(dataset_fingerprint,num_epochs)]
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

    def validate_online_journal(self,value):
        state=value.get('curriculum');epoch=value.get('epoch')
        if not isinstance(state,dict) or state.get('format')!=FORMAT or type(epoch) is not int or not 0<=epoch<len(self.normal_counts):
            raise ValueError('MOSS online curriculum journal proof is missing or incompatible')
        history=state.get('base_counts');prior=state.get('prior_batches')
        if not isinstance(history,list) or len(history)!=epoch+1 or any(type(n) is not int or n<0 for n in history):
            raise ValueError('MOSS online curriculum base-count history is invalid')
        injected=value.get('prior_injected_batches')
        if value.get('concept') is not None:
            from .online_concept import validate_state
            validate_state(value)
        if type(prior) is not int or prior<0 or type(injected) is not int or (injected<0 and not value.get('concept')) or prior!=sum(history[:-1])+injected:
            raise ValueError('MOSS online curriculum cumulative batch proof differs')
        phase=self.phase(prior);counts=self.warm_counts if phase=='warmup' else self.normal_counts
        if state.get('phase')!=phase or history[-1]!=value.get('base_batches') or history[-1]!=counts[epoch]:
            raise ValueError('MOSS online curriculum phase/base count differs')
        if any(n not in (self.normal_counts[i],self.warm_counts[i]) for i,n in enumerate(history)):
            raise ValueError('MOSS online curriculum historical grid counts differ')
        return state

    def begin_online_epoch(self,trainer,epoch):
        from .online_crop import recorded_epoch,_read,policy
        _,value=recorded_epoch(trainer,epoch)
        previous=getattr(trainer,'_moss_online_ref',None) or getattr(trainer,'_moss_online_resume_ref',None)
        if value is not None:
            if value.get('policy')!=policy(trainer.config):raise ValueError('MOSS online curriculum policy changed')
            state=self.validate_online_journal(value);prior=state['prior_batches'];history=state['base_counts'][:-1]
            if previous is not None and previous['epoch']==epoch-1:
                older=_read(trainer,previous,epoch-1);old=self.validate_online_journal(older)
                if history!=old['base_counts'] or prior!=old['prior_batches']+len(older['batches']):
                    raise ValueError('MOSS online curriculum epoch chain differs')
        elif epoch==0:prior=0;history=[]
        else:
            if previous is None or previous.get('epoch')!=epoch-1:raise ValueError('MOSS online curriculum prior epoch proof is missing')
            older=_read(trainer,previous,epoch-1);old=self.validate_online_journal(older)
            prior=old['prior_batches']+len(older['batches']);history=old['base_counts']
        self._prior=prior;self._history=list(history);self._phases[epoch]=self.phase(prior)
        self.switch_epoch=epoch+1 if self._phases[epoch]=='warmup' else epoch
        trainer._rc_switch_epoch=self.switch_epoch
        if not trainer._rc_active:trainer._rc_current_phase='normal'

    def online_state(self,epoch,base_count):
        if self._prior is None or epoch not in self._phases:raise ValueError('MOSS online curriculum epoch is not prepared')
        return dict(format=FORMAT,phase=self._phases[epoch],prior_batches=self._prior,base_counts=self._history+[base_count])

    def finish_online_epoch(self,trainer,value):
        state=self.validate_online_journal(value);epoch=value['epoch']
        if state!=self.online_state(epoch,value['base_batches']):raise ValueError('MOSS online curriculum prepared epoch differs')
        planned=list(state['base_counts']);total=state['prior_batches']+len(value['batches'])
        for future in range(epoch+1,len(self.normal_counts)):
            counts=self.warm_counts if self.phase(total)=='warmup' else self.normal_counts
            planned.append(counts[future]);total+=counts[future]
        self._batches_per_epoch=planned
        trainer._crop_step_offsets=self.step_offsets(self.mnt)


def begin_epoch(trainer,epoch):
    planner=trainer.crop_planner
    if isinstance(planner,OnlineCurriculumPlanner):planner.begin_online_epoch(trainer,epoch)
    elif planner is None:
        plan=getattr(trainer,'_moss_concept_resolution',None)
        begin=getattr(plan,'begin_online_epoch',None)
        if callable(begin):begin(trainer,epoch)
