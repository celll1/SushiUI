"""Request-scoped phase residency with weak ownership of retained MOSS modules."""
import weakref
from .performance import timed
import torch
from core import keep_hot as shared

NAMES=('transformer','text_encoder','vae')


def cuda_device(device):
    return torch.device(device).type=='cuda'


def _modules(manager):
    return {name:manager.moss_image_components[name] for name in NAMES}


def placed(module,device):
    target=torch.device(device)
    return all(value.device.type==target.type and (target.index is None or value.device.index==target.index)
        for value in (*module.parameters(),*module.buffers()))


def evict(manager):
    modules=list(_modules(manager).values())
    modules.extend(module for ref in getattr(manager,'_moss_hot_components',{}).values() if (module:=ref()) is not None)
    failures=[];seen=set()
    for module in modules:
        if id(module) in seen:continue
        seen.add(id(module))
        try:module.to('cpu')
        except Exception as error:failures.append(error)
    shared.clear_resident(manager);manager._moss_hot_components={}
    if failures:raise RuntimeError('MOSS retained component offload failed') from failures[0]


class GenerationResidency:
    def __init__(self,manager,params):
        from api.param_defaults import GENERATION_DEFAULTS as D
        self.manager=manager;self.params={**D,**params};self.modules=_modules(manager)
        self.device=torch.device(manager.device);self.admitted=False
        self.allowed={name:False for name in NAMES}
        requested=self.params['keep_models_hot']
        if type(requested) is not bool:raise ValueError('MOSS keep_models_hot must be boolean')
        from .runtime_quantization import canonical_params
        key_params=canonical_params(manager.moss_image_components,self.params)
        self.key=repr((shared.compute_model_key(manager,key_params),str(self.device),
            getattr(manager,'_override_te_path',None),tuple((name,id(module)) for name,module in self.modules.items())))
        self.record=dict(requested=requested,enabled=False,retained=[],reused=[],staged=[],
            reason='not_admitted',invalidated=False,component_bytes=0)
        previous=shared.resident_components(manager)
        if previous and (not requested or not cuda_device(self.device) or getattr(manager,'_moss_hot_key',None)!=self.key):
            evict(manager);self.record['invalidated']=True
        manager._moss_hot_key=self.key

    def admit(self,*,streaming=False,adapted=False,control=False):
        self.admitted=True;requested=self.params['keep_models_hot']
        exclusions={}
        if not requested:reason='disabled'
        elif not cuda_device(self.device):reason='cpu_inference'
        elif streaming:reason='block_swap'
        else:reason='eligible'
        candidates={name:module for name,module in self.modules.items()} if reason=='eligible' else {}
        if self.params['cpu_text_encoding']:
            candidates.pop('text_encoder',None);exclusions['text_encoder']='cpu_text_encoding'
        if adapted or control:
            for name in ('transformer','text_encoder'):
                candidates.pop(name,None);exclusions[name]='adapter_or_control_rollback'
        for name in shared.resident_components(self.manager)-set(candidates):self.park(name,force=True)
        size=shared.additional_residency_nbytes(self.manager,self.key,candidates)
        self.record.update(reason=reason,component_bytes=size,excluded=exclusions)
        accepted=bool(candidates) and shared.should_keep_resident(self.manager,'moss_combined',self.params,
            is_block_swapped=streaming,is_cpu_inference=not cuda_device(self.device),component_bytes=size)
        if candidates and not accepted:self.record['reason']='vram_guard'
        self.allowed={name:accepted and name in candidates for name in NAMES}
        if not accepted:
            for name in shared.resident_components(self.manager):self.park(name,force=True)

    @timed('transfer.stage',component=1)
    def stage(self,name,device):
        module=self.modules[name];target=torch.device(device)
        resident=shared.is_resident(self.manager,name,self.key)
        default_cuda=target.type=='cuda' and target.index is None
        if resident and placed(module,target) and not default_cuda:
            if name not in self.record['reused']:self.record['reused'].append(name)
            return
        before=[value.device for value in (*module.parameters(),*module.buffers())]
        # A bare CUDA target resolves through .to(), without querying CUDA on CPU probes.
        module.to(target)
        after=[value.device for value in (*module.parameters(),*module.buffers())]
        label='reused' if resident and before==after and placed(module,target) else 'staged'
        if name not in self.record[label]:self.record[label].append(name)

    @timed('transfer.park',component=1)
    def park(self,name,*,force=False):
        if not force and self.allowed[name]:return
        self.modules[name].to('cpu');shared.discard_resident(self.manager,name)

    @timed('residency.cleanup')
    def finish(self,success):
        if not success:
            evict(self.manager);self.record.update(enabled=False,retained=[],reason='failure');return
        if not self.admitted:
            self.allowed={name:self.params['keep_models_hot'] and cuda_device(self.device)
                and shared.is_resident(self.manager,name,self.key) for name in NAMES}
            self.record['reason']='passthrough'
        retained={}
        for name,module in self.modules.items():
            if self.allowed[name] and placed(module,self.device):
                shared.mark_resident(self.manager,name,self.key);retained[name]=weakref.ref(module)
            else:self.park(name,force=True)
        self.manager._moss_hot_components=retained
        self.record.update(enabled=bool(retained),retained=sorted(retained))
