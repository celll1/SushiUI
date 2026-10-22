"""Complete adaptive boundary weights in native MOSS structural adapters."""
from core.adapters.full_module import FullModulePayload
from core.rewiring.detail_gate import DetailGates,NAME as MODULE_NAME

NAME='moss_detail_gates'
KEY='moss_detail_payload'


def register(adapter,layers):
    module=getattr(adapter.trainer.transformer,MODULE_NAME,None)
    if module is None or next(module.parameters(),None) is None:return
    module.float().requires_grad_(bool(adapter.trainer.train_unet))
    if not adapter.owns_hybrid_payload:
        module.requires_grad_(False)
        return
    if NAME in layers:
        if layers[NAME].module is not module:raise ValueError('MOSS detail payload changed during registration')
        return
    from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
    adapter.register_lora_layer(layers,NAME,FullModulePayload(module),LORA_COMPONENT_UNET)


def metadata(adapter,layers):
    trainer=adapter.trainer
    module=getattr(trainer.transformer,MODULE_NAME,None);payload=layers.get(NAME)
    owns=adapter.owns_hybrid_payload
    if module is not None and next(module.parameters(),None) is None:module=None
    if module is not None and owns:
        if not isinstance(payload,FullModulePayload) or payload.module is not module:
            raise ValueError('MOSS adapter save would omit its adaptive detail gates')
        return {KEY:'1'}
    if payload is not None:raise ValueError('Orphan MOSS detail payload')
    return {}


class Transaction:
    def __init__(self,model,files,spec):
        self.model=model;self.original=getattr(model,MODULE_NAME,None);self.prepared=None;self.installed=False
        active=(spec or {}).get('detail_skip')=='adaptive_parent_v1'
        owners=[]
        for file in files:
            values={key.removeprefix(NAME+'.'):value for key,value in file.tensors.items() if key.startswith(NAME+'.')}
            declared=file.metadata.get(KEY)
            if declared not in (None,'1') or bool(values)!=(declared=='1'):
                raise ValueError('MOSS adaptive detail payload declaration is incomplete')
            if not values:continue
            if not active:raise ValueError('MOSS detail payload requires adaptive topology')
            if not file.apply_to_unet or file.strength!=1 or file.step_range is not None and tuple(file.step_range)!=(0,1000) or file.unet_layer_weights:
                raise ValueError('MOSS structural detail gates require strength one and no step/block modulation')
            owners.append((file,values))
        if len(owners)>1:raise ValueError('Only one MOSS detail payload owner can be selected')
        if owners:
            file,values=owners[0]
            self.prepared=DetailGates(spec)
            FullModulePayload(self.prepared).load_tensors(values)
            from core.rewiring.detail_gate import validate_loaded
            from types import SimpleNamespace
            validate_loaded(SimpleNamespace(rewiring_detail_gates=self.prepared))
            reference=next(model.parameters())
            self.prepared.to(device=reference.device).float().requires_grad_(False).eval()
            file.tensors={key:value for key,value in file.tensors.items() if not key.startswith(NAME+'.')}
        elif active and spec['regions'] and self.original is None:
            raise ValueError('MOSS adapter is missing its adaptive detail gates')

    def install(self):
        self.installed=True
        if self.prepared is not None:setattr(self.model,MODULE_NAME,self.prepared)

    def restore(self):
        if not self.installed:return
        if self.original is not None:setattr(self.model,MODULE_NAME,self.original)
        elif hasattr(self.model,MODULE_NAME):delattr(self.model,MODULE_NAME)
        self.installed=False
