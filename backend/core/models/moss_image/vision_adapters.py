"""Native visual Linear targets and reversible decoded-base execution."""
import json
from torch import nn
from core.adapters import is_adapter_covered

KEY='moss_visual_adapter'
FORMAT='native-visual-linears-v1'


def targets(model):
    covered=[]
    for path,layer in list(model.named_modules()):
        if not path.startswith('visual.') or any(path.startswith(root+'.') for root in covered):continue
        if is_adapter_covered(layer):covered.append(path)
        if isinstance(layer,nn.Linear) or is_adapter_covered(layer):
            parent,slot=path.rsplit('.',1)
            yield 'text_encoder.'+path,model.get_submodule(parent),slot,layer


def read(metadata,tensors=None):
    raw=metadata.get(KEY)
    from .lora import declared_paths
    visual=set() if tensors is None else {name for name in declared_paths(tensors) if name.startswith('text_encoder.visual.')}
    if raw is None:
        if visual:raise ValueError('Undeclared MOSS visual adapter targets')
        return None
    try:record=json.loads(raw)
    except (ValueError,TypeError) as error:raise ValueError('Invalid MOSS visual adapter metadata') from error
    if (not isinstance(record,dict) or set(record)!={'format','language','targets','execution_targets'}
            or record['format']!=FORMAT or type(record['language']) is not bool
            or metadata.get('moss_lora_layout')!='paths-v2'):
        raise ValueError('Invalid MOSS visual adapter declaration')
    for key,prefixes,nonempty in [('targets',('text_encoder.visual.',),True),
            ('execution_targets',('layers.','text_embedder.','text_encoder.language_model.layers.'),False)]:
        values=record[key]
        if (not isinstance(values,list) or nonempty and not values or any(not isinstance(name,str) or not name.startswith(prefixes) for name in values)
                or len(set(values))!=len(values)):
            raise ValueError('Invalid MOSS visual adapter target inventory')
    if tensors is not None:
        language=any(name.startswith('text_encoder.language_model.') for name in declared_paths(tensors))
        if visual!=set(record['targets']) or language!=record['language']:
            raise ValueError('MOSS visual adapter payload does not match declared ownership')
    return record


def configure(trainer):
    from .vision_training import active
    if not active(trainer) or getattr(trainer,'trains_base_weights',False):return
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    execution=[]
    for prefix,model in [('',trainer.transformer),('text_encoder.',trainer.text_encoder)]:
        for name,module in model.named_modules():
            if isinstance(module,ConvRotInt8Linear):
                module._force_dequant=True;execution.append(prefix+name)
    trainer._moss_visual_record=dict(format=FORMAT,language=bool(trainer.train_text_encoder),
        targets=sorted(name for name,*_ in targets(trainer.text_encoder)),execution_targets=sorted(execution))


def configure_frozen(trainer,record):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    for path in record['execution_targets']:
        text=path.startswith('text_encoder.')
        model=trainer.text_encoder if text else trainer.transformer
        module=model.get_submodule(path.removeprefix('text_encoder.') if text else path)
        if isinstance(module,ConvRotInt8Linear):module._force_dequant=True


def install(adapter,layers):
    from core.training.adapters.base_adapter import LORA_COMPONENT_VISION_ENCODER
    from .lora import flatten_to_key
    trainer=adapter.trainer
    count=0
    for path,parent,slot,current in targets(trainer.text_encoder):
        if is_adapter_covered(current):continue
        name=flatten_to_key(path);branch=adapter.build_branch(current,name)
        setattr(parent,slot,branch)
        adapter.register_lora_layer(layers,name,branch,LORA_COMPONENT_VISION_ENCODER);count+=1
    if not count:raise ValueError('MOSS visual encoder has no supported Linear adapter targets')
    return count


def metadata(trainer,tensors):
    record=getattr(trainer,'_moss_visual_record',None) or getattr(trainer,'_moss_frozen_visual_record',None)
    if record is None:return {}
    values={KEY:json.dumps(record,sort_keys=True),'moss_lora_layout':'paths-v2'}
    read(values,tensors)
    return {KEY:values[KEY]}


def install_generation(session,files,components):
    from core.adapters.composite import CompositeAdapterLayer,get_module_slot
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    installed=[];storage=[];receipts=[];seen=set()
    def restore():
        for parent,slot,composite,key in reversed(installed):
            composite.remove_base_execution(key)
            if not len(composite) and not composite._base_execution_requests and get_module_slot(parent,slot) is composite:composite.detach(parent,slot)
        for parameter,data in reversed(storage):parameter.data=data
        session._moss_visual_receipts=[]
    try:
        for file in files:
            record=read(file.metadata,file.tensors)
            if record is None or not file.strength or not (file.apply_to_unet or file.apply_to_text_encoder):continue
            receipts.append(dict(file=file.name,format=FORMAT,targets=len(record['targets']),execution_targets=record['execution_targets']))
            for owner in components:
                if not owner.enabled or owner.module is None or owner.name=='text_encoder' and not file.apply_to_text_encoder:continue
                for parameter in owner.module.parameters():
                    if id(parameter) not in seen and parameter.device.type=='cpu' and (parameter.data_ptr()%64 or not parameter.is_contiguous()):
                        seen.add(id(parameter));storage.append((parameter,parameter.data));parameter.data=parameter.detach().clone().contiguous()
            for path in record['execution_targets']:
                text=path.startswith('text_encoder.')
                if text and not file.apply_to_text_encoder:continue
                owner=next((item for item in components if item.name==('text_encoder' if text else 'transformer') and item.enabled),None)
                if owner is None:continue
                relative=path.removeprefix('text_encoder.') if text else path
                parent_path,slot=relative.rsplit('.',1);parent=owner.module.get_submodule(parent_path)
                current=get_module_slot(parent,slot)
                base=current.original_module if isinstance(current,CompositeAdapterLayer) else current
                if not isinstance(base,ConvRotInt8Linear):continue
                composite=CompositeAdapterLayer.attach(parent,slot);key=f'moss-vision:{id(session)}:{file.branch_name}'
                composite.add_base_execution(key,'dequantized',lambda file=file,text=text:bool((not text or file.apply_to_text_encoder) and session.file_active(file)))
                installed.append((parent,slot,composite,key))
    except BaseException:restore();raise
    session._moss_visual_receipts=receipts
    return restore
