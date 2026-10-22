"""Frozen FP8 base functions with source-bound, reversible adapter replay."""
import hashlib
import json
import weakref
import torch
from torch import nn
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.common.convrot_int8_linear import ConvRotInt8Linear

KEY='moss_fp8_base'
FORMAT='moss-frozen-fp8-v1'
OWNED_FORMAT='moss-frozen-fp8-ownership-v2'
DTYPES={'fp8_e4m3fn':torch.float8_e4m3fn,'fp8_e5m2':torch.float8_e5m2}
MATERIAL={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}


def settings(config,method):
    value=config.get('fp8_base_dtype',D['fp8_base_dtype'])
    if value is None or value=='':return None
    if not isinstance(value,str) or value not in DTYPES:raise ValueError('MOSS fp8_base_dtype requires fp8_e4m3fn or fp8_e5m2')
    if method not in ('lora','controlnet','full','full_finetune','relora'):raise ValueError('MOSS FP8 base requires a supported training method')
    if config.get('weight_decompose',D['weight_decompose']) and method!='controlnet':raise ValueError('MOSS FP8 DiT base does not support weight decomposition')
    if method in ('full','full_finetune'):
        dit=config.get('train_unet',D['train_unet']);bridge=config.get('train_adapter',D['train_adapter'])
        skipped=config.get('blockskip_enable',D['blockskip_enable']) and (config.get('blockskip_front',D['blockskip_front']) or config.get('blockskip_back',D['blockskip_back']))
        from .fp8_ownership import refiner_only
        if dit and bridge is not False and not skipped and not refiner_only(config):
            raise ValueError('MOSS FP8 Full requires frozen native Linear targets; owned update weights stay floating')
    if config.get('qwen_convrot_training_forward',D['qwen_convrot_training_forward'])!='auto':
        raise ValueError('MOSS FP8 base requires automatic ConvRot execution')
    return value


def digest(tensor):
    from .relora import tensor_digest
    return tensor_digest(tensor)


def record_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def native_paths(model):
    from .model import linear_shapes
    from .residual_unet import native_config
    return sorted(linear_shapes(native_config(model)))


def base_at(model,path):
    from core.adapters.composite import is_adapter_covered
    module=model.get_submodule(path)
    return module.original_module if is_adapter_covered(module) else module


def canonical(base,dtype):
    if isinstance(base,ConvRotInt8Linear):
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
        weight=dequantize_int8_convrot_weight(base.weight.detach().cpu(),base.weight_scale.detach().cpu().reshape(-1,1),base.convrot_groupsize)
    elif isinstance(base,FrozenFP8Linear):weight=(base.weight.float()*base.weight_scale[:,None]).detach().cpu()
    elif type(base) is nn.Linear:weight=base.weight.detach().cpu()
    else:raise ValueError('MOSS FP8 source must be native floating or ConvRot Linear')
    weight=weight.to(dtype).float().contiguous()
    bias=None if base.bias is None else base.bias.detach().cpu().to(dtype).float().contiguous()
    if not torch.isfinite(weight).all() or bias is not None and not torch.isfinite(bias).all():raise ValueError('MOSS FP8 source must be finite')
    return weight,bias


class FrozenFP8Linear(nn.Linear):
    def __init__(self,weight,scale,bias,compute_dtype=torch.float32):
        nn.Module.__init__(self)
        self.out_features,self.in_features=weight.shape
        self.compute_dtype=compute_dtype
        self.register_buffer('weight',weight)
        self.register_buffer('weight_scale',scale)
        self.register_buffer('bias',bias)

    def _apply(self,fn,recurse=True):
        previous_dtype=self.compute_dtype
        stored={key:self._buffers.pop(key) for key in ('weight','weight_scale','bias')}
        try:
            result=super()._apply(fn,recurse=recurse)
            probe=fn(torch.empty(0,device=stored['weight'].device,dtype=self.compute_dtype))
            destination=probe.device
            self.compute_dtype=probe.dtype
            self._buffers['weight']=fn(stored['weight']).to(stored['weight'].dtype)
            for key in ('weight_scale','bias'):
                value=stored[key];self._buffers[key]=None if value is None else value.to(device=destination)
            return result
        except BaseException:
            self.compute_dtype=previous_dtype
            self._buffers.update(stored);raise

    def forward(self,x):
        weight=(self.weight.float()*self.weight_scale[:,None]).to(x.dtype)
        return torch.nn.functional.linear(x,weight,None if self.bias is None else self.bias.to(x.dtype))


def retain_hooks(layer,base):
    # Share dictionaries so existing RemovableHandles still remove the installed hooks.
    for name in ('_forward_pre_hooks','_forward_pre_hooks_with_kwargs','_forward_hooks',
            '_forward_hooks_with_kwargs','_forward_hooks_always_called',
            '_backward_pre_hooks','_backward_hooks','_is_full_backward_hook'):
        setattr(layer,name,getattr(base,name))
    layer.train(base.training)


def quantize(base,kind,material):
    weight,bias=canonical(base,MATERIAL[material]);maximum=torch.finfo(DTYPES[kind]).max
    norm=weight.abs().amax(dim=1)
    scale=torch.where(norm>0,(norm/maximum).clamp_min(torch.finfo(torch.float32).tiny),torch.ones_like(norm))
    codes=(weight/scale[:,None]).clamp(-maximum,maximum).to(DTYPES[kind]).contiguous()
    layer=FrozenFP8Linear(codes,scale,bias,compute_dtype=MATERIAL[material]).requires_grad_(False)
    source=dict(shape=list(weight.shape),weight=digest(weight),bias=None if bias is None else digest(bias))
    function=dict(shape=list(weight.shape),codes=digest(codes),scale=digest(scale),bias=source['bias'])
    return layer,dict(source=source,function=function)


def read_record(metadata):
    if KEY not in metadata:return None
    try:
        value=json.loads(metadata[KEY]);targets=value['targets']
        if (set(value)!=({'format','dtype','material_dtype','targets','function_sha256'}|({'float_targets'} if value.get('format')==OWNED_FORMAT else set())) or value['format'] not in (FORMAT,OWNED_FORMAT)
                or value['dtype'] not in DTYPES or value['material_dtype'] not in MATERIAL or not isinstance(targets,dict) or not targets):raise ValueError()
        for path,entry in targets.items():
            if not isinstance(path,str) or not path or any(not part for part in path.split('.')):raise ValueError()
            if set(entry)!={'source','function'}:raise ValueError()
            for key,names in (('source',{'shape','weight','bias'}),('function',{'shape','codes','scale','bias'})):
                item=entry[key]
                if set(item)!=names or not isinstance(item['shape'],list) or len(item['shape'])!=2 or any(type(n) is not int or n<1 for n in item['shape']):raise ValueError()
                for name in names-{'shape'}:
                    code=item[name]
                    if code is None and name=='bias':continue
                    if not isinstance(code,str) or len(code)!=64 or any(c not in '0123456789abcdef' for c in code):raise ValueError()
            if entry['source']['shape']!=entry['function']['shape']:raise ValueError()
        if value['format']==OWNED_FORMAT:
            floating=value['float_targets']
            if not isinstance(floating,list) or floating!=sorted(set(floating)) or any(not isinstance(p,str) or not p or any(not part for part in p.split('.')) for p in floating) or set(floating)&set(targets):raise ValueError()
        expected=function_digest(value)
        if value['function_sha256']!=expected:raise ValueError()
    except (ValueError,TypeError,KeyError) as exc:raise ValueError('Invalid MOSS FP8 base declaration') from exc
    return value


def function_digest(value):
    body=dict(format=value['format'],dtype=value['dtype'],functions={key:entry['function'] for key,entry in value['targets'].items()})
    if value['format']==OWNED_FORMAT:body['float_targets']=value['float_targets']
    return record_digest(body)


def configure_training(trainer):
    from .partition_offload import trainer_method
    kind=settings(trainer.config,trainer_method(trainer))
    model=trainer.transformer
    existing=getattr(model,'_moss_fp8_record',None)
    if existing is not None:
        from .fp8_full import configure_existing
        if configure_existing(trainer,existing,kind):return
    if kind is None:return
    material=str(trainer.weight_dtype).removeprefix('torch.')
    material={'float32':'fp32','bfloat16':'bf16','float16':'fp16'}[material]
    paths=native_paths(model)
    from .fp8_ownership import float_paths
    floating=float_paths(trainer,paths,trainer_method(trainer))
    targets={}
    for path in paths:
        if path in floating:continue
        base=base_at(model,path)
        layer,entry=quantize(base,kind,material);targets[path]=entry
        retain_hooks(layer,base)
        parent_path,slot=path.rsplit('.',1) if '.' in path else ('',path)
        setattr(model.get_submodule(parent_path) if parent_path else model,slot,layer)
    if not targets:raise ValueError('MOSS FP8 base has no frozen native Linear targets')
    owned=trainer_method(trainer) in ('full','full_finetune','relora')
    record=dict(format=OWNED_FORMAT if owned else FORMAT,dtype=kind,material_dtype=material,targets=targets)
    if owned:record['float_targets']=floating
    record['function_sha256']=function_digest(record)
    trainer._moss_fp8_record=record;model._moss_fp8_record=record
    if getattr(model,'_moss_dit_execution',None) is not None:
        from .execution import configure_training as configure_decoded
        configure_decoded(trainer)


def metadata(trainer):
    record=getattr(trainer,'_moss_fp8_record',None)
    return {} if record is None else {KEY:json.dumps(record,sort_keys=True)}


def validate_resume(trainer,values):
    if read_record(values)!=getattr(trainer,'_moss_fp8_record',None):raise ValueError('MOSS FP8 base contract differs from saved adapter')


class NativeExecution(nn.Module):
    def __init__(self,base):
        super().__init__();self.reference=weakref.ref(base)
    def forward(self,x):return self.reference()(x)


def prepare_generation(files,model):
    files=list(files)
    if not any(KEY in file.metadata for file in files):return {}
    result={};cache={};paths=native_paths(model)
    for file in files:
        record=read_record(file.metadata)
        if record is None:continue
        if sorted([*record['targets'],*record.get('float_targets',[])])!=paths:raise ValueError('MOSS FP8 native target set differs from loaded model')
        conflicts=[]
        if record['format']==FORMAT and (file.metadata.get('moss_convrot_base_forward') or file.metadata.get('moss_relora_materialization')):
            raise ValueError('MOSS FP8 base conflicts with another base execution contract')
        convrot=file.metadata.get('moss_convrot_base_forward')
        if convrot:conflicts.extend(json.loads(convrot).get('targets',[]))
        materialized=file.metadata.get('moss_relora_materialization')
        if materialized:conflicts.extend(json.loads(materialized).get('execution_targets',[]))
        if (convrot or materialized) and (record['format']==FORMAT or set(conflicts)&set(record['targets'])):
            raise ValueError('MOSS FP8 base conflicts with another base execution contract')
        key=record_digest(record)
        if key not in cache:
            layers={}
            for path in sorted(record['targets']):
                base=base_at(model,path)
                if isinstance(base,FrozenFP8Linear):
                    entry=record['targets'][path]
                    from .fp8_full import validate_function
                    try:validate_function(base.weight,base.weight_scale,base.bias,entry['function'])
                    except ValueError:pass
                    else:layers[path]=base;continue
                layer,entry=quantize(base,record['dtype'],record['material_dtype'])
                if entry!=record['targets'][path]:raise ValueError('MOSS FP8 source/function mismatch at '+path+'; reload the original source with compatible precision')
                existing=existing_executor(model,path,'moss-fp8:'+record['function_sha256'])
                if existing is None:
                    layer.to(device=base.weight.device)
                    retain_hooks(layer,base)
                layers[path]=layer if existing is None else existing
            cache[key]=layers
        result[id(file)]=(record,cache[key])
    return result


def existing_executor(model,path,policy):
    from core.adapters.composite import CompositeAdapterLayer
    module=model.get_submodule(path)
    if isinstance(module,CompositeAdapterLayer):
        for requested,enabled,key in module._base_execution_requests.values():
            if requested==policy and key is not None:
                candidate=module._base_execution_modules[key]
                if isinstance(candidate,FrozenFP8Linear):return candidate
    return None


def install_generation(session,files,model,prepared,*,namespace='moss-fp8',force=False):
    from core.adapters.composite import CompositeAdapterLayer,get_module_slot
    if not prepared and not force:return lambda:None
    installed=[];entries=[]
    all_paths=sorted({path for record,layers in prepared.values() for path in layers}) if prepared else native_paths(model)
    def restore():
        for parent,slot,composite,key in reversed(installed):
            composite.remove_base_execution(key)
            if not len(composite) and not composite._base_execution_requests and get_module_slot(parent,slot) is composite:composite.detach(parent,slot)
        model._moss_fp8_generation=[item for item in getattr(model,'_moss_fp8_generation',[]) if not any(item is entry for entry in entries)]
    try:
        for file in files:
            current=prepared.get(id(file))
            if current is None and file.metadata.get('moss_dit_lora')=='false':continue
            native_contract={}
            from .convrot_training import read_record as convrot_record
            convrot=convrot_record(file.metadata)
            if convrot is not None:native_contract.update({path:True for path in convrot['targets']})
            materialized=file.metadata.get('moss_relora_materialization')
            if materialized:native_contract.update({path:True for path in json.loads(materialized)['execution_targets']})
            for path in all_paths:
                if path in native_contract:continue
                parent_path,slot=path.rsplit('.',1) if '.' in path else ('',path)
                parent=model.get_submodule(parent_path) if parent_path else model
                composite=CompositeAdapterLayer.attach(parent,slot)
                key=f'{namespace}:{id(session)}:{file.branch_name}'
                applies=current is not None and path in current[1]
                policy='moss-fp8:'+current[0]['function_sha256'] if applies else 'native'
                executor=current[1][path] if applies else NativeExecution(composite.original_module)
                try:
                    composite.add_base_execution(key,policy,lambda file=file:session.file_active(file),executor=executor)
                except BaseException:
                    if not len(composite) and not composite._base_execution_requests:composite.detach(parent,slot)
                    raise
                installed.append((parent,slot,composite,key))
        entries=[dict(artifact=file.name,dtype=prepared[id(file)][0]['dtype'],function_sha256=prepared[id(file)][0]['function_sha256'],step_range=file.step_range) for file in files if id(file) in prepared]
        for entry,file in zip(entries,[file for file in files if id(file) in prepared]):
            if getattr(file,'kind',None) is not None:entry['kind']=file.kind
        model._moss_fp8_generation=[*getattr(model,'_moss_fp8_generation',[]),*entries]
    except BaseException:
        restore();raise
    return restore


def describe(model):
    record=getattr(model,'_moss_fp8_record',None)
    entries=getattr(model,'_moss_fp8_generation',[])
    if record is None and not entries:return None
    return dict(format=FORMAT if record is None else record['format'],training=None if record is None else dict(dtype=record['dtype'],function_sha256=record['function_sha256']),adapters=list(entries))
