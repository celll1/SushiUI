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
DTYPES={'fp8_e4m3fn':torch.float8_e4m3fn,'fp8_e5m2':torch.float8_e5m2}
MATERIAL={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}


def settings(config,method):
    value=config.get('fp8_base_dtype',D['fp8_base_dtype'])
    if value is None or value=='':return None
    if not isinstance(value,str) or value not in DTYPES:raise ValueError('MOSS fp8_base_dtype requires fp8_e4m3fn or fp8_e5m2')
    if method not in ('lora','controlnet'):raise ValueError('MOSS FP8 frozen base currently requires LoRA or Control training')
    if config.get('weight_decompose',D['weight_decompose']) and method!='controlnet':raise ValueError('MOSS FP8 DiT base does not support weight decomposition')
    if config.get('qwen_convrot_training_forward',D['qwen_convrot_training_forward'])!='auto':
        raise ValueError('MOSS FP8 base requires automatic ConvRot execution')
    if config.get('blocks_to_swap',D['blocks_to_swap']) and not config.get('block_swap_h2d_only',D['block_swap_h2d_only']):
        raise ValueError('MOSS FP8 training block swap requires block_swap_h2d_only=true')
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
        if (set(value)!={'format','dtype','material_dtype','targets','function_sha256'} or value['format']!=FORMAT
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
        expected=record_digest(dict(format=FORMAT,dtype=value['dtype'],functions={key:entry['function'] for key,entry in targets.items()}))
        if value['function_sha256']!=expected:raise ValueError()
    except (ValueError,TypeError,KeyError) as exc:raise ValueError('Invalid MOSS FP8 base declaration') from exc
    return value


def configure_training(trainer):
    from .partition_offload import trainer_method
    kind=settings(trainer.config,trainer_method(trainer))
    if kind is None:return
    model=trainer.transformer
    material=str(trainer.weight_dtype).removeprefix('torch.')
    material={'float32':'fp32','bfloat16':'bf16','float16':'fp16'}[material]
    targets={}
    for path in native_paths(model):
        base=base_at(model,path)
        layer,entry=quantize(base,kind,material);targets[path]=entry
        retain_hooks(layer,base)
        parent_path,slot=path.rsplit('.',1) if '.' in path else ('',path)
        setattr(model.get_submodule(parent_path) if parent_path else model,slot,layer)
    record=dict(format=FORMAT,dtype=kind,material_dtype=material,targets=targets)
    record['function_sha256']=record_digest(dict(format=FORMAT,dtype=kind,functions={key:entry['function'] for key,entry in targets.items()}))
    trainer._moss_fp8_record=record;model._moss_fp8_record=record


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
        if sorted(record['targets'])!=paths:raise ValueError('MOSS FP8 native target set differs from loaded model')
        if file.metadata.get('moss_convrot_base_forward') or file.metadata.get('moss_relora_materialization'):
            raise ValueError('MOSS FP8 base conflicts with another base execution contract')
        key=record_digest(record)
        if key not in cache:
            layers={}
            for path in paths:
                base=base_at(model,path);layer,entry=quantize(base,record['dtype'],record['material_dtype'])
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
            if current is None:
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
                policy='native' if current is None else 'moss-fp8:'+current[0]['function_sha256']
                executor=NativeExecution(composite.original_module) if current is None else current[1][path]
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
    return dict(format=FORMAT,training=None if record is None else dict(dtype=record['dtype'],function_sha256=record['function_sha256']),adapters=list(entries))
