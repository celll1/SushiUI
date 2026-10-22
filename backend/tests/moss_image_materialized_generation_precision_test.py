"""Materialized adapters retain saved factors across low-precision generation."""
from copy import deepcopy
import json
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from core.adapters.composite import CompositeAdapterLayer
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import make_session,component,declared_paths,flatten_to_key
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.relora_materialization import read_record
from moss_image_relora_materialization_test import source,owner as relora_owner
from moss_image_materialized_lora_test import owner as lora_owner
from moss_image_control_training_test import dataset,train


def trained(root,method,role,parent):
    source(root,parent=parent)
    owner=relora_owner(root,root/'run',role) if method=='relora' else lora_owner(root,root/'run',role,resume=None,rank=2)
    step=3 if method=='relora' else 2
    train(owner,dataset(root),total_steps=step,text_encoding_mode='onthefly_gpu' if role in ('text','joint') else 'swap_onthefly')
    path=next(owner.output_dir.glob(f'run_step_{step:06d}.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    return path,metadata


def run(parts):
    with torch.no_grad():
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        value=parts['transformer'](text.new_ones(1,8,2,3),torch.tensor([400.]),text,mask).sample
    return text,value


class DenseReference(nn.Module):
    def __init__(self,base,down,up,scale,strength):
        super().__init__();self.base=base
        self.register_buffer('down',down.clone());self.register_buffer('up',up.clone())
        self.scale=scale;self.strength=strength
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.down.to(x.dtype)),self.up.to(x.dtype))*self.scale*self.strength


def reference(parts,metadata,tensors,strength):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    record=read_record(metadata)
    def slot(path):
        text=path.startswith('text_encoder.');owner=parts['text_encoder' if text else 'transformer']
        relative=path.removeprefix('text_encoder.') if text else path
        parent,name=relative.rsplit('.',1)
        return owner.get_submodule(parent),name
    if strength:
        for path in record['execution_targets']:
            parent,name=slot(path);base=parent[name] if isinstance(parent,nn.ModuleDict) else getattr(parent,name)
            if not isinstance(base,ConvRotInt8Linear):continue
            linear=nn.Linear(base.in_features,base.out_features,bias=base.bias is not None,device='meta')
            linear.weight=nn.Parameter(dequantize_int8_convrot_weight(base.weight,base.weight_scale.reshape(-1,1),base.convrot_groupsize).to(base.compute_dtype).contiguous(),requires_grad=False)
            if base.bias is not None:linear.bias=nn.Parameter(base.bias.detach().clone(),requires_grad=False)
            if isinstance(parent,nn.ModuleDict):parent[name]=linear
            else:setattr(parent,name,linear)
        for path in declared_paths(tensors):
            parent,name=slot(path);base=parent[name] if isinstance(parent,nn.ModuleDict) else getattr(parent,name)
            stem=flatten_to_key(path);down=tensors[stem+'.lora_down.weight'];up=tensors[stem+'.lora_up.weight']
            alpha=float(tensors[stem+'.alpha'].item()) if stem+'.alpha' in tensors else float(metadata['lora_alpha'])
            layer=DenseReference(base,down,up,alpha/down.shape[0],strength)
            if isinstance(parent,nn.ModuleDict):parent[name]=layer
            else:setattr(parent,name,layer)
    return parts


@pytest.mark.parametrize('method',['lora','relora'])
@pytest.mark.parametrize('role',['dit_bridge','text','joint'])
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_saved_materialized_factor_precision_and_low_dtype_reference(tmp_path,method,role,parent,dtype):
    path,metadata=trained(tmp_path,method,role,parent);tensors=load_file(str(path))
    parts=load_components(tmp_path/'base',torch_dtype=dtype)
    initial={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    original=run(parts)
    session=make_session(lambda value:value,lambda *a:None)
    for strength in (1.,-.5,0.):
        oracle=reference(load_components(tmp_path/'base',torch_dtype=dtype),metadata,tensors,strength)
        try:
            load_session(session,[dict(path=str(path),strength=strength)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
            for name,model in [('transformer',parts['transformer']),('text_encoder',parts['text_encoder'])]:
                for relative,module in model.named_modules():
                    if not isinstance(module,CompositeAdapterLayer):continue
                    full=('text_encoder.' if name=='text_encoder' else '')+relative;stem=flatten_to_key(full)
                    for branch in module.branches:
                        for key,value in branch.branch_tensors().items():
                            saved=tensors[stem+'.'+key]
                            assert value.dtype==saved.dtype and torch.equal(value,saved),(full,key,value.dtype,saved.dtype)
                        generator=torch.Generator().manual_seed(81)
                        x=torch.randn(2,module.in_features,generator=generator)
                        down=tensors[stem+'.lora_down.weight'].clone();up=tensors[stem+'.lora_up.weight'].clone()
                        expected=F.linear(F.linear(x,down),up)*(float(tensors[stem+'.alpha'].item())/down.shape[0])*strength
                        torch.testing.assert_close(branch.forward_delta(x),expected,atol=0,rtol=0)
            actual=run(parts);expected=run(oracle)
            for left,right in zip(actual,expected):torch.testing.assert_close(left,right,atol=0,rtol=0)
        finally:session.release()
        for name,state in initial.items():
            for key,value in state.items():assert value.dtype==parts[name].state_dict()[key].dtype and torch.equal(value,parts[name].state_dict()[key]),key
        for left,right in zip(run(parts),original):assert torch.equal(left,right)


@pytest.mark.parametrize('method',['lora','relora'])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_low_dtype_production_operations_and_context_windows(tmp_path,monkeypatch,method,dtype,operation):
    import moss_image_text_timeline_test as timeline
    path,metadata=trained(tmp_path,method,'joint',False)
    parts=load_components(tmp_path/'base',torch_dtype=dtype)
    original={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    monkeypatch.setattr(timeline,'trained',lambda *_:(parts,path))
    from core.pipeline import DiffusionPipelineManager
    original_run=DiffusionPipelineManager._moss_image_run;observed=[]
    def capture(manager,params,*args,**kwargs):
        result=original_run(manager,params,*args,**kwargs)
        observed.append(deepcopy(params['moss_image_actual']['adapter_materialization']))
        if operation=='outpaint':assert all(image.size==(48,32) for image in result[0])
        return result
    monkeypatch.setattr(DiffusionPipelineManager,'_moss_image_run',capture)
    timeline.test_production_switches_actual_context_and_keeps_phase_residency(tmp_path,operation,'heun','karras')
    assert observed
    for records in observed:
        assert [{key:value for key,value in record.items() if key!='artifact'} for record in records]==[read_record(metadata)]
    from core.adapters.composite import count_adapter_wrapper_roots
    for name,state in original.items():
        assert count_adapter_wrapper_roots(parts[name])==0
        for key,value in state.items():assert value.dtype==parts[name].state_dict()[key].dtype and torch.equal(value,parts[name].state_dict()[key]),key


@pytest.mark.parametrize('method',['lora','relora'])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('failure',['cancel','encode'])
def test_low_dtype_failure_restores_execution_only_targets(tmp_path,monkeypatch,method,dtype,failure):
    import moss_image_text_timeline_test as timeline
    from core.adapters.composite import count_adapter_wrapper_roots
    path,_=trained(tmp_path,method,'text',False)
    parts=load_components(tmp_path/'base',torch_dtype=dtype)
    original={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')};before=run(parts)
    monkeypatch.setattr(timeline,'trained',lambda *_:(parts,path))
    timeline.test_timeline_failure_restores_encoder_and_all_branches(tmp_path,monkeypatch,failure)
    for name,state in original.items():
        assert count_adapter_wrapper_roots(parts[name])==0
        for key,value in state.items():assert value.dtype==parts[name].state_dict()[key].dtype and torch.equal(value,parts[name].state_dict()[key]),key
    for left,right in zip(run(parts),before):assert torch.equal(left,right)
