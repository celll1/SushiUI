"""Frozen MOSS FP8 arithmetic and source-bound generation execution on CPU."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from torch import nn
from core.models.moss_image import fp8_base as fp8
from core.adapters.composite import CompositeAdapterLayer
from moss_image_native_test import CONFIG,inputs
from core.models.moss_image.model import MOSSImageTransformer


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('material',fp8.MATERIAL)
def test_fp8_weight_function_input_gradient_and_dtype_moves(kind,material):
    torch.manual_seed(21);base=nn.Linear(7,5)
    with torch.no_grad():base.weight[0].zero_()
    layer,record=fp8.quantize(base,kind,material)
    source=base.weight.detach().to(fp8.MATERIAL[material]).float()
    maximum=torch.finfo(fp8.DTYPES[kind]).max
    row=source.abs().amax(1);scale=torch.where(row>0,row/maximum,torch.ones_like(row))
    weight=(source/scale[:,None]).clamp(-maximum,maximum).to(fp8.DTYPES[kind]).float()*scale[:,None]
    bias=base.bias.detach().to(fp8.MATERIAL[material]).float()
    x=torch.randn(2,3,7,requires_grad=True)
    result=layer(x);expected=torch.nn.functional.linear(x,weight,bias)
    torch.testing.assert_close(result,expected,rtol=0,atol=0)
    result.sum().backward();torch.testing.assert_close(x.grad,torch.ones_like(result)@weight,rtol=0,atol=0)
    assert not list(layer.parameters())
    codes=layer.weight.view(torch.uint8).clone();scales=layer.weight_scale.clone();biases=layer.bias.clone()
    layer.bfloat16().float()
    assert torch.equal(layer.weight.view(torch.uint8),codes)
    assert layer.weight_scale.dtype==layer.bias.dtype==torch.float32
    assert torch.equal(layer.weight_scale,scales) and torch.equal(layer.bias,biases)
    torch.testing.assert_close(layer(x.detach()),expected.detach(),rtol=0,atol=0)


def trainer_and_source(kind='fp8_e4m3fn'):
    torch.manual_seed(43);source=MOSSImageTransformer(**CONFIG)
    trainer=SimpleNamespace(transformer=deepcopy(source),weight_dtype=torch.float32,config=dict(fp8_base_dtype=kind,training_method='lora'))
    fp8.configure_training(trainer)
    return trainer,source


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_fp8_generation_window_switch_and_full_restore(kind):
    trainer,model=trainer_and_source(kind)
    metadata=fp8.metadata(trainer);assert fp8.read_record(metadata)==trainer._moss_fp8_record
    file=SimpleNamespace(metadata=metadata,name='fp8',branch_name='fp8',step_range=(200,800))
    state=dict(active=True);session=SimpleNamespace(file_active=lambda item:state['active'])
    prepared=fp8.prepare_generation([file],model);original=dict(model.named_modules());args=inputs()
    expected=trainer.transformer(*args).sample
    baseline=model(*args).sample
    restore=fp8.install_generation(session,[file],model,prepared)
    torch.testing.assert_close(model(*args).sample,expected,rtol=0,atol=0)
    state['active']=False;torch.testing.assert_close(model(*args).sample,baseline,rtol=0,atol=0)
    state['active']=True;model.bfloat16().float()
    # Original floating weights round on dtype moves; FP8 executor codes/scales do not.
    torch.testing.assert_close(model(*args).sample,expected,rtol=1e-2,atol=1e-2)
    restore()
    assert all(module is dict(model.named_modules())[key] for key,module in original.items())
    assert not any(isinstance(module,CompositeAdapterLayer) for module in model.modules())


def test_source_mutation_and_invalid_record_refuse_before_installation():
    trainer,source=trainer_and_source();metadata=fp8.metadata(trainer)
    file=SimpleNamespace(metadata=metadata,name='test',branch_name='test',step_range=None)
    with torch.no_grad():source.get_submodule(fp8.native_paths(source)[0]).weight.add_(.1)
    with pytest.raises(ValueError,match='mismatch'):fp8.prepare_generation([file],source)
    value=json.loads(metadata[fp8.KEY]);value['function_sha256']='0'*64
    with pytest.raises(ValueError,match='Invalid'):fp8.read_record({fp8.KEY:json.dumps(value)})


def test_fp8_native_conflicts_and_matching_multiple_owners():
    trainer,source=trainer_and_source()
    files=[SimpleNamespace(metadata=fp8.metadata(trainer),name=str(i),branch_name=str(i),step_range=None) for i in range(2)]
    native=SimpleNamespace(metadata={},name='native',branch_name='native',step_range=None)
    active={id(file):True for file in files};active[id(native)]=False
    session=SimpleNamespace(file_active=lambda file:active[id(file)])
    prepared=fp8.prepare_generation([*files,native],source)
    restore=fp8.install_generation(session,[*files,native],source,prepared)
    args=inputs();source(*args)
    active[id(native)]=True
    with pytest.raises(ValueError,match='conflicting'):source(*args)
    restore();assert not any(isinstance(module,CompositeAdapterLayer) for module in source.modules())


@pytest.mark.parametrize('change',[dict(fp8_base_dtype='bad'),dict(fp8_base_dtype=True),dict(blocks_to_swap=1),dict(weight_decompose=True),dict(qwen_convrot_training_forward='dequant')])
def test_invalid_fp8_execution_contract(change):
    with pytest.raises(ValueError):fp8.settings(dict({'fp8_base_dtype':'fp8_e4m3fn'},**change),'lora')


@pytest.mark.parametrize('method',['full','full_finetune','relora','controlnet'])
def test_fp8_mutable_or_control_methods_remain_explicit(method):
    with pytest.raises(ValueError,match='LoRA'):fp8.settings(dict(fp8_base_dtype='fp8_e5m2'),method)


def fp8_comparisons(monkeypatch):
    original=torch.testing.assert_close
    def compare(a,b,**kwargs):
        if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and (a.dtype in fp8.DTYPES.values() or b.dtype in fp8.DTYPES.values()):
            assert a.dtype==b.dtype and a.shape==b.shape
            assert torch.equal(a.detach().cpu().view(torch.uint8),b.detach().cpu().view(torch.uint8))
            return
        return original(a,b,**kwargs)
    monkeypatch.setattr(torch.testing,'assert_close',compare)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_actual_fp8_training_pending_resume_and_generation(tmp_path,monkeypatch,kind,packed,algorithm):
    from moss_image_mnt_sampling_test import run_case
    import moss_image_learning_rates_test as helpers
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from safetensors import safe_open
    original=helpers.make_owner;owners=[];initial=[]
    def make(*args,**kwargs):
        kwargs['extra']=dict(kwargs.get('extra') or {},fp8_base_dtype=kind)
        kwargs['constructor_options']=dict(adapter_algorithm=algorithm)
        owner=original(*args,**kwargs);owners.append(owner)
        initial.append({name:p.detach().clone() for name,p in owner.transformer.named_parameters() if p.requires_grad})
        return owner
    monkeypatch.setattr(helpers,'make_owner',make);fp8_comparisons(monkeypatch)
    run_case(tmp_path,monkeypatch,'lora','independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    owner=owners[0]
    assert owner._moss_fp8_record['dtype']==kind
    assert any(not torch.equal(value,dict(owner.transformer.named_parameters())[name]) for name,value in initial[0].items())
    path=next(owner.output_dir.glob('*step_000016.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as file:
        assert fp8.read_record(file.metadata())==owner._moss_fp8_record
        assert all(file.get_tensor(key).dtype not in fp8.DTYPES.values() for key in file.keys())
    values=load_components(str(tmp_path/'base'),torch_dtype=torch.float32)
    model=values['transformer'];session=make_session(lambda value:value,lambda *args:None)
    owner.transformer.eval();owner.text_encoder.eval()
    generator=torch.Generator('cpu').manual_seed(91)
    latent=torch.randn(1,model.config.latent_channels,8,8,generator=generator);time=torch.tensor([400.])
    with torch.no_grad():
        native_text,native_mask=encode_prompts(values['text_encoder'],values['tokenizer'],['a cat'],device='cpu',max_sequence_length=512)
        native=model(latent,time,native_text,native_mask).sample.clone()
        expected_text,expected_mask=encode_prompts(owner.text_encoder,owner.tokenizer,['a cat'],device='cpu',max_sequence_length=512)
        expected=owner.transformer(latent,time,expected_text,expected_mask).sample.clone()
    load_session(session,[dict(path=str(path),strength=1.,step_range=None if packed else [200,800])],model,component(model),[text_component(values['text_encoder'])])
    session.set_step(4,10)
    with torch.no_grad():
        text,mask=encode_prompts(values['text_encoder'],values['tokenizer'],['a cat'],device='cpu',max_sequence_length=512)
        torch.testing.assert_close(text,expected_text,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(model(latent,time,text,mask).sample,expected,atol=2e-6,rtol=2e-6)
    if packed:session.release()
    session.set_step(0,10)
    with torch.no_grad():
        text,mask=encode_prompts(values['text_encoder'],values['tokenizer'],['a cat'],device='cpu',max_sequence_length=512)
        torch.testing.assert_close(model(latent,time,text,mask).sample,native,atol=0,rtol=0)
    session.release()
    assert not any(isinstance(module,CompositeAdapterLayer) for module in model.modules())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['missing','dtype','source'])
def test_resume_requires_exact_fp8_source_function_contract(change):
    trainer,_=trainer_and_source()
    saved=fp8.metadata(trainer)
    fp8.validate_resume(trainer,saved)
    if change=='missing':saved={}
    elif change=='dtype':
        alternate,_=trainer_and_source('fp8_e5m2');saved=fp8.metadata(alternate)
    else:
        record=json.loads(saved[fp8.KEY]);record['targets'][next(iter(record['targets']))]['source']['weight']='0'*64
        saved={fp8.KEY:json.dumps(record)}
    with pytest.raises(ValueError,match='contract differs'):fp8.validate_resume(trainer,saved)


def test_native_hook_handles_survive_training_and_generation_replacement():
    trainer,model=trainer_and_source()
    path=fp8.native_paths(model)[0];base=model.get_submodule(path);seen=[]
    before=base.register_forward_pre_hook(lambda layer,args:seen.append('pre'))
    after=base.register_forward_hook(lambda layer,args,out:seen.append('post'))
    file=SimpleNamespace(metadata=fp8.metadata(trainer),name='hooks',branch_name='hooks',step_range=None)
    session=SimpleNamespace(file_active=lambda file:True)
    prepared=fp8.prepare_generation([file],model)
    restore=fp8.install_generation(session,[file],model,prepared)
    model(*inputs());assert seen==['pre','post']
    before.remove();after.remove();seen.clear()
    model(*inputs());assert seen==[]
    restore()
    source=MOSSImageTransformer(**CONFIG);base=source.get_submodule(path);seen=[]
    handle=base.register_forward_pre_hook(lambda layer,args:seen.append('training'))
    owner=SimpleNamespace(transformer=source,weight_dtype=torch.float32,config=dict(fp8_base_dtype='fp8_e4m3fn',training_method='lora'))
    fp8.configure_training(owner);source(*inputs());assert seen==['training']
    handle.remove();seen.clear();source(*inputs());assert seen==[]


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_public_api_yaml_worker_trains_fp8_base(tmp_path,monkeypatch,kind):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    records=[];original=fp8.configure_training
    def capture(owner):
        original(owner);records.append(owner._moss_fp8_record)
    monkeypatch.setattr(fp8,'configure_training',capture)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,'lora',True,'priority',
        extra_options=dict(fp8_base_dtype=kind))
    assert len(records)==1 and records[0]['dtype']==kind
    assert not torch.cuda.is_initialized()



def test_partial_executor_registration_rolls_back_without_wrappers(monkeypatch):
    trainer,model=trainer_and_source()
    file=SimpleNamespace(metadata=fp8.metadata(trainer),name='rollback',branch_name='rollback',step_range=None)
    session=SimpleNamespace(file_active=lambda file:True)
    prepared=fp8.prepare_generation([file],model)
    original=CompositeAdapterLayer.add_base_execution;count=0
    def fail_second(self,*args,**kwargs):
        nonlocal count
        count+=1
        if count==2:raise RuntimeError('executor install failure')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(CompositeAdapterLayer,'add_base_execution',fail_second)
    baseline=model(*inputs()).sample
    with pytest.raises(RuntimeError,match='executor install failure'):
        fp8.install_generation(session,[file],model,prepared)
    assert not any(isinstance(module,CompositeAdapterLayer) for module in model.modules())
    torch.testing.assert_close(model(*inputs()).sample,baseline,rtol=0,atol=0)


def test_base_executor_owners_release_independently():
    model=nn.Sequential(nn.Linear(3,2));base=model[0]
    composite=CompositeAdapterLayer.attach(model,0)
    executor,record=fp8.quantize(base,'fp8_e4m3fn','fp32')
    composite.add_base_execution('first','same',lambda:True,executor=executor)
    composite.add_base_execution('second','same',lambda:True,executor=executor)
    assert len(composite._base_execution_modules)==1
    x=torch.ones(1,3);expected=executor(x)
    composite.remove_base_execution('first')
    torch.testing.assert_close(model(x),expected,rtol=0,atol=0)
    assert len(composite._base_execution_modules)==1
    composite.remove_base_execution('second')
    assert len(composite._base_execution_modules)==0
    torch.testing.assert_close(model(x),base(x),rtol=0,atol=0)
