"""Iris native stochastic depth scales both streams and leaves pixel/sample execution intact."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch import nn
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import setup,cpu_threads


class IdentityBlock(nn.Module):
    def forward(self,s,y,*args):return s,y


class ScaledBlock(nn.Module):
    def __init__(self,block,scale):super().__init__();self.block=block;self.scale=scale
    def forward(self,s,y,*args):
        a,b=self.block(s,y,*args)
        return (1-self.scale)*s+self.scale*a,(1-self.scale)*y+self.scale*b


@pytest.mark.parametrize('checkpoint',['none','full'])
@pytest.mark.parametrize('mask,eligible',[
    ([True,False],[0,1]),([False,True],[0,1]),([False,False],[0]),([True,True],[0,1])])
def test_native_dual_single_residual_and_gradient_oracle(monkeypatch,checkpoint,mask,eligible):
    from core.training import block_dropout
    model,cfg,positive,_=fixture_model();model.train();model.activation_checkpointing=checkpoint
    oracle=deepcopy(model)
    oracle_parameters=dict(oracle.named_parameters())
    original_blocks=list(oracle.blocks)
    for index,block in enumerate(original_blocks):
        oracle.blocks[index]=IdentityBlock() if mask[index] else ScaledBlock(block,1/.8) if index in eligible else block
    calls=[]
    def draw(depth,rate,start,end,device,exclude=None):
        calls.append((depth,rate,start,end));return mask,eligible
    monkeypatch.setattr(block_dropout,'compute_skip_mask',draw)
    pixels=torch.randn(2,3,8,12);time=torch.tensor([200.,700.])
    options=dict(skip_rate=.2,protect_start=1,protect_end=2)
    actual=model(pixels,time,positive.embeddings,y_mask=positive.mask,capture=(1,2),block_skip_config=options)
    expected=oracle(pixels,time,positive.embeddings,y_mask=positive.mask,capture=(1,2))
    torch.testing.assert_close(actual.x,expected.x,rtol=1e-5,atol=1e-7)
    for key in actual.features:torch.testing.assert_close(actual.features[key],expected.features[key],rtol=1e-5,atol=1e-7)
    actual.x.square().mean().backward();expected.x.square().mean().backward()
    assert calls==[(2,.2,1,2)]
    for name,parameter in model.named_parameters():
        wanted=oracle_parameters[name].grad
        if wanted is None:assert parameter.grad is None,name
        else:torch.testing.assert_close(parameter.grad,wanted,rtol=1e-4,atol=1e-7,msg=name)
    for index,dropped in enumerate(mask):
        if dropped:
            block=model.blocks[index]
            attention=block.attn if hasattr(block,'attn') else block.q_proj
            assert all(p.grad is None for p in attention.parameters())
    assert model.pixel_blocks[0].attn.qkv.weight.grad is not None


def test_eval_zero_and_fully_protected_are_exact_and_do_not_draw(monkeypatch):
    model,_,positive,_=fixture_model();pixels=torch.randn(2,3,8,12);time=torch.tensor([200.,700.])
    torch.manual_seed(4)
    expected=model(pixels,time,positive.embeddings,y_mask=positive.mask).x
    assert torch.equal(expected,model(pixels,time,positive.embeddings,(),positive.mask).x)
    state=torch.random.get_rng_state()
    for config in [dict(skip_rate=0.,protect_start=0,protect_end=0),dict(skip_rate=.2,protect_start=0,protect_end=100)]:
        actual=model(pixels,time,positive.embeddings,y_mask=positive.mask,block_skip_config=config).x
        assert torch.equal(expected,actual) and torch.equal(state,torch.random.get_rng_state())
    model.eval()
    from core.training import block_dropout
    monkeypatch.setattr(block_dropout,'compute_skip_mask',lambda *a,**k:pytest.fail('eval drew a mask'))
    actual=model(pixels,time,positive.embeddings,y_mask=positive.mask,block_skip_config=dict(skip_rate=.2,protect_start=0,protect_end=0)).x
    assert torch.equal(expected,actual)


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('rate',[.2,.9])
def test_actual_trainer_samples_save_resume_stochastic_depth(tmp_path,monkeypatch,method,rate):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training import block_dropout
    initial,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    monkeypatch.setattr(block_dropout,'compute_skip_mask',lambda *a,**k:([True,False],[0]))
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    config=dict(seed=17,block_skip_rate=rate,block_skip_protect_start=1,block_skip_protect_end=2)
    def trainer(resume=None):
        return cls(model_path=str(root),output_dir=str(tmp_path/'out/run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=config.copy(),resume_from_checkpoint=resume)
    owner=trainer();calls=[]
    assert owner.block_skip_config["skip_rate"]==min(rate,.35)
    handle=owner.transformer.blocks[0].register_forward_pre_hook(lambda m,a:calls.append(m.training))
    before={name:p.clone() for name,p in owner.transformer.named_parameters() if name.startswith('blocks.0.')}
    opts=dict(num_epochs=3,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[dict(positive='red fox',negative='')],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler='heun',
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    try:
        owner.train([data],**opts)
        assert calls and not any(calls)
        for name,p in owner.transformer.named_parameters():
            if name in before:assert torch.equal(before[name],p),name
        assert (owner.output_dir/'run_step_000002.safetensors').is_file()
        assert list(owner.output_dir.rglob('step_*_sample_*.png'))
        assert owner.transformer.training
        resumed=trainer('latest')
        resumed_calls=[]
        resumed_hook=resumed.transformer.blocks[0].register_forward_pre_hook(lambda m,a:resumed_calls.append(m.training))
        try:
            resumed.train([data],**(opts|dict(total_steps=3,resume_from_checkpoint='latest')))
            assert resumed_calls and not any(resumed_calls)
            assert (resumed.output_dir/'run_step_000003.safetensors').is_file()
            assert {float(state['step']) for state in resumed.optimizer.state.values()}=={3.}
        finally:resumed_hook.remove();resumed.cleanup()
    finally:handle.remove();owner.cleanup()


@pytest.mark.parametrize('policy',[dict(block_skip_rate=-.1),dict(block_skip_rate=float('nan')),
    dict(block_skip_rate=.2,block_skip_protect_start=-1),dict(block_skip_rate=.2,block_skip_protect_start=3,block_skip_protect_end=2),
    dict(block_skip_rate=.2,blocks_to_swap=1),dict(block_skip_rate=.2,blockskip_enable=True)])
def test_api_contract_refuses_invalid_or_pending_combinations(tmp_path,policy):
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    with pytest.raises(ValueError):TrainingRunCreateRequest(base_model_path=str(root),**policy)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_api_yaml_edit_defaults_and_feature_capability(tmp_path,method):
    import yaml
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from api.arch_capabilities import training_feature_unsupported_reason
    from api.param_defaults import TRAINING_DEFAULTS
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    requested=dict(block_skip_rate=.2,block_skip_protect_start=1,block_skip_protect_end=2)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=1,**requested)
    generator=TrainingConfigGenerator()
    generate=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
    document=yaml.safe_load(generate(request.model_dump(),run_name='depth',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
    process=document['config']['process'][0]
    _prepare_training_process_config(document,str(root))
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in requested.items():assert restored[key]==process['train'][key]==value
    process['train']['blocks_to_swap']=1
    with pytest.raises(ValueError,match='stochastic depth with Block Swap is pending'):
        _prepare_training_process_config(document,str(root))
    assert training_feature_unsupported_reason('iris_3b','stochastic_depth',method) is None
    assert training_feature_unsupported_reason('anima','stochastic_depth',method) is None
    assert training_feature_unsupported_reason('flux2','stochastic_depth',method)
    published=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    runtime=TrainingRunCreateRequest.model_json_schema()['properties']
    for key in requested:
        assert published[key]['description']==runtime[key]['description']
        assert published[key]['default']==runtime[key]['default']==TRAINING_DEFAULTS[key]


def test_repa_rejects_eligible_tap_and_accepts_protected():
    from core.training.repa import assert_repa_depth_compatible
    owner=SimpleNamespace(tread_config=None,blockskip_config=None,
        block_skip_config=dict(skip_rate=.2,protect_start=1,protect_end=2))
    with pytest.raises(ValueError,match='stochastic depth may drop'):assert_repa_depth_compatible(owner,0,2)
    assert_repa_depth_compatible(owner,1,2)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_constructor_block_swap_guard_precedes_weights(tmp_path,monkeypatch,method):
    from core.models.iris_3b.loader import save_model
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',lambda *a,**k:pytest.fail('loaded weights'))
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    with pytest.raises(ValueError,match='stochastic depth with Block Swap is pending'):
        cls(model_path=str(root),output_dir=str(tmp_path/'out'),device='cpu',blocks_to_swap=1,
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=dict(block_skip_rate=.2))


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('dataset_size',[1,3])
def test_random_dropout_masks_and_inputs_resume_exactly(tmp_path,monkeypatch,method,dataset_size):
    import shutil
    from core.training import block_dropout
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    for index in range(dataset_size-1):
        path=tmp_path/f'extra_{index}.png'
        Image.new('RGB',(32,32),(60+index*80,80,60)).save(path)
        data.items.append(dict(data.items[0],image_path=str(path)))
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    config=dict(seed=17,block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0)
    def trainer(folder,resume=None):
        return cls(model_path=str(root),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,attention_backend='native',
            train_config=config.copy(),resume_from_checkpoint=resume)
    masks=[];rows=[]
    draw=block_dropout.compute_skip_mask
    def record_mask(*args,**kwargs):
        result=draw(*args,**kwargs);masks.append(tuple(result[0]));return result
    monkeypatch.setattr(block_dropout,'compute_skip_mask',record_mask)
    def trace(module,args,kwargs):rows.append(tuple(value.detach().clone() for value in args[:3]))
    options=dict(num_epochs=4,total_steps=4,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        max_step_saves_to_keep=5,max_optimizer_saves_to_keep=5,enable_bucketing=False,
        base_resolutions=[32],text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    baseline=trainer(tmp_path/'baseline/run');hook=baseline.transformer.register_forward_pre_hook(trace,with_kwargs=True)
    try:
        baseline.train([data],**options)
        expected_masks=masks.copy();expected_rows=rows.copy()
        assert len(masks)==4 and any(any(mask) for mask in masks) and any(not all(mask) for mask in masks)
        destination=tmp_path/'resumed/run';destination.mkdir(parents=True)
        for path in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(path,destination/path.name)
        masks.clear();rows.clear()
        resumed=trainer(destination,'latest');other_hook=resumed.transformer.register_forward_pre_hook(trace,with_kwargs=True)
        try:
            resumed.train([data],**(options|dict(resume_from_checkpoint='latest')))
            assert masks==expected_masks[2:]
            assert len(rows)==len(expected_rows)-2
            for wanted,actual in zip(expected_rows[2:],rows):
                for a,b in zip(wanted,actual):assert torch.equal(a,b)
            for name,value in baseline.transformer.state_dict().items():
                actual=resumed.transformer.state_dict()[name]
                if method=='lora':assert torch.equal(value,actual),name
                else:torch.testing.assert_close(value,actual,rtol=1e-6,atol=1e-7,msg=name)
            a=baseline.optimizer.state_dict()['state'];b=resumed.optimizer.state_dict()['state']
            assert a.keys()==b.keys()
            for index in a:assert torch.equal(a[index]['step'],b[index]['step'])
        finally:other_hook.remove();resumed.cleanup()
    finally:hook.remove();baseline.cleanup()


@pytest.mark.parametrize('malformed',[
    dict(version=9,cpu=[1],cuda=None),dict(version=1,cpu=[1],cuda=None),
    dict(version=1,cpu=[False],cuda=None),dict(version=1,cpu=[256],cuda=None)])
def test_invalid_rng_does_not_mutate_live_state(malformed):
    from core.models.iris_3b.training_rng import restore
    before=torch.random.get_rng_state()
    with pytest.raises(ValueError):restore(malformed,'cpu')
    assert torch.equal(before,torch.random.get_rng_state())
