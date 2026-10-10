"""Iris TQ settings reach worker policy; CPU dispatch uses a kernel stand-in."""
from types import SimpleNamespace
import sys
import pytest
import torch
import yaml
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package
from core.attention import get_tq_backward_policy,set_tq_backward_policy
from api.param_defaults import TRAINING_DEFAULTS


@pytest.fixture(autouse=True)
def restore_policy():
    previous=get_tq_backward_policy()
    yield
    set_tq_backward_policy('fa2_deterministic' if previous.fa2_deterministic else previous.mode)


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('selected',['omitted',None,'auto','triton','fa2','fa2_deterministic'])
def test_actual_iris_policy_yaml_update_and_resume(tmp_path,monkeypatch,method,selected):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    first,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    api_mode=TRAINING_DEFAULTS['tq_backward_mode'] if selected in ('omitted',None) else selected
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
        attention_backend='tq',tq_backward_mode=api_mode,total_steps=4)
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    output=tmp_path/'policy';output.mkdir()
    section=yaml.safe_load(generate(request.model_dump(),run_name='policy',base_model_path=str(root),
        output_dir=str(output)))
    assert section['config']['process'][0]['train']['tq_backward_mode']==api_mode
    config=dict(seed=17,text_encoding_mode='pre_encoded_cache')
    if selected!='omitted':config['tq_backward_mode']=selected
    record=output/'policy_config.yaml'
    record.write_text(yaml.safe_dump({'config':{'process':[{'train':config}]}}),encoding='utf-8')
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    args=dict(model_path=str(root),output_dir=str(output),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='tq',train_config=config)
    calls=[]
    def forbidden(*a,**kw):calls.append(kw);pytest.fail('FP32 Iris fixture must use native fallback')
    monkeypatch.setitem(sys.modules,'tq_attention',SimpleNamespace(tq_attention=forbidden))
    def policy(owner):
        expected=('fa2',True) if api_mode=='fa2_deterministic' else (api_mode,False)
        current=get_tq_backward_policy()
        assert (current.mode,current.fa2_deterministic)==expected
        assert owner.tq_backward_mode==api_mode
        assert yaml.safe_load(record.read_text(encoding='utf-8'))['config']['process'][0]['train']['tq_backward_mode']==api_mode
    def run(owner,steps):
        before={name:value.detach().clone() for name,value in owner.transformer.state_dict().items()}
        owner.train([data],num_epochs=steps,total_steps=steps,batch_size=1,multi_noise_timesteps=2,
            gradient_accumulation_steps=2,optimizer_type='adamw',save_every_n_steps=2,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
    owner=cls(**args)
    try:
        policy(owner);run(owner,2)
        checkpoint=next(output.glob('*step_000002.safetensors'))
    finally:owner.cleanup()
    resumed=cls(**dict(args,resume_from_checkpoint=str(checkpoint)))
    try:
        policy(resumed)
        loaded=[];original=resumed.load_optimizer_state
        def restore(*a,**kw):
            result=original(*a,**kw);loaded.append(result);return result
        monkeypatch.setattr(resumed,'load_optimizer_state',restore)
        run(resumed,4);assert loaded==[True]
        assert list(output.glob('*step_000004.safetensors'))
    finally:resumed.cleanup()
    assert calls==[] and not torch.cuda.is_initialized()


@pytest.mark.parametrize('selected',['auto','triton','fa2','fa2_deterministic'])
@pytest.mark.parametrize('case',['eligible','mask','head_dim','fp32','failure'])
def test_iris_full_kv_dispatch_passes_policy_and_falls_back(monkeypatch,selected,case):
    from core.models.iris_3b.attention import full_kv_attention
    from core.attention.contracts import AttentionMode
    import torch.nn.functional as F
    calls=[]
    def kernel(q,k,v,**kwargs):
        calls.append(kwargs)
        if case=='failure':raise RuntimeError('synthetic TQ kernel failure')
        assert kwargs['layout']=='NHD'
        return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
            enable_gqa=True,scale=kwargs['sm_scale']).transpose(1,2)
    monkeypatch.setitem(sys.modules,'tq_attention',SimpleNamespace(tq_attention=kernel))
    set_tq_backward_policy(selected)
    dim=32 if case=='head_dim' else 64
    dtype=torch.float32 if case=='fp32' else torch.bfloat16
    torch.manual_seed(17)
    tensors=[torch.randn(1,h,5,dim,dtype=dtype,requires_grad=True) for h in (4,1,1)]
    refs=[x.detach().clone().requires_grad_() for x in tensors]
    mask=torch.ones(5,5,dtype=torch.bool) if case=='mask' else None
    if mask is not None:mask[:,-1]=False
    kwargs=dict(attn_mask=mask,enable_gqa=True,mode=AttentionMode.TRAINING,query_chunk_tokens=0)
    if case=='failure':
        with pytest.raises(RuntimeError,match="tq kernel failed and fallback_policy='error'"):
            full_kv_attention(*tensors,backend='tq',**kwargs)
        assert len(calls)==1
        assert calls[0]['backward_mode']==('fa2' if selected=='fa2_deterministic' else selected)
        assert calls[0]['fa2_deterministic']==(selected=='fa2_deterministic')
        assert not torch.cuda.is_initialized()
        return
    actual=full_kv_attention(*tensors,backend='tq',**kwargs)
    expected=full_kv_attention(*refs,backend='native',**kwargs)
    torch.testing.assert_close(actual,expected,rtol=.01,atol=.01)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for x,ref in zip(tensors,refs):
        assert x.grad is not None and torch.isfinite(x.grad).all()
        torch.testing.assert_close(x.grad,ref.grad,rtol=.05,atol=.002)
    assert len(calls)==(1 if case in ('eligible','failure') else 0)
    if calls:
        assert calls[0]['backward_mode']==('fa2' if selected=='fa2_deterministic' else selected)
        assert calls[0]['fa2_deterministic']==(selected=='fa2_deterministic')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('value',['unknown','',False,7,[]])
def test_bad_raw_policy_refuses_before_model(package,tmp_path,monkeypatch,value):
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*a,**kw):pytest.fail('bad TQ policy reached model weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    with pytest.raises(ValueError,match='tq_backward_mode'):
        LoRATrainer(model_path=str(package),output_dir=str(tmp_path/'bad'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config={'tq_backward_mode':value})
