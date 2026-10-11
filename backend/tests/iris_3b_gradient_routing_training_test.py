"""Public routing policy owns gradients and reference resume semantics."""
from copy import deepcopy
import json
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_vision_training_test import reference_package,construct,train
from core.models.iris_3b.reference_resume import capture,validate,STATE_KEY
from api.routes import TrainingRunCreateRequest
from core.training.training_config import TrainingConfigGenerator


@pytest.mark.parametrize('mnt,gas',[(1,1),(2,2)])
@pytest.mark.parametrize('mixed',[False,True])
def test_full_routing_updates_vision_dit_and_restores_checkpoint(reference_package,tmp_path,mnt,gas,mixed):
    root,data=reference_package
    if mixed:data.items[1]["reference_images"]=[]
    expected=construct(root,tmp_path/'expected',True,True,gradient_routing_ve=True)
    owner=resumed=None
    try:
        initial=deepcopy(expected.text_encoder.state_dict())
        initial_vision=deepcopy(expected.iris_3b_vision.state_dict())
        initial_dit=deepcopy(expected.transformer.state_dict())
        train(expected,data,4,mnt,gas,gradient_routing_ve=True)
        rng=torch.get_rng_state().clone()
        assert any(not torch.equal(value,expected.iris_3b_vision.state_dict()[key]) for key,value in initial_vision.items())
        assert any(not torch.equal(value,expected.transformer.state_dict()[key]) for key,value in initial_dit.items())
        for key,value in initial.items():assert torch.equal(expected.text_encoder.state_dict()[key],value)
        owner=construct(root,tmp_path/'run',True,True,gradient_routing_ve=True)
        train(owner,data,2,mnt,gas,gradient_routing_ve=True)
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        state=json.loads(checkpoint.with_name(checkpoint.stem+'_state.json').read_text(encoding='utf-8'))
        assert state[STATE_KEY]['gradient_routing_ve'] is True and state[STATE_KEY]['schema_version']==2
        resumed=construct(root,tmp_path/'run',True,True,resume='latest',gradient_routing_ve=True)
        train(resumed,data,4,mnt,gas,gradient_routing_ve=True)
        assert torch.equal(torch.get_rng_state(),rng)
        for actual,oracle in [(resumed.transformer,expected.transformer),(resumed.iris_3b_vision,expected.iris_3b_vision),(resumed.text_encoder,expected.text_encoder)]:
            for key,value in oracle.state_dict().items():torch.testing.assert_close(actual.state_dict()[key],value,rtol=2e-5,atol=1e-6)
        assert any(p.grad is None for p in resumed.text_encoder.parameters())
        changed=capture(resumed);changed['gradient_routing_ve']=False
        with pytest.raises(ValueError,match='ownership changed'):
            validate(resumed,{STATE_KEY:changed})
    finally:
        if resumed is not None:resumed.cleanup()
        if owner is not None:owner.cleanup()
        expected.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_routing_config_round_trip(reference_package,method):
    import yaml
    root,_=reference_package
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
        use_reference_images=True,gradient_routing_ve=True,train_text_encoder=True,total_steps=4)
    payload=request.model_dump();payload['_explicit_fields']=sorted(request.model_fields_set)
    generate={'full_finetune':TrainingConfigGenerator.generate_full_finetune_config,
              'lora':TrainingConfigGenerator.generate_lora_config,'relora':TrainingConfigGenerator.generate_relora_config,
              'controlnet':TrainingConfigGenerator.generate_controlnet_config}[method]
    value=yaml.safe_load(generate(payload,run_name='routing',base_model_path=str(root),output_dir='routing'))
    assert value['config']['process'][0]['train']['gradient_routing_ve'] is True


def test_legacy_receipt_is_false_and_cannot_enable_routing(reference_package,tmp_path):
    root,_=reference_package
    owner=construct(root,tmp_path/'legacy',True,True)
    try:
        old=capture(owner);old['schema_version']=1;old.pop('gradient_routing_ve')
        validate(owner,{STATE_KEY:old})
        with pytest.raises(ValueError,match='semantic receipt'):
            validate(owner,{STATE_KEY:dict(old,gradient_routing_ve=False)})
        owner.config['gradient_routing_ve']=True
        with pytest.raises(ValueError,match='ownership changed'):validate(owner,{STATE_KEY:old})
        bad=capture(owner);bad['gradient_routing_ve']=1
        with pytest.raises(ValueError,match='semantic receipt'):validate(owner,{STATE_KEY:bad})
    finally:owner.cleanup()


@pytest.mark.parametrize('method',['lora','relora','standard','lllite'])
def test_reference_adapter_routing_update_and_latest(reference_package,tmp_path,method):
    from core.models.iris_3b.relora_artifacts import native_base
    if method=='lora':
        from iris_3b_reference_lora_training_test import construct as create,train as run
        options=dict(mode='mixed')
    elif method=='relora':
        from iris_3b_reference_relora_training_test import construct as create,train as run
        options=dict(mode='mixed',strategy='full_reset')
    else:
        from iris_3b_reference_control_training_test import construct as create,train as run
        options=dict(kind=method,decoder=True)
    root,data=reference_package
    options.update(gradient_routing_ve=True,cfg_uncond_drop_rate=0.)
    expected=create(root,tmp_path/'expected',**options)
    owner=resumed=None
    try:
        with native_base(expected.iris_3b_encoder.decoder) as decoder:before=deepcopy(decoder.state_dict())
        run(expected,data,4)
        with native_base(expected.iris_3b_encoder.decoder) as decoder:
            for key,value in before.items():torch.testing.assert_close(decoder.state_dict()[key],value,rtol=0,atol=0)
        owner=create(root,tmp_path/'run',**options)
        if method=='relora':
            with pytest.raises(KeyboardInterrupt):run(owner,data,4,stop_after=2)
        else:run(owner,data,2)
        resumed=create(root,tmp_path/'run',resume='latest',**options)
        run(resumed,data,4)
        modules=['transformer','controlnet'] if method in ('standard','lllite') else ['transformer']
        for name in modules:
            for key,value in getattr(expected,name).state_dict().items():
                torch.testing.assert_close(getattr(resumed,name).state_dict()[key],value,rtol=0,atol=3e-8)
        if method in ('lora','relora'):
            for name,layer in expected.lora_layers.items():
                for key,value in layer.branch_tensors().items():
                    torch.testing.assert_close(resumed.lora_layers[name].branch_tensors()[key],value,rtol=0,atol=3e-8)
        state=capture(resumed)
        assert state['gradient_routing_ve'] is True
        assert all(p.grad is None for p in resumed.iris_3b_encoder.decoder.parameters())
        assert all(not p.requires_grad for p in resumed.iris_3b_encoder.vision.parameters())
    finally:
        if resumed is not None:resumed.cleanup()
        if owner is not None:owner.cleanup()
        expected.cleanup()


def test_shared_sigma_null_mixed_routing_has_no_decoder_escape(reference_package,tmp_path,monkeypatch):
    from core.models.iris_3b import training_guidance
    root,data=reference_package
    monkeypatch.setattr(training_guidance,'sigma_null_drop_mask',lambda config,sigma,rate:
        (torch.tensor([False,True],device=sigma.device),None))
    owner=construct(root,tmp_path/'sigma',True,True,gradient_routing_ve=True,
                    qwen_cfg_null_sigma_schedule=True,cfg_uncond_drop_rate=.5,
                    qwen_guidance_loss_weight=.6,qwen_guidance_loss_mix_mode="stochastic")
    before=deepcopy(owner.text_encoder.state_dict())
    try:
        train(owner,data,4,2,2,gradient_routing_ve=True)
        for key,value in before.items():torch.testing.assert_close(owner.text_encoder.state_dict()[key],value,rtol=0,atol=0)
        assert owner._qwen_sigma_null_enabled
    finally:owner.cleanup()


def test_shared_decoder_only_routing_fails_before_backward(reference_package,tmp_path):
    root,data=reference_package
    owner=construct(root,tmp_path/'decoder_only',False,True,gradient_routing_ve=True,train_vision_encoder=False)
    before={name:p.requires_grad for name,p in owner.text_encoder.named_parameters()}
    try:
        with pytest.raises(ValueError,match='decoder-only training'):
            owner.train([data],num_epochs=2,total_steps=2,batch_size=2,save_every_n_steps=0,
                sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
                text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu',
                use_reference_images=True,train_vision_encoder=False,gradient_routing_ve=True)
        assert before=={name:p.requires_grad for name,p in owner.text_encoder.named_parameters()}
    finally:owner.cleanup()
