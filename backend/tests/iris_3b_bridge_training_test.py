"""Iris bridge ownership, separate LR, native export and real trainer continuation."""
from pathlib import Path
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from core.models.iris_3b.loader import load_model

CASES=[(True,None,None),(True,False,None),(True,True,.0002),
       (False,True,.0002),(True,True,0.),(True,None,.0002)]


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('denoiser,choice,rate',CASES)
def test_real_bridge_ownership_update_save_and_resume(tmp_path,monkeypatch,method,denoiser,choice,rate):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b.lora import generation_adapters
    initial,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    cfg=dict(seed=17,text_encoding_mode='pre_encoded_cache',train_adapter=choice,adapter_lr=rate)
    args=dict(model_path=str(root),output_dir=str(tmp_path/'bridge_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_unet=denoiser,train_config=cfg,learning_rate=.0001)
    if method=='lora':args.update(lora_rank=4,lora_alpha=4,lora_dtype='fp32')
    owner=cls(**args)
    enabled=denoiser if choice is None else choice
    separate=choice is not None or rate is not None
    opts=dict(batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
        latent_encoding_mode='onthefly_gpu',optimizer_type='adamw')
    def run(trainer,steps):trainer.train([data],num_epochs=steps,total_steps=steps,**opts)
    try:
        before={k:p.detach().clone() for k,p in owner.transformer.named_parameters()}
        if method=='full_finetune':
            bridge_params=[p for k,p in owner.transformer.named_parameters() if k.startswith('y_embedder.')]
            assert all(p.requires_grad==enabled for p in bridge_params)
        else:
            keys=list(owner.lora_layers)
            assert any(k.startswith('lora_unet_y_embedder_') for k in keys)==enabled
            assert any(not k.startswith('lora_unet_y_embedder_') for k in keys)==denoiser
        run(owner,2)
        changed={k for k,p in owner.transformer.named_parameters() if not torch.equal(p,before[k])}
        bridge_changed=any(k.startswith('y_embedder.') for k in changed)
        body_changed=any(not k.startswith('y_embedder.') for k in changed)
        assert bridge_changed==(enabled and rate!=0.)
        assert body_changed==denoiser
        expected_groups=(['unet'] if denoiser else [])+(['adapter'] if enabled and separate else [])
        assert [g['component'] for g in owner.optimizer.param_groups]==expected_groups
        if enabled and separate:
            group=next(g for g in owner.optimizer.param_groups if g['component']=='adapter')
            assert group['lr']==(.0001 if rate is None else rate)
        saved=owner.output_dir/'bridge_run_step_000002.safetensors'
        inputs=(torch.randn(1,3,8,12),torch.tensor([500.]),torch.randn(1,8,2,32))
        mask=torch.ones(1,8,dtype=torch.long)
        owner.transformer.eval()
        with torch.no_grad():expected=owner.transformer(*inputs,y_mask=mask).x
        inference,_=load_model(saved if method=='full_finetune' else root,dtype=torch.float32)
        inference.eval()
        with torch.no_grad():
            if method=='lora':
                with generation_adapters(inference,[dict(path=str(saved),strength=1.)],resolve_path=str):
                    actual=inference(*inputs,y_mask=mask).x
            else:actual=inference(*inputs,y_mask=mask).x
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        resumed=cls(**(args|dict(resume_from_checkpoint=str(saved))))
        try:
            run(resumed,3)
            assert [g['component'] for g in resumed.optimizer.param_groups]==expected_groups
            assert {float(state['step']) for state in resumed.optimizer.state.values()}=={3.}
            assert (resumed.output_dir/'bridge_run_step_000003.safetensors').is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_api_yaml_edit_bridge_only(tmp_path,method):
    import yaml
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_check_adapter_params,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
        train_unet=False,train_adapter=True,adapter_lr=.0002,total_steps=1)
    _check_adapter_params(request)
    gen=TrainingConfigGenerator()
    generate=gen.generate_lora_config if method=='lora' else gen.generate_full_finetune_config
    process=yaml.safe_load(generate(request.model_dump(),run_name='bridge',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))['config']['process'][0]
    from core.training.train_runner import _assert_training_scope_is_nonempty
    _assert_training_scope_is_nonempty(method,process['train'],architecture='iris_3b')
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in dict(train_unet=False,train_adapter=True,adapter_lr=.0002).items():
        assert process['train'][key]==restored[key]==value


@pytest.mark.parametrize('rate',[-1.,float('inf'),float('nan')])
def test_api_refuses_invalid_bridge_lr(tmp_path,rate):
    from iris_3b_native_test import fixture_model
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(base_model_path=str(root),adapter_lr=rate)



def test_bridge_schema_matches_runtime_defaults():
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    published=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    runtime=TrainingRunCreateRequest.model_json_schema()['properties']
    for key in ['train_adapter','adapter_lr']:
        assert published[key]['description']==runtime[key]['description']
        assert published[key]['default']==runtime[key]['default']==TRAINING_DEFAULTS[key]



def test_runner_requires_explicit_bridge_when_denoiser_is_off():
    from core.training.train_runner import _assert_training_scope_is_nonempty
    for method in ['lora','full_finetune']:
        for choice in [None,False]:
            with pytest.raises(ValueError,match='train'):
                _assert_training_scope_is_nonempty(method,dict(train_unet=False,
                    train_text_encoder=False,train_image_encoder=False,train_adapter=choice),architecture='iris_3b')
