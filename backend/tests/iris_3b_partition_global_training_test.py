"""Public Iris summary lifecycle: optimizer, artifact, generation and continuation."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run
from core.models.iris_3b.partition_global import NAME,METADATA_KEY,configure_training


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_summary_optimizer_artifact_generation_and_resume(tmp_path,monkeypatch,method,profile,count):
    actual_run(tmp_path,monkeypatch,method,profile,count,global_options=dict(
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2))


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
def test_summary_packed_frozen_base_resume(tmp_path,monkeypatch,fp8):
    actual_run(tmp_path,monkeypatch,'lora','native',2,fp8=fp8,global_options=dict(
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,dit_partition_global_tokens=2))


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_summary_alias_yaml_runner_and_edit_restore(tmp_path,monkeypatch,method,source):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _apply_dit_checkpoint_contract
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    prefix='dit_partition_' if source=='canonical' else 'qwen_partition_'
    settings=dict(training_enabled=True,mode='fixed',global_adapter_enabled=True,global_rank=3,global_tokens=2)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,
        **{prefix+key:value for key,value in settings.items()})
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    process=yaml.safe_load(generate(request.model_dump(),run_name='summary',base_model_path=str(root),
        output_dir=str(tmp_path)))['config']['process'][0]
    _apply_dit_checkpoint_contract(str(root),process['train'])
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in settings.items():
        assert process['train']['dit_partition_'+key]==restored['dit_partition_'+key]==value
    properties=yaml.safe_load(open('openapi.yaml',encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in ('dit_partition_training_enabled','dit_partition_global_adapter_enabled'):
        assert properties[key]['description']==TrainingRunCreateRequest.model_fields[key].description


@pytest.mark.parametrize('setting,value',[
    ('dit_partition_training_enabled',False),('train_unet',False),('dit_partition_global_rank',513),
    ('dit_partition_global_tokens',257),('dit_partition_global_rank',True),('dit_partition_global_tokens',0)])
def test_bad_summary_configuration_refuses_before_weights(tmp_path,monkeypatch,setting,value):
    from core.training.lora_trainer import LoRATrainer
    initial,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    def forbidden(*a,**kw):pytest.fail('invalid summary setup reached weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    options=dict(dit_partition_training_enabled=True,dit_partition_global_adapter_enabled=True)
    options[setting]=value
    with pytest.raises(ValueError,match='Iris'):
        LoRATrainer(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,train_unet=options.pop('train_unet',True),train_config=options)


def test_full_resume_missing_summary_and_saved_base_lora_boundaries():
    from iris_3b_rewiring_test import fixture
    model,_,_=fixture()
    owner=SimpleNamespace(config=dict(training_method='full_finetune',dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=3,dit_partition_global_tokens=2),train_unet=True,weight_dtype=torch.float32)
    with pytest.raises(ValueError,match='missing global summary'):
        configure_training(owner,model,resuming=True)
    configure_training(owner,model)
    owner.config['training_method']='lora'
    delta=configure_training(owner,model)
    assert delta is not getattr(model,NAME) and not delta.out.weight.any()
    assert all(not p.requires_grad for p in getattr(model,NAME).parameters())
    owner.config['training_method']='full_finetune';owner.config['dit_partition_global_rank']=4
    with pytest.raises(ValueError,match='dimensions cannot change'):configure_training(owner,model)
    owner.config['dit_partition_global_adapter_enabled']=False
    with pytest.raises(ValueError,match='explicit training enablement'):configure_training(owner,model)


@pytest.mark.parametrize('algorithm,decompose', [('lora',False),('loha',False),('lokr',False),
                                                ('lora',True),('loha',True),('lokr',True)])
def test_summary_full_payload_adapter_families_range_strength_and_atomic_corruption(tmp_path,algorithm,decompose):
    from iris_3b_rewiring_test import fixture
    from iris_3b_hybrid_lora_test import owner
    from core.models.iris_3b.partition_global import install,declaration
    from core.models.iris_3b.lora import generation_adapters
    from core.training.lora_trainer import LoRATrainer
    from safetensors.torch import load_file,save_file
    from safetensors import safe_open
    model,cfg,_=fixture();base=deepcopy(model)
    module=install(model,declaration(model,rank=3,summary_tokens=2))
    trainer=owner(model,cfg,algorithm,decompose)
    LoRATrainer._apply_lora(trainer)
    assert NAME in trainer.lora_layers
    assert not any(name.startswith('lora_unet_iris_partition_global') for name in trainer.lora_layers)
    parameters=[parameter for group in trainer.adapter.arch_param_groups(trainer.lora_layers) for parameter in group['params']]
    assert len({id(value) for value in parameters})==len(parameters)
    optimizer=torch.optim.AdamW(parameters,lr=.001)
    pixels=torch.randn(1,3,16,24);time=torch.tensor([200.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
    for _ in range(2):
        optimizer.zero_grad();model(pixels,time,text,y_mask=mask).x.square().mean().backward();optimizer.step()
    assert module.out.weight.abs().sum()>0
    model.eval();base.eval();expected=model(pixels,time,text,y_mask=mask).x.detach()
    original=base(pixels,time,text,y_mask=mask).x.detach()
    path=tmp_path/'summary.safetensors';trainer.adapter.save_checkpoint(trainer.lora_layers,2,1,path)
    with generation_adapters(base,[dict(path=str(path),strength=1.,step_range=[500,1000])],resolve_path=str) as session:
        assert session.has_step_range
        session.set_step(0,4)
        assert torch.equal(base(pixels,time,text,y_mask=mask).x,original)
        session.set_step(2,4)
        torch.testing.assert_close(base(pixels,time,text,y_mask=mask).x,expected,rtol=1e-5,atol=1e-6)
        session.set_step(5,4)
        assert torch.equal(base(pixels,time,text,y_mask=mask).x,original)
    assert not hasattr(base,'_iris_global_generation')
    tensors=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    normal=tmp_path/'branches.safetensors'
    save_file({key:value for key,value in tensors.items() if not key.startswith(NAME+'.')},str(normal),
              metadata={key:value for key,value in metadata.items() if key!=METADATA_KEY})
    for strength,copies in [(0.,1),(.5,1),(-.5,1),(1.,2)]:
        reference=deepcopy(base)
        summary=install(reference,declaration(reference,rank=3,summary_tokens=2))
        summary.load_state_dict(module.state_dict())
        summary.out.weight.data.mul_(strength*copies)
        with generation_adapters(reference,[dict(path=str(normal),strength=strength*copies)],resolve_path=str):
            oracle=reference(pixels,time,text,y_mask=mask).x.detach()
        with generation_adapters(base,[dict(path=str(path),strength=strength)]*copies,resolve_path=str):
            torch.testing.assert_close(base(pixels,time,text,y_mask=mask).x,oracle,rtol=1e-5,atol=1e-6)
        assert torch.equal(base(pixels,time,text,y_mask=mask).x,original)
    restored=deepcopy(base);install(restored,declaration(restored,rank=3,summary_tokens=2))
    candidate=owner(restored,cfg,algorithm,decompose);LoRATrainer._apply_lora(candidate)
    assert LoRATrainer.load_checkpoint(candidate,str(path))==2
    torch.testing.assert_close(restored(pixels,time,text,y_mask=mask).x,expected,rtol=1e-5,atol=1e-6)
    for damage in ('undeclared','missing','nonfinite','extra','geometry'):
        values={key:value.clone() for key,value in tensors.items()};meta=dict(metadata)
        key=NAME+'.out.weight'
        if damage=='undeclared':del meta[METADATA_KEY]
        elif damage=='missing':del values[key]
        elif damage=='nonfinite':values[key][0,0]=float('nan')
        elif damage=='extra':values[NAME+'.extra']=torch.zeros(1)
        else:
            import json
            declaration_value=json.loads(meta[METADATA_KEY]);declaration_value['rank']=4
            meta[METADATA_KEY]=json.dumps(declaration_value)
        broken=tmp_path/(damage+'.safetensors');save_file(values,str(broken),metadata=meta)
        snapshots=deepcopy(restored.state_dict())
        with pytest.raises(ValueError):LoRATrainer.load_checkpoint(candidate,str(broken))
        assert all(torch.equal(value,restored.state_dict()[key]) for key,value in snapshots.items())
        with pytest.raises(ValueError):
            with generation_adapters(base,[dict(path=str(path),strength=1.),dict(path=str(broken),strength=1.)],resolve_path=str):pass
        assert not hasattr(base,'_iris_global_generation')
        assert torch.equal(base(pixels,time,text,y_mask=mask).x,original)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_summary_full_frame_threshold_fallback_updates_and_resumes(tmp_path,monkeypatch,method):
    actual_run(tmp_path,monkeypatch,method,'native',2,global_options=dict(
        dit_partition_training_enabled=True,dit_partition_mode='token_threshold',
        dit_partition_full_frame_max_tokens=10000,dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=3,dit_partition_global_tokens=2))


@pytest.mark.parametrize('corrupt',[False,True])
def test_loading_generation_summary_payload_preserves_rng(corrupt):
    import json
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.partition_global import create,declaration,generation_entries
    model,_,_=fixture()
    module=create(model,declaration(model,rank=3,summary_tokens=2))
    values={NAME+'.'+key:value.clone() for key,value in module.state_dict().items()}
    if corrupt:values[NAME+'.out.weight'][0,0]=float('nan')
    file=SimpleNamespace(apply_to_unet=True,tensors=values,metadata={METADATA_KEY:json.dumps(module.metadata())})
    before=torch.random.get_rng_state().clone()
    if corrupt:
        with pytest.raises(ValueError):generation_entries(model,[file])
    else:
        entries=generation_entries(model,[file])
        assert all(torch.equal(value,entries[0]['module'].state_dict()[key]) for key,value in module.state_dict().items())
    assert torch.equal(before,torch.random.get_rng_state())
    assert not hasattr(model,'_iris_global_generation')


@pytest.mark.parametrize('checkpoint',[False,True])
def test_summary_actual_cpu_aot_graphs_preserve_gradients(monkeypatch,checkpoint):
    import iris_3b_rewiring_test as native
    from iris_3b_partition_global_test import attach
    from iris_3b_compile_test import test_real_aot_forward_backward_graphs_preserve_native_gradients as compile_oracle
    original=native.fixture
    def with_summary():
        model,cfg,spec=original();attach(model)
        return model,cfg,spec
    monkeypatch.setattr(native,'fixture',with_summary)
    compile_oracle(monkeypatch,False,checkpoint)


@pytest.mark.parametrize('case',['disabled','lora','rank','valid'])
@pytest.mark.parametrize('sharded',[False,True])
def test_saved_summary_header_api_and_raw_preflight_without_weights(tmp_path,monkeypatch,case,sharded):
    from pydantic import ValidationError
    from api.routes import TrainingRunCreateRequest
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.partition_global import install,declaration,preflight_configuration
    model,cfg,_=fixture();install(model,declaration(model,rank=3,summary_tokens=2))
    path=save_model(model,cfg,tmp_path/'base.safetensors',**(dict(max_shard_bytes=100000) if sharded else {}))
    def forbidden(*a,**kw):pytest.fail('header preflight loaded weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    monkeypatch.setattr('core.models.iris_3b.loader.load_model',forbidden)
    options=dict(dit_partition_training_enabled=True,dit_partition_global_adapter_enabled=case!='disabled',
                 dit_partition_global_rank=4 if case=='rank' else 3,dit_partition_global_tokens=2)
    method='lora' if case=='lora' else 'full_finetune'
    if case in ('valid','lora'):
        request=TrainingRunCreateRequest(base_model_path=str(path),training_method=method,**options)
        assert request.dit_partition_global_rank==3
        preflight_configuration(path,options,method=method)
    else:
        with pytest.raises(ValidationError,match='Iris'):
            TrainingRunCreateRequest(base_model_path=str(path),training_method=method,**options)
        with pytest.raises(ValueError,match='Iris'):
            preflight_configuration(path,options,method=method)


@pytest.mark.parametrize('summaries',[False,True])
def test_sharded_summary_preflight_and_full_model_restore(tmp_path,monkeypatch,summaries):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model,load_model
    from core.models.iris_3b.partition_global import install,declaration,preflight_configuration
    model,cfg,_=fixture()
    if summaries:
        module=install(model,declaration(model,rank=3,summary_tokens=2))
        torch.nn.init.normal_(module.out.weight,std=.03)
    path=save_model(model,cfg,tmp_path/'sharded.safetensors',max_shard_bytes=100000)
    assert str(path).endswith('.index.json')
    options=dict(dit_partition_training_enabled=True,dit_partition_global_adapter_enabled=summaries,
        dit_partition_global_rank=3,dit_partition_global_tokens=2)
    with monkeypatch.context() as guard:
        def forbidden(*a,**kw):pytest.fail('sharded preflight loaded weights')
        guard.setattr('core.models.common.single_file_format.read_state_dict',forbidden)
        preflight_configuration(path,options,method='full_finetune',resuming=True)
    loaded,_=load_model(path,dtype=torch.float32)
    assert set(model.state_dict())==set(loaded.state_dict())
    assert all(torch.equal(value,loaded.state_dict()[key]) for key,value in model.state_dict().items())
    model.eval();loaded.eval()
    pixels=torch.randn(1,3,16,24);time=torch.tensor([200.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
    torch.testing.assert_close(loaded(pixels,time,text,y_mask=mask).x,model(pixels,time,text,y_mask=mask).x,
        rtol=0,atol=2*torch.finfo(torch.float32).eps)
