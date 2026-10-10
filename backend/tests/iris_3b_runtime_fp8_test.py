"""Iris runtime FP8 conversion owns a usable generation base and resume contract."""
from copy import deepcopy
import pytest
import torch
import yaml
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
def test_runtime_fp8_actual_update_generation_and_resume(tmp_path,monkeypatch,fp8,algorithm,checkpointing,profile):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b.loader import load_model
    from core.models.iris_3b.training_quantization import packed_contract
    from core.models.iris_3b.lora import generation_adapters
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    first,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    topology={}
    if profile!='native':
        from iris_3b_rewiring_test import fixture
        from core.models.iris_3b.loader import save_model
        from core.models.iris_3b.residual_unet import restore_topology,stream_widths
        from core.rewiring.hybrid_spec import default_hybrid_spec
        model,cfg,spec=fixture()
        if profile=='residual':restore_topology(model,spec)
        else:topology=dict(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)))
        root=save_model(model,cfg,tmp_path/'profile.safetensors')
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method='lora',total_steps=2,
        fp8_base_dtype=fp8,adapter_algorithm=algorithm,gradient_checkpointing=checkpointing)
    train=yaml.safe_load(TrainingConfigGenerator.generate_lora_config(request.model_dump(),
        run_name='fp8',base_model_path=str(root),output_dir=str(tmp_path)))['config']['process'][0]['train']
    assert train['fp8_base_dtype']==fp8
    args=dict(model_path=str(root),output_dir=str(tmp_path/'fp8'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',lora_rank=4,lora_alpha=4,
        train_config=dict(seed=17,text_encoding_mode='pre_encoded_cache',gradient_checkpointing=checkpointing,
            fp8_base_dtype=train['fp8_base_dtype'],adapter_algorithm=algorithm,**topology))
    owner=LoRATrainer(**args)
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,optimizer_type='adamw',
            save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
            multi_noise_timesteps=2,gradient_accumulation_steps=2)
    try:
        target=torch.float8_e4m3fn if fp8=='fp8_e4m3fn' else torch.float8_e5m2
        layers=[m for m in owner.transformer.modules() if isinstance(m,Fp8Linear)]
        assert layers and all(m.weight.dtype==target and not m._allow_scaled_mm for m in layers)
        contract=packed_contract(owner.transformer)
        assert contract['formats']['fp8']==len(layers)
        if fp8=='fp8_e5m2':assert contract['fp8_storage_dtypes']==['float8_e5m2']
        else:assert 'fp8_storage_dtypes' not in contract
        base,_=load_model(owner.iris_runtime_fp8_base_path,dtype=torch.float32)
        assert packed_contract(base)==contract
        initial=deepcopy(owner.transformer.state_dict());frozen=[m.weight.view(torch.uint8).clone() for m in layers]
        run(owner,2)
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in initial.items() if value.dtype!=target)
        assert all(torch.equal(value,m.weight.view(torch.uint8)) for value,m in zip(frozen,layers))
        path=next(owner.output_dir.glob('*step_000002.safetensors'))
        image=torch.randn(1,3,32,32);time=torch.tensor([400.]);text=owner.iris_3b_encoder.encode(['red fox'])
        owner.transformer.eval();base.eval()
        with torch.no_grad():
            expected=owner.transformer(image,time,text.embeddings,y_mask=text.mask).x
            with generation_adapters(base,[{'path':str(path)}],resolve_path=lambda value:value):
                actual=base(image,time,text.embeddings,y_mask=text.mask).x
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        if profile=='native' and algorithm=='lora' and not checkpointing:
            opposite='fp8_e5m2' if fp8=='fp8_e4m3fn' else 'fp8_e4m3fn'
            from core.models.iris_3b.quantization import convert_model,materialize_model
            wrong=deepcopy(base);materialize_model(wrong,torch.float32)
            convert_model(wrong,'fp8_e5m2' if opposite=='fp8_e5m2' else 'fp8')
            with pytest.raises(ValueError,match='saved packed-base function'):
                with generation_adapters(wrong,[{'path':str(path)}],resolve_path=lambda value:value):pass
            bad=dict(args,train_config=dict(args['train_config'],fp8_base_dtype=opposite),resume_from_checkpoint=str(path))
            with pytest.raises(ValueError,match='resume packed-base function'):LoRATrainer(**bad)
            assert not (owner.output_dir/f'iris_{opposite}_base.safetensors').exists()
        owner.cleanup()
        resumed=LoRATrainer(**dict(args,resume_from_checkpoint=str(path)))
        try:
            assert packed_contract(resumed.transformer)==contract
            loaded=[];original=resumed.load_optimizer_state
            def restore(*a,**kw):
                result=original(*a,**kw);loaded.append(result);return result
            monkeypatch.setattr(resumed,'load_optimizer_state',restore)
            run(resumed,4);assert loaded==[True]
            assert list(resumed.output_dir.glob('*step_000004.safetensors'))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
def test_full_ignores_requested_fp8_and_keeps_native_updates(tmp_path,monkeypatch,capsys,fp8):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.iris_3b.training_quantization import packed_contract
    first,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    owner=FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/'full'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',train_config=dict(seed=17,fp8_base_dtype=fp8))
    try:
        assert packed_contract(owner.transformer) is None
        assert 'fp8_base_dtype is unused' in capsys.readouterr().out
        before=deepcopy(owner.transformer.state_dict())
        owner.train([data],num_epochs=1,total_steps=2,batch_size=1,multi_noise_timesteps=2,
            save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
        assert not list(owner.output_dir.glob('iris_fp8*base.safetensors'))
    finally:owner.cleanup()


@pytest.mark.parametrize('value',['unknown','float8_e4m3fn',False,1,[]])
def test_bad_fp8_option_refuses_before_weights(package,tmp_path,monkeypatch,value):
    from core.training.lora_trainer import LoRATrainer
    def forbidden(*a,**kw):pytest.fail('bad FP8 choice reached weights')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',forbidden)
    with pytest.raises(ValueError,match='Iris fp8_base_dtype'):
        LoRATrainer(model_path=str(package),output_dir=str(tmp_path/'invalid'),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',mixed_precision=False,train_config={'fp8_base_dtype':value})



@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_e5_small_row_scales_survive_half_compute_and_reload(tmp_path,dtype):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.loader import save_model,load_model
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    model,cfg=fixture()
    with torch.no_grad():
        model.modulation_cores['adaln_img'].weight.fill_(.001)
        model.modulation_cores['adaln_img'].bias.zero_()
    convert_model(model,'fp8_e5m2')
    path=save_model(model,cfg,tmp_path/'small.safetensors')
    restored,_=load_model(path,dtype=dtype)
    layer=restored.modulation_cores['adaln_img'];assert isinstance(layer,Fp8Linear)
    assert torch.count_nonzero(layer.weight_scale.to(torch.float16))==0
    source=torch.ones(2,layer.in_features,dtype=dtype,requires_grad=True)
    output=layer(source)
    assert torch.isfinite(output).all() and torch.count_nonzero(output)==output.numel()
    expected=torch.full_like(output,.001*layer.in_features)
    torch.testing.assert_close(output,expected,rtol=.01,atol=1e-5)
    output.float().mean().backward()
    assert torch.isfinite(source.grad).all() and torch.count_nonzero(source.grad)==source.numel()



@pytest.mark.parametrize('source',['fp8','fp8_e5m2','int8'])
@pytest.mark.parametrize('selected',['fp8_e4m3fn','fp8_e5m2'])
def test_existing_packed_base_must_match_requested_fp8(tmp_path,monkeypatch,source,selected):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.relora_artifacts import file_digest
    from core.training.lora_trainer import LoRATrainer
    initial,_,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg=fixture();convert_model(model,source)
    root=save_model(model,cfg,tmp_path/'packed.safetensors');before=file_digest(root)
    matches=(source=='fp8' and selected=='fp8_e4m3fn') or (source=='fp8_e5m2' and selected=='fp8_e5m2')
    args=dict(model_path=str(root),output_dir=str(tmp_path/'selected'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',train_config={'fp8_base_dtype':selected})
    if matches:
        owner=LoRATrainer(**args)
        try:assert owner.iris_runtime_fp8_base_path==str(root)
        finally:owner.cleanup()
    else:
        with pytest.raises(ValueError,match='conflicts with the existing packed base'):LoRATrainer(**args)
    assert file_digest(root)==before
    assert not list((tmp_path/'selected').glob('iris_fp8*base.safetensors'))


@pytest.mark.parametrize('fp8',['fp8_e4m3fn','fp8_e5m2'])
def test_different_existing_conversion_output_is_not_overwritten(tmp_path,monkeypatch,fp8):
    from core.training.lora_trainer import LoRATrainer
    from core.models.common.single_file_format import read_metadata
    from core.models.iris_3b.relora_artifacts import file_digest
    from safetensors.torch import load_file,save_file
    first,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');first.cleanup()
    args=dict(model_path=str(root),output_dir=str(tmp_path/'existing'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',train_config={'fp8_base_dtype':fp8})
    owner=LoRATrainer(**args);path=owner.iris_runtime_fp8_base_path;owner.cleanup()
    values=load_file(path);key=next(k for k in values if k.endswith('.weight_scale'))
    values[key]=values[key]*1.01;save_file(values,path,metadata=read_metadata(path));digest=file_digest(path)
    with pytest.raises(ValueError,match='already exists with different weights'):LoRATrainer(**args)
    assert file_digest(path)==digest
    assert not list((tmp_path/'existing').glob('*.tmp'))


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_e5_materialization_preserves_small_scales(dtype):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model,materialize_model
    model,_=fixture()
    with torch.no_grad():
        model.modulation_cores['adaln_img'].weight.fill_(.001)
        model.modulation_cores['adaln_img'].bias.zero_()
    convert_model(model,'fp8_e5m2')
    materialize_model(model,dtype)
    layer=model.modulation_cores['adaln_img']
    assert isinstance(layer,torch.nn.Linear)
    torch.testing.assert_close(layer.weight,torch.full_like(layer.weight,.001),rtol=.01,atol=1e-5)
    source=torch.ones(2,layer.in_features,dtype=dtype,requires_grad=True)
    layer(source).float().mean().backward()
    assert torch.isfinite(source.grad).all() and torch.count_nonzero(source.grad)==source.numel()
