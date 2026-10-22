"""Iris packed-base adapter function and floating full-training continuation gates."""
from copy import deepcopy
import pytest
import torch
from iris_3b_quantization_test import fixture as model_fixture,assert_aliases,cpu_only
from iris_3b_full_trainer_test import cpu_threads,setup
from iris_3b_training_test import fixture as training_fixture
from core.models.iris_3b.quantization import convert_model,materialize_model
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.lora import generation_adapters
from core.models.iris_3b.training_quantization import packed_contract,pin_dequantized
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
from core.training.arch.iris_3b import Iris3BArchHandler


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_adapter_train_save_generate_resume_function(tmp_path,format,algorithm):
    owner,ctx,positive,_=training_fixture()
    model,cfg=model_fixture();convert_model(model,format)
    base=deepcopy(model)
    owner.transformer=model;owner.iris_3b_config=cfg;owner.adapter_algorithm=algorithm
    owner.output_dtype=torch.float32;owner.log_prefix='[Iris test]'
    adapter=Iris3BLoRAAdapter(owner,4,6,torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    params=[p for group in adapter.arch_param_groups(layers) for p in group['params']]
    optimizer=torch.optim.AdamW(params,lr=.001)
    Iris3BArchHandler().train_step(owner,ctx)[0].backward();optimizer.step()
    path=tmp_path/'adapter.safetensors';adapter.save_checkpoint(layers,2,1,path)
    inputs=(ctx.latents,torch.tensor([100.,400.]),positive.embeddings)
    expected=model(*inputs,y_mask=positive.mask).x.detach()
    flags=[(layer,getattr(layer,'_force_dequant',None)) for layer in base.modules()]
    with generation_adapters(base,[{'path':str(path)}],resolve_path=lambda value:value):
        torch.testing.assert_close(base(*inputs,y_mask=positive.mask).x,expected,rtol=1e-6,atol=1e-7)
    assert all(getattr(layer,'_force_dequant',None)==value for layer,value in flags)
    with pytest.raises(RuntimeError,match='cancelled'):
        with generation_adapters(base,[{'path':str(path)}],resolve_path=lambda value:value):
            raise RuntimeError('cancelled')
    assert all(getattr(layer,'_force_dequant',None)==value for layer,value in flags)
    from core.training.lora_trainer import LoRATrainer
    resumed=deepcopy(owner);resumed.transformer=deepcopy(base)
    resumed.lora_rank=4;resumed.lora_alpha=6;resumed.is_iris_3b=True
    resumed.adapter=Iris3BLoRAAdapter(resumed,4,6,torch.float32)
    resumed.lora_layers={};resumed.adapter.apply_lora_to_unet(resumed.lora_layers)
    assert LoRATrainer.load_checkpoint(resumed,str(path))==2
    for name,layer in layers.items():
        for key,value in layer.branch_tensors().items():
            assert torch.equal(value,resumed.lora_layers[name].branch_tensors()[key])
    resumed.iris_packed_base_training=None
    with pytest.raises(ValueError,match='packed-base function'):LoRATrainer.load_checkpoint(resumed,str(path))
    dense,_=model_fixture()
    with pytest.raises(ValueError,match='saved packed-base function'):
        with generation_adapters(dense,[{'path':str(path)}],resolve_path=lambda value:value):pass


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
def test_full_materialization_optin_real_trainer_and_resume(tmp_path,monkeypatch,format):
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');owner.cleanup()
    model,cfg=model_fixture();convert_model(model,format)
    root=save_model(model,cfg,tmp_path/'packed.safetensors')
    from core.training.full_parameter_trainer import FullParameterTrainer
    options=dict(model_path=str(root),output_dir=str(tmp_path/'full_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native')
    with pytest.raises(NotImplementedError,match='quantized'):FullParameterTrainer(**options)
    config={'full_finetune_dequantize_int8_base':True,'seed':17}
    owner=FullParameterTrainer(**options,train_config=config)
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
    try:
        assert_aliases(owner.transformer)
        assert packed_contract(owner.transformer) is None
        report=owner.transformer._iris_full_initialization
        assert report['formats']['fp8' if format=='fp8_e5m2' else format]>0 and report['lossy_source'] is True
        before=owner.transformer.final_layer.linear.weight.detach().clone()
        run(owner,1)
        assert not torch.equal(before,owner.transformer.final_layer.linear.weight)
        checkpoint=owner.output_dir/'full_run_step_000001.safetensors'
        restored,_=load_model(checkpoint,dtype=torch.float32)
        assert restored._iris_full_initialization==report
        resumed=FullParameterTrainer(**options,resume_from_checkpoint=str(checkpoint))
        try:
            assert resumed.transformer._iris_full_initialization==report
            run(resumed,2)
            assert (resumed.output_dir/'full_run_step_000002.safetensors').is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()
    from api.routes import TrainingRunCreateRequest,_check_qwen_full_finetune_params
    _check_qwen_full_finetune_params(TrainingRunCreateRequest(base_model_path=str(root),
        training_method='full_finetune',full_finetune_dequantize_int8_base=True))


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_shared_trainer_dataset_and_continuation(tmp_path,monkeypatch,format,algorithm):
    initial,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg=model_fixture();convert_model(model,format)
    root=save_model(model,cfg,tmp_path/'packed.safetensors')
    from core.training.lora_trainer import LoRATrainer
    options=dict(model_path=str(root),output_dir=str(tmp_path/'lora_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native',lora_rank=4,lora_alpha=6,adapter_algorithm=algorithm,
        train_config={'seed':17,'text_encoding_mode':'pre_encoded_cache'})
    owner=LoRATrainer(**options)
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
    try:
        before={name:{key:value.detach().clone() for key,value in layer.branch_tensors().items()}
                for name,layer in owner.lora_layers.items()}
        assert owner.iris_packed_base_training['formats']['fp8' if format=='fp8_e5m2' else format]>0
        run(owner,1)
        path=owner.output_dir/'lora_run_step_000001.safetensors'
        assert path.is_file()
        assert any(not torch.equal(value,before[name][key]) for name,layer in owner.lora_layers.items()
                   for key,value in layer.branch_tensors().items())
        resumed=LoRATrainer(**(options|{'resume_from_checkpoint':str(path)}))
        try:
            assert resumed.iris_packed_base_training==owner.iris_packed_base_training
            for name,layer in owner.lora_layers.items():
                for key,value in layer.branch_tensors().items():
                    assert torch.equal(value,resumed.lora_layers[name].branch_tensors()[key])
            run(resumed,2)
            assert (resumed.output_dir/'lora_run_step_000002.safetensors').is_file()
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_packed_dora_refuses_before_tree_mutation(format,algorithm):
    owner,_,_,_=training_fixture()
    model,cfg=model_fixture();convert_model(model,format)
    owner.transformer=model;owner.iris_3b_config=cfg;owner.weight_decompose=True;owner.adapter_algorithm=algorithm
    before={name:module for name,module in model.named_modules()}
    flags=[(module,getattr(module,'_force_dequant',None)) for module in model.modules()]
    with pytest.raises(ValueError,match='DoRA'):
        Iris3BLoRAAdapter(owner,4,6,torch.float32).apply_lora_to_unet({})
    assert all(dict(model.named_modules())[name] is module for name,module in before.items())
    assert all(getattr(module,'_force_dequant',None)==value for module,value in flags)


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
def test_materialized_native_forward_and_input_gradient(format):
    model,_=model_fixture();convert_model(model,format);pin_dequantized(model)
    dense=deepcopy(model);report=materialize_model(dense,torch.float32)
    assert_aliases(dense)
    assert report['formats']['fp8' if format=='fp8_e5m2' else format]>0 and packed_contract(dense) is None
    source=torch.randn(1,3,8,12)
    time=torch.tensor([100.]);text=torch.randn(1,4,2,32)
    mask=torch.ones(1,4,dtype=torch.bool)
    packed_input=source.clone().requires_grad_();dense_input=source.clone().requires_grad_()
    packed_output=model(packed_input,time,text,y_mask=mask).x
    dense_output=dense(dense_input,time,text,y_mask=mask).x
    torch.testing.assert_close(dense_output,packed_output,rtol=1e-6,atol=1e-7)
    packed_output.square().mean().backward();dense_output.square().mean().backward()
    torch.testing.assert_close(dense_input.grad,packed_input.grad,rtol=1e-5,atol=1e-7)
