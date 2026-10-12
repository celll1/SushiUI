"""Full-frame hybrid mutable rings use conventional host accumulation."""
import importlib
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_fullframe_hybrid_swap_mnt_gas_continuation(tmp_path,monkeypatch,method):
    from iris_3b_partition_swap_test import emulate_cuda_contract
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch)
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full_finetune' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full_finetune' else 'LoRATrainer';original=getattr(module,name)
    owners=[]
    def construct(**kwargs):
        kwargs['blocks_to_swap']=1
        owner=original(**kwargs)
        if (getattr(owner.transformer,'_residual_unet_spec',None) or {}).get('method')=='hybrid_unet_ssdit':
            assert not owner.config.get('dit_partition_training_enabled');owners.append(owner)
        return owner
    monkeypatch.setattr(module,name,construct)
    actual(tmp_path,monkeypatch,method,'hybrid',4,extra_options=dict(
        blocks_to_swap=1,block_swap_h2d_only=False,dit_partition_training_enabled=False))
    assert len(owners)==3 and active
    assert all(c.engine.stats().d2h_bytes>0 and not c.engine.active for c in active)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
def test_fullframe_packed_hybrid_control_continuation(tmp_path,monkeypatch,kind,format):
    from iris_3b_partition_control_swap_continuation_test import test_packed_control_swap_repa_crop_optimizer_rng_continuation as actual
    actual(tmp_path,monkeypatch,format,kind,'hybrid',False,
        extra_options=dict(dit_partition_training_enabled=False))


@pytest.mark.parametrize('optimizer',['adafactor','adamw8bit','adamw8bit_ringbuffer','lion8bit_ringbuffer','lion8bit','paged_adamw','paged_adamw8bit','paged_lion8bit'])
def test_hybrid_swap_refuses_incompatible_optimizer_before_factory(optimizer):
    from types import SimpleNamespace
    from core.training.base_trainer import BaseTrainer
    owner=SimpleNamespace(is_iris_3b=True,config={},blocks_to_swap=1,num_optimizer_groups=0,
        transformer=SimpleNamespace(_residual_unet_spec={'method':'hybrid_unet_ssdit'}),
        _BLOCK_SWAP_UNSUPPORTED_OPTIMIZERS=BaseTrainer._BLOCK_SWAP_UNSUPPORTED_OPTIMIZERS,
        setup_trainable_parameters=lambda:pytest.fail('invalid optimizer reached parameter setup'))
    with pytest.raises(ValueError,match='conventional CPU-capable'):
        BaseTrainer.setup_optimizer(owner,optimizer_type=optimizer)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_fullframe_hybrid_public_request_yaml_edit(tmp_path,method):
    import yaml
    from iris_3b_rewiring_test import fixture
    from iris_3b_partition_hybrid_swap_test import hybrid_configuration
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _apply_dit_checkpoint_contract
    model,cfg,_=fixture();root=save_model(model,cfg,tmp_path/'base.safetensors')
    options=hybrid_configuration(dit_partition_training_enabled=False,training_method=method,optimizer='adamw')
    request=TrainingRunCreateRequest(base_model_path=str(root),total_steps=4,**options)
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    process=yaml.safe_load(generate(request.model_dump(),run_name='fullframe',base_model_path=str(root),output_dir=str(tmp_path)))['config']['process'][0]
    _apply_dit_checkpoint_contract(str(root),process['train'])
    restored=_extract_request_params_from_yaml(process,job=method)
    for key in ('dit_rewiring_spec','blocks_to_swap','num_optimizer_groups','gradient_checkpointing','block_swap_h2d_only','dit_partition_training_enabled','optimizer'):
        assert process['train'][key]==options[key] and restored[key]==options[key]


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_packed_fullframe_hybrid_swap_continuation(tmp_path,monkeypatch,format,method):
    from iris_3b_partition_packed_swap_test import packages,constructors
    from iris_3b_partition_swap_test import emulate_cuda_contract
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    packages(monkeypatch,format)
    active=emulate_cuda_contract(monkeypatch);observed=constructors(monkeypatch,method,format,False)
    actual(tmp_path,monkeypatch,method,'hybrid',4,extra_options=dict(blocks_to_swap=6,
        block_swap_h2d_only=False,dit_partition_training_enabled=False,
        full_finetune_dequantize_int8_base=True,regularization_type='both',
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8))
    assert len(observed)==3 and active and all(c.engine.stats().d2h_bytes>0 for c in active)
