"""Native Iris token routing with mutable base and Control transfer ownership."""
import pytest
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_memory_test import test_native_main_pixel_shared_core_updates_match_resident_with_transfer_replay as base_oracle
from iris_3b_control_memory_test import (
    test_control_separate_transfer_ownership_matches_resident as control_oracle,
    test_public_control_swap_constructor_update_sample_and_resume as control_lifecycle)


@pytest.mark.parametrize('algorithm,format',[('full',None),('lora',None),('lora','int8_convrot')])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('span',[(0,2),(1,3)])
def test_routed_full_adapter_transfer_updates(algorithm,format,ring,span):
    base_oracle(False,ring,algorithm,format,routing=dict(drop_ratio=.5,start_block=span[0],end_block=span[1]))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('span',[(0,2),(1,3)])
def test_routed_control_all_gradients_and_transfer_updates(kind,format,ring,span):
    control_oracle(kind,'native',format,ring,routing=dict(drop_ratio=.5,start_block=span[0],end_block=span[1]))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('groups',[False,True])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
def test_routed_public_control_transfer_sample_save_resume(tmp_path,monkeypatch,kind,groups,format):
    control_lifecycle(tmp_path,monkeypatch,kind,groups,format,
        routing=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2))


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('optimizer',['adafactor','adamw_groups'])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
def test_routed_public_full_adapter_transfer_and_optimizer_restore(tmp_path,monkeypatch,method,optimizer,format):
    from iris_3b_memory_test import test_real_shared_trainer_fused_optimizer_checkpoint_and_resume as lifecycle
    lifecycle(tmp_path,monkeypatch,method,False,optimizer,format,
        routing=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=1,tread_end_block=3))


@pytest.mark.parametrize('method,kind',[('full_finetune',None),('lora',None),('controlnet','standard'),('controlnet','lllite')])
def test_public_routed_swap_request_yaml_edit(tmp_path,monkeypatch,method,kind,policy=None):
    import yaml
    from iris_3b_full_trainer_test import setup
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    values=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2,
        blocks_to_swap=2,num_optimizer_groups=3,gradient_checkpointing=True)
    values.update(policy or {})
    if kind:
        from iris_3b_control_runner_test import prepare
        process,train,_=prepare(root,tmp_path/'out','outpaint','cpu_prefetch',control_type=kind,**values)
    else:
        request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=1,**values)
        generator=TrainingConfigGenerator()
        generate=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
        document=yaml.safe_load(generate(request.model_dump(),run_name='routed',base_model_path=str(root),
            output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
        _prepare_training_process_config(document,str(root));process=document['config']['process'][0];train=process['train']
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in values.items():assert train[key]==restored[key]==value,key


@pytest.mark.parametrize('method',['full','lora','controlnet'])
def test_routed_swap_still_requires_cuda_before_component_load(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b import loader
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    def fail(*a,**k):pytest.fail('loaded weights before invalid CPU swap rejection')
    monkeypatch.setattr(loader,'load_components',fail)
    values=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2,gradient_checkpointing=True)
    with pytest.raises(ValueError,match='requires CUDA'):
        if method=='controlnet':make(root,tmp_path/'fail',blocks_to_swap=1,train_config=values)
        else:
            cls=FullParameterTrainer if method=='full' else LoRATrainer
            cls(model_path=str(root),output_dir=str(tmp_path/'fail'),device='cpu',blocks_to_swap=1,
                weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=values)


@pytest.mark.parametrize('mode',['configure','inherit'])
def test_hybrid_swap_guard_uses_effective_constructor_count(mode):
    import torch
    from types import SimpleNamespace
    from iris_3b_control_network_test import models
    from core.models.iris_3b.training_memory import validate_configuration
    model=models('hybrid',True)
    config=dict(dit_rewiring_mode=mode,dit_rewiring_spec=model._residual_unet_spec)
    owner=SimpleNamespace(config=config,device='cuda',blocks_to_swap=2,gradient_checkpointing=True)
    assert 'blocks_to_swap' not in config
    with pytest.raises(ValueError,match='Hybrid U-Net training Block Swap'):
        validate_configuration(owner,model.cfg)
    assert 'blocks_to_swap' not in config
    assert all(p.device.type=='cpu' for p in model.parameters())
    assert not torch.cuda.is_initialized()
