"""Hybrid Iris region gradients and continuation through mutable CPU rings."""
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('auxiliary',[False,True])
def test_hybrid_streamed_main_pixel_spatial_and_projector_gradients(monkeypatch,ring,auxiliary):
    from iris_3b_partition_swap_test import attach_region_conductors
    import iris_3b_partition_repa_test as cases
    owners,active=attach_region_conductors(monkeypatch,ring)
    try:
        cases.test_full_teacher_core_loss_and_all_gradients('hybrid',4,3,auxiliary,True)
        assert active and all(not c.engine.active and not c._backward_seen and not c.engine.key_slot for c in active)
    finally:
        for conductor in active:conductor.cleanup()


@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('kind',['standard','lllite'])
def test_hybrid_streamed_control_spatial_condition_and_projector_gradients(monkeypatch,ring,kind):
    from iris_3b_partition_swap_test import attach_region_conductors
    import iris_3b_partition_repa_test as cases
    owners,active=attach_region_conductors(monkeypatch,ring)
    try:
        cases.test_control_teacher_core_and_branch_gradients(kind,'hybrid',True,True)
        assert len(active)==(2 if kind=='standard' else 1)
        assert all(not c.engine.active and not c._backward_seen and not c.engine.key_slot for c in active)
    finally:
        for conductor in active:conductor.cleanup()


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('fallback',[False,True])
def test_actual_hybrid_swap_mnt_gas_resume(tmp_path,monkeypatch,method,fallback):
    from iris_3b_partition_swap_test import test_actual_swap_mnt_gas_resume_matches_uninterrupted
    test_actual_swap_mnt_gas_resume_matches_uninterrupted(tmp_path,monkeypatch,method,'hybrid',fallback)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_actual_public_hybrid_control_region_optimizer_projector_resume(tmp_path,monkeypatch,kind):
    from iris_3b_partition_swap_test import test_actual_public_control_adamw_region_optimizer_continuation
    test_actual_public_control_adamw_region_optimizer_continuation(tmp_path,monkeypatch,kind,'hybrid')


@pytest.mark.parametrize('method',['full','lora'])
def test_actual_hybrid_full_lora_auxiliary_projector_resume(tmp_path,monkeypatch,method):
    import importlib
    from iris_3b_partition_swap_test import emulate_cuda_contract
    from iris_3b_repa_test import test_shared_train_projector_group_sidecar_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch)
    module=importlib.import_module('core.training.full_parameter_trainer' if method=='full' else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method=='full' else 'LoRATrainer';original=getattr(module,name)
    def construct(**kwargs):
        if kwargs.get('train_config',{}).get('dit_partition_training_enabled'):kwargs['blocks_to_swap']=1
        return original(**kwargs)
    monkeypatch.setattr(module,name,construct)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=4,dit_partition_halo_tokens=2,
        regularization_type='both',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
        crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8)
    actual(tmp_path,monkeypatch,method,True,3,'latest',partition_options=options)
    assert active and all(c.engine.stats().d2h_bytes>0 for c in active)


def hybrid_configuration(**changes):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    _,cfg,spec=fixture()
    result=dict(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)),
        dit_partition_training_enabled=True,blocks_to_swap=1,num_optimizer_groups=0,gradient_checkpointing=True,
        block_swap_h2d_only=False,training_method='full_finetune')
    result.update(changes)
    return result


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_hybrid_swap_public_request_yaml_restoration(tmp_path,method,source):
    import yaml
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _apply_dit_checkpoint_contract
    model,cfg,_=fixture();root=save_model(model,cfg,tmp_path/'base.safetensors')
    options=hybrid_configuration(training_method=method);enabled=options.pop('dit_partition_training_enabled')
    options['dit_partition_training_enabled' if source=='canonical' else 'qwen_partition_training_enabled']=enabled
    request=TrainingRunCreateRequest(base_model_path=str(root),total_steps=4,**options)
    generate=getattr(TrainingConfigGenerator,'generate_'+method+'_config')
    process=yaml.safe_load(generate(request.model_dump(),run_name='hybrid',base_model_path=str(root),output_dir=str(tmp_path)))['config']['process'][0]
    _apply_dit_checkpoint_contract(str(root),process['train'])
    restored=_extract_request_params_from_yaml(process,job=method)
    for key in ('dit_rewiring_spec','blocks_to_swap','num_optimizer_groups','gradient_checkpointing','block_swap_h2d_only'):
        assert process['train'][key]==options[key] and restored[key]==options[key]
    assert process['train']['dit_partition_training_enabled'] and restored['dit_partition_training_enabled']


@pytest.mark.parametrize('changes,message',[
    ({'dit_partition_training_enabled':False},'requires region training'),
    ({'dit_partition_training_enabled':False,'qwen_partition_training_enabled':True},'conflicts with'),
    ({'num_optimizer_groups':2},'zero optimizer groups'),
    ({'training_method':'relora'},'Full, LoRA and Control'),
])
def test_unsafe_hybrid_swap_request_refuses(changes,message):
    from core.rewiring.training import validate_training_rewiring
    with pytest.raises(ValueError,match=message):validate_training_rewiring(hybrid_configuration(**changes),'iris_3b')


def test_hybrid_encoder_replay_swap_remains_refused():
    from core.rewiring.training import validate_training_rewiring
    options=hybrid_configuration()
    for skip in options['dit_rewiring_spec']['skips']:skip['storage']='recompute'
    with pytest.raises(ValueError,match='encoder replay'):validate_training_rewiring(options,'iris_3b')


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_packed_hybrid_swap_crop_mnt_gas_save_continuation(tmp_path,monkeypatch,format,method):
    from iris_3b_partition_packed_swap_test import test_actual_packed_swap_crop_mnt_gas_save_optimizer_continuation
    test_actual_packed_swap_crop_mnt_gas_save_optimizer_continuation(tmp_path,monkeypatch,format,method,'hybrid',False)


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('kind',['standard','lllite'])
def test_actual_packed_hybrid_control_swap_projector_resume(tmp_path,monkeypatch,format,kind):
    from iris_3b_partition_packed_control_swap_test import test_public_packed_control_region_repa_swap_resume
    test_public_packed_control_region_repa_swap_resume(tmp_path,monkeypatch,format,kind,'hybrid',False)
