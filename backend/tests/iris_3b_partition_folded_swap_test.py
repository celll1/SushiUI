"""Folded region gradients and continuation through actual mutable CPU rings."""
import importlib
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_memory_test import cpu_conductor
from iris_3b_partition_swap_test import emulate_cuda_contract
from iris_3b_partition_blockskip_test import four_block_fixture
from core.models.iris_3b.training_memory import block_layers


def attach(monkeypatch,module,ring):
    four_block_fixture(monkeypatch,module)
    original=module.fixture;active=[]
    def fixture():
        owner,*rest=original()
        def resolve():
            if not active:
                roots=[owner.transformer]
                branch=getattr(getattr(owner,'controlnet',None),'branch',None)
                if branch is not None:
                    owner.controlnet.enable_gradient_checkpointing();roots.append(branch)
                from core.models.iris_3b.checkpointing import configure
                for model in roots:
                    conductor=cpu_conductor(block_layers(model),ring)
                    conductor.register_hooks();model._layer_offload_conductor=conductor
                    configure(model,dict(blocks_to_swap=conductor.blocks_to_swap,
                        dit_gradient_checkpointing_blocks=getattr(model,"_training_gradient_checkpointing_blocks",None)))
                    model.activation_checkpointing='full';model._iris_control_checkpoint_replay=True
                    active.append(conductor)
            return active
        owner._layer_offload_conductors=resolve
        return (owner,*rest)
    monkeypatch.setattr(module,'fixture',fixture)
    return active


def clean(active):
    assert active
    for conductor in active:
        assert not conductor.engine.active and not conductor._backward_seen and not conductor.engine.key_slot
        assert conductor.engine.stats().acquire_misses>0


@pytest.mark.parametrize('front,back',[(1,0),(0,1),(1,1),(0,0)])
@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('ring',[1,2])
def test_full_folded_swap_all_gradients_and_auxiliary(monkeypatch,front,back,count,ring):
    import iris_3b_partition_training_test as cases
    from iris_3b_partition_crop_loss_test import settings,crop_oracle
    active=attach(monkeypatch,cases,ring)
    try:
        cases.test_core_weighted_loss_all_parameter_and_bridge_gradients(count,2,.35,monkeypatch,
            skip_kwargs=dict(blockskip_config=dict(blockskip_enable=True,blockskip_front=front,blockskip_back=back)),
            regularization_options=dict(regularization_type='both'),crop_options=settings('mse',8),crop_oracle=crop_oracle)
        clean(active)
        assert all(conductor.engine.stats().d2h_bytes>0 for conductor in active)
    finally:
        for conductor in active:conductor.cleanup()


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('front,back',[(1,0),(0,1),(1,1),(0,0)])
@pytest.mark.parametrize('ring',[1,2])
def test_control_folded_swap_condition_branch_crop_regularization_seam(monkeypatch,kind,front,back,ring):
    import iris_3b_control_partition_test as cases
    from iris_3b_partition_crop_loss_test import settings,crop_oracle
    active=attach(monkeypatch,cases,ring)
    try:
        cases.test_control_region_gradients_match_independent_stitched_objective(kind,4,True,True,.3,
            skip_kwargs=dict(blockskip_config=dict(blockskip_enable=True,blockskip_front=front,blockskip_back=back)),
            regularization_options=dict(regularization_type='both'),crop_options=settings('mse',8),crop_oracle=crop_oracle)
        clean(active);assert len(active)==(2 if kind=='standard' else 1)
    finally:
        for conductor in active:conductor.cleanup()


def actual_constructor(monkeypatch,method):
    module=importlib.import_module('core.training.full_parameter_trainer' if method in ('full','full_finetune') else 'core.training.lora_trainer')
    name='FullParameterTrainer' if method in ('full','full_finetune') else 'LoRATrainer';original=getattr(module,name)
    def construct(**kwargs):
        if kwargs.get('train_config',{}).get('dit_partition_training_enabled'):kwargs['blocks_to_swap']=1
        return original(**kwargs)
    monkeypatch.setattr(module,name,construct)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('front,back',[(1,0),(0,1)])
@pytest.mark.parametrize('fallback',[False,True])
def test_actual_folded_mnt_gas_save_resume_equivalence(tmp_path,monkeypatch,method,front,back,fallback):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch);actual_constructor(monkeypatch,method)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,blockskip_enable=True,blockskip_front=front,blockskip_back=back)
    if fallback:options.update(dit_partition_mode='token_threshold',dit_partition_full_frame_max_tokens=1000000)
    actual(tmp_path,monkeypatch,method,'native',4,extra_options=options)
    assert active and all(conductor.engine.stats().d2h_bytes>0 for conductor in active)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_folded_summary_regularization_crop_swap(tmp_path,monkeypatch,method):
    from iris_3b_partition_training_test import test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch);actual_constructor(monkeypatch,method)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,blockskip_enable=True,blockskip_front=1,blockskip_back=0,
        regularization_type='both',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
        crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
    actual(tmp_path,monkeypatch,method,'native',4,global_options=dict(dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=3,dit_partition_global_tokens=2),extra_options=options)
    assert active and all(conductor.engine.stats().d2h_bytes>0 for conductor in active)


@pytest.mark.parametrize('method',['full','lora'])
def test_actual_folded_repa_projector_latest_swap(tmp_path,monkeypatch,method):
    from iris_3b_repa_test import test_shared_train_projector_group_sidecar_and_optimizer_resume as actual
    active=emulate_cuda_contract(monkeypatch);actual_constructor(monkeypatch,method)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=4,dit_partition_halo_tokens=2,
        regularization_type='both',snr_penalty_mode='abs',energy_penalty_mode='abs',
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
        crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='',
        blockskip_enable=True,blockskip_front=1,blockskip_back=0,dit_rewiring_mode='inherit',dit_rewiring_spec=None)
    actual(tmp_path,monkeypatch,method,False,3,'latest',partition_options=options)
    assert active and all(conductor.engine.stats().d2h_bytes>0 for conductor in active)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_public_folded_control_repa_mnt_gas_save_optimizer_resume(tmp_path,monkeypatch,kind):
    from iris_3b_control_runner_test import prepare
    from iris_3b_partition_swap_test import test_actual_public_control_adamw_region_optimizer_continuation as actual
    def folded(*args,**kwargs):
        return prepare(*args,**dict(kwargs,blockskip_enable=True,blockskip_front=1,blockskip_back=0,repa_align_depth=1))
    monkeypatch.setattr('iris_3b_control_runner_test.prepare',folded)
    actual(tmp_path,monkeypatch,kind,'native')


@pytest.mark.parametrize('legacy',[False,True])
def test_folded_swap_requires_enabled_region_flag(legacy):
    from core.models.iris_3b.blockskip import validate
    key='qwen_partition_training_enabled' if legacy else 'dit_partition_training_enabled'
    options=dict(blockskip_enable=True,blockskip_front=1,blockskip_back=1,blocks_to_swap=1)
    with pytest.raises(ValueError,match='requires region training'):validate(options,4)
    assert validate(options|{key:True},4)==(1,1)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_full_lora_folded_swap_roundtrip(tmp_path,monkeypatch,method,source):
    from iris_3b_partition_training_test import test_public_api_yaml_runner_contract_and_restore as actual
    actual(tmp_path,monkeypatch,method,source,stochastic_options=dict(blockskip_enable=True,
        blockskip_front=1,blockskip_back=0,blocks_to_swap=1,block_swap_h2d_only=False))


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('architecture',['anima','sdxl'])
def test_shared_folded_swap_exception_does_not_open_foreign_models(tmp_path,monkeypatch,method,architecture):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    donor,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');donor.cleanup()
    monkeypatch.setattr('core.model_loader.ModelLoader.detect_model_type',lambda *a,**kw:architecture)
    def forbidden(*a,**kw):pytest.fail('foreign folded swap reached model weights')
    monkeypatch.setattr('core.training.base_trainer.BaseTrainer._load_model_components',forbidden)
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    with pytest.raises(ValueError,match='requires blocks_to_swap=0'):
        cls(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',blocks_to_swap=1,
            train_config=dict(dit_partition_training_enabled=True,blockskip_enable=True,blockskip_front=1,blockskip_back=0))


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_public_folded_swap_explicit_alias_conflict_stays_refused(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from api.routes import TrainingRunCreateRequest
    donor,_,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');donor.cleanup()
    with pytest.raises(ValueError,match='conflicts'):
        TrainingRunCreateRequest(base_model_path=str(root),training_method=method,
            blockskip_enable=True,blockskip_front=1,blockskip_back=0,blocks_to_swap=1,
            dit_partition_training_enabled=False,qwen_partition_training_enabled=True)
