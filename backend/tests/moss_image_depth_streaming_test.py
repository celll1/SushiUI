"""Conventional streaming preserves immutable depth plans and complete updates."""
import pytest
import torch


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_streamed_depth_matches_resident(monkeypatch,kind,profile,dtype):
    from moss_image_host_gradient_swap_test import test_host_master_gradients_and_updates_match_resident
    test_host_master_gradients_and_updates_match_resident(monkeypatch,profile,dtype,1,2,depth_kind=kind)


@pytest.mark.parametrize('kind',['combined','folded'])
@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('method',['full','relora'])
def test_depth_qwen_pending_optimizer_and_generation(tmp_path,monkeypatch,kind,profile,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,profile,True,depth_kind=kind)


@pytest.mark.parametrize('kind',['combined','folded'])
@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
def test_frozen_lora_depth_pending_qwen_ema(tmp_path,monkeypatch,kind,profile):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,'lora',profile,True,True,depth_kind=kind)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('kind',[None,'combined','folded'])
def test_refiner_streaming_pending_qwen_ema_preview_generation(tmp_path,monkeypatch,mode,kind):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    cpu_setup(monkeypatch)
    from core.training.full_parameter_trainer import FullParameterTrainer
    original=FullParameterTrainer.__init__;conductors=[]
    def initialize(self,**kwargs):
        kwargs['blocks_to_swap']=3
        original(self,**kwargs)
        assert self.layer_offload_conductor.cpu_gradient_masters
        conductors.append(self.layer_offload_conductor)
    monkeypatch.setattr(FullParameterTrainer,'__init__',initialize)
    settings=dict(blocks_to_swap=3,block_swap_h2d_only=False,block_swap_ring_size=1,gradient_checkpointing=True,optimizer='adamw')
    if kind:
        from moss_image_partition_depth_test import options
        settings.update(options(kind),repa_enable=False)
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,mode,extra=settings)
    assert len(conductors)==3 and all(not c.engine.active for c in conductors)


@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
@pytest.mark.parametrize('kind',['combined','folded'])
def test_public_depth_streaming_create_edit_yaml(tmp_path,monkeypatch,method,kind):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_depth_test import options
    root=tmp_path/'source';root.mkdir();source(root,'gated')
    config=dict(options(kind),repa_enable=False,blocks_to_swap=1,block_swap_h2d_only=method=='lora',optimizer='adamw',
        gradient_checkpointing=True,dit_partition_training_enabled=True,full_finetune_dequantize_int8_base=method!='lora')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=config)


@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_streamed_refiner_all_gradients_match_independent_tiles(monkeypatch,profile,mode,dtype):
    from ming_image_01_block_offload_test import cpu_transfers
    from core.models.moss_image.partition_offload import HostGradientConductor
    import moss_image_partition_refiner_test as shared
    cpu_transfers(monkeypatch);original=shared.factory;conductors=[];calls=[]
    def factory(*args,**kwargs):
        value=original(*args,**kwargs)
        if not calls:
            conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False,ring_size=1)
            value._layer_offload_conductor=conductor
            conductor.register_hooks();conductor.attach_root(value);conductors.append(conductor)
        calls.append(value)
        return value
    monkeypatch.setattr(shared,'factory',factory)
    shared.test_prediction_and_all_gradients_match_full_refiner_after_independent_tiles(profile,True,mode,dtype=dtype)
    assert len(conductors)==1
    for conductor in conductors:
        conductor.finish_backward();assert not conductor.engine.active
        conductor.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
def test_full_frame_depth_streaming_stays_refused(method):
    from moss_image_partition_depth_test import options
    from core.models.moss_image.training_options import preflight_training
    config=dict(options('combined'),repa_enable=False,blocks_to_swap=1,block_swap_h2d_only=method=='lora',
        optimizer='adamw',gradient_checkpointing=True,dit_partition_training_enabled=False,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False)
    with pytest.raises(ValueError,match='conventional partition streaming'):
        preflight_training(config,method=method)


def test_missing_conductor_refuses_before_partition_forward():
    from moss_image_partition_depth_test import options
    from moss_image_unet_partition_test import model
    from moss_image_partition_test import owner
    from core.models.moss_image.training_depth import training_forward
    trainer=owner(model('native'),dict(options('combined'),training_method='full_finetune'))
    trainer.blocks_to_swap=1
    with pytest.raises(ValueError,match='installed conventional partition conductor'):
        with training_forward(trainer):pass
