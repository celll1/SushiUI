"""Full-canvas conventional transfer with stable gradients and strict continuation."""
from types import SimpleNamespace
import pytest
import torch


@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute','parent_hybrid','anisotropic'])
@pytest.mark.parametrize('kind',[None,'combined','folded'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_full_canvas_all_gradients_and_two_updates(monkeypatch,profile,kind,dtype):
    from moss_image_host_gradient_swap_test import test_host_master_gradients_and_updates_match_resident
    test_host_master_gradients_and_updates_match_resident(monkeypatch,profile,dtype,1,2,depth_kind=kind,full_frame=True)


@pytest.mark.parametrize('method',['full','relora'])
@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('kind',[None,'combined','folded'])
def test_full_canvas_pending_qwen_optimizer_merge_generation(tmp_path,monkeypatch,method,profile,kind):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,profile,True,
        depth_kind=kind,partitioned=False)


@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('kind',['combined','folded'])
def test_full_canvas_frozen_lora_qwen_ema_continuation(tmp_path,monkeypatch,profile,kind):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,'lora',profile,True,False,depth_kind=kind)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('kind',[None,'combined','folded'])
def test_full_canvas_refiner_pending_qwen_ema_preview_reload(tmp_path,monkeypatch,mode,kind):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    from core.training.full_parameter_trainer import FullParameterTrainer
    cpu_setup(monkeypatch);original=FullParameterTrainer.__init__;conductors=[]
    def initialize(self,**kwargs):
        kwargs['blocks_to_swap']=3;original(self,**kwargs)
        assert self.layer_offload_conductor.cpu_gradient_masters
        conductors.append(self.layer_offload_conductor)
    monkeypatch.setattr(FullParameterTrainer,'__init__',initialize)
    options=dict(blocks_to_swap=3,block_swap_h2d_only=False,block_swap_ring_size=1,gradient_checkpointing=True,optimizer='adamw')
    if kind:
        from moss_image_partition_depth_test import options as depth_options
        options.update(depth_options(kind),repa_enable=False)
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,mode,extra=options,partitioned=False)
    assert len(conductors)==3 and all(not c.engine.active for c in conductors)


@pytest.mark.parametrize('profile',['native','gated','hybrid_recompute'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_full_canvas_refiner_all_input_and_parameter_gradients(monkeypatch,profile,mode,dtype):
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_partition_refiner_test import factory
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.partition_offload import HostGradientConductor
    cpu_transfers(monkeypatch);torch.manual_seed(97)
    declaration=read_vae_declaration(native_metadata(codec()))
    actual=factory(profile,False,declaration,mode,dtype);reference=factory(profile,False,declaration,mode,dtype)
    reference.load_state_dict(actual.state_dict())
    conductor=HostGradientConductor(actual.layers,3,'cuda',use_pinned_memory=False,ring_size=1)
    actual._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(actual)
    states=torch.randn(2,8,8,12,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.ones(2,5,dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    wanted=reference(*others,mask).sample;value=actual(states,times,text,mask).sample
    atol=.003 if dtype==torch.bfloat16 else 4e-6;rtol=.03 if dtype==torch.bfloat16 else 3e-4
    torch.testing.assert_close(value,wanted,atol=atol,rtol=rtol)
    value.float().square().mean().backward();wanted.float().square().mean().backward();conductor.finish_backward()
    for a,b in zip((states,times,text),others):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    for (name,a),(key,b) in zip(actual.named_parameters(),reference.named_parameters()):
        assert name==key and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol,msg=name)
    assert not conductor.engine.active;conductor.cleanup();assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
@pytest.mark.parametrize('kind',['combined','folded'])
def test_public_full_canvas_create_edit_yaml(tmp_path,monkeypatch,method,kind):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_depth_test import options
    root=tmp_path/'source';root.mkdir();source(root,'gated')
    config=dict(options(kind),repa_enable=False,blocks_to_swap=1,block_swap_h2d_only=method=='lora',optimizer='adamw',
        gradient_checkpointing=True,dit_partition_training_enabled=False,full_finetune_dequantize_int8_base=method!='lora')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=config)


@pytest.mark.parametrize('method',['full','relora'])
def test_full_canvas_corrupt_recipe_refuses_before_update(tmp_path,monkeypatch,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'native',False,corrupt=True,partitioned=False)


@pytest.mark.parametrize('method',['full_finetune','relora'])
def test_legacy_fused_and_conventional_selection_are_distinct(method):
    from core.models.moss_image.partition_offload import policy
    config=dict(training_method=method,blocks_to_swap=1,optimizer='adafactor',block_swap_h2d_only=False)
    assert policy(config) is None
    for extra in (dict(optimizer='adamw'),dict(gradient_accumulation_steps=2),dict(use_ema=True),
            dict(tread_enable=True),dict(blockskip_enable=True),dict(latent_refiner='attach')):
        assert policy(dict(config,**extra))==('host-gradients' if method=='full_finetune' else 'merge-refresh')


def test_full_canvas_refuses_mutable_lora_depth_and_gpu_only_full_optimizer():
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='conventional streaming'):
        preflight_training(dict(blocks_to_swap=1,tread_enable=True,tread_start_block=0,tread_end_block=2),method='lora')
    with pytest.raises(ValueError,match='CPU-compatible'):
        preflight_training(dict(blocks_to_swap=1,gradient_checkpointing=True,use_ema=True,optimizer='adamw8bit'),method='full_finetune')
