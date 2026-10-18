"""Public streaming contract, host ownership, preview and fail-closed resume."""
import pytest
import torch
from types import SimpleNamespace


@pytest.mark.parametrize('method',['full','relora'])
def test_png_preview_and_pending_resume(tmp_path,monkeypatch,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'gated',False,preview=True)


@pytest.mark.parametrize('method',['full','relora'])
def test_corrupt_policy_refuses_before_update(tmp_path,monkeypatch,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'native',False,corrupt=True)


@pytest.mark.parametrize('method',['full_finetune','relora'])
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid_recompute'])
def test_public_create_edit_yaml(tmp_path,monkeypatch,method,profile):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,profile)
    options=dict(blocks_to_swap=1,block_swap_h2d_only=False,optimizer='adamw',gradient_checkpointing=True,
        gradient_accumulation_steps=3,use_ema=method=='full_finetune',dit_partition_training_enabled=True)
    if method=='relora':options.pop('use_ema')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=options)


def test_host_optimizer_and_fused_groups_refuse_before_load():
    from core.models.moss_image.training_options import preflight_training
    options=dict(blocks_to_swap=1,dit_partition_training_enabled=True,gradient_checkpointing=True)
    with pytest.raises(ValueError,match='CPU-compatible'):preflight_training(dict(options,optimizer='adamw8bit'),method='full_finetune')
    with pytest.raises(ValueError,match='num_optimizer_groups'):preflight_training(dict(options,optimizer='adamw',num_optimizer_groups=2),method='full_finetune')


def test_cache_invalidation_keeps_slots_and_reloads_host_updates():
    from core.memory_management.offload_transfer_engine import MutableLruTransferEngine
    masters={0:{torch.float32:torch.ones(3)},1:{torch.float32:torch.zeros(3)}};pointed={}
    engine=MutableLruTransferEngine(keys=[0,1],masters=masters,ring_size=1,device='cpu',point_bundle=lambda key,bundle:pointed.update({key:bundle[torch.float32]}))
    engine.acquire(0)
    with pytest.raises(RuntimeError,match='active'):engine.invalidate()
    engine.release(0,dirty=False);pointers=[t.data_ptr() for slot in engine.slots for t in slot.values()]
    masters[0][torch.float32].add_(4);engine.invalidate();engine.acquire(0)
    assert torch.equal(pointed[0],torch.full((3,),5.)) and pointers==[t.data_ptr() for slot in engine.slots for t in slot.values()]
    engine.release(0,dirty=False);assert engine.stats().d2h_bytes==0;engine.close()


def test_temporary_freeze_keeps_host_parameter_identity(monkeypatch):
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_unet_partition_test import model
    from core.models.moss_image.partition_offload import HostGradientConductor
    cpu_transfers(monkeypatch);value=model('native',False)
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False,ring_size=1)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    before={id(p):p.data_ptr() for i in conductor.swappable for p in value.layers[i].parameters()}
    value.requires_grad_(False).eval()
    with torch.no_grad():value(torch.randn(1,8,4,6),torch.tensor([300.]),torch.randn(1,5,16))
    assert before=={id(p):p.data_ptr() for i in conductor.swappable for p in value.layers[i].parameters()}
    value.requires_grad_(True);conductor.cleanup();assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('moss',[False,True])
def test_fp16_preload_guard_distinguishes_conventional_streaming(tmp_path,monkeypatch,moss):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.base_trainer import BaseTrainer
    from moss_image_frozen_caption_relora_test import source
    if moss:source(tmp_path,'native')
    class ReachedLoad(Exception):pass
    def load(*args):raise ReachedLoad()
    monkeypatch.setattr(BaseTrainer,'_load_model_components',load)
    expected=ReachedLoad if moss else ValueError
    with pytest.raises(expected):
        FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp16',mixed_precision=True,blocks_to_swap=1,
            train_config=dict(optimizer='adafactor',gradient_checkpointing=True,dit_partition_training_enabled=True))
    assert not torch.cuda.is_initialized()


def test_cpu_adafactor_updates_and_pending_resume(tmp_path,monkeypatch):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,'full','native',False,optimizer='adafactor')


def test_failed_recompute_restores_parameters_and_aborts_slots(monkeypatch):
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_unet_partition_test import model
    from core.models.moss_image.partition_offload import HostGradientConductor
    from core.models.moss_image.block_offload import _RECOMPUTE
    cpu_transfers(monkeypatch);value=model('native',False);value.gradient_checkpointing=True
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False,ring_size=1)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    parameters=dict(value.named_parameters());before={key:p.detach().clone() for key,p in parameters.items()}
    original=conductor._proxies[3].call
    def fail(*args,**kwargs):
        if _RECOMPUTE.get() is conductor:raise RuntimeError('cancel host recompute')
        return original(*args,**kwargs)
    conductor._proxies[3].call=fail
    output=value(torch.randn(1,8,4,6),torch.tensor([300.]),torch.randn(1,5,16)).sample
    with pytest.raises(RuntimeError,match='cancel host recompute'):output.square().mean().backward()
    assert _RECOMPUTE.get() is None
    assert all(dict(value.named_parameters())[key] is p for key,p in parameters.items())
    conductor.abort_step();assert not conductor.engine.active
    for key,p in value.named_parameters():assert torch.equal(p,before[key]),key
    conductor.cleanup();assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('host',[False,True])
def test_host_writers_follow_prefetch_completion(monkeypatch,host):
    from ming_image_01_block_offload_test import cpu_transfers
    from moss_image_unet_partition_test import model
    from core.models.moss_image.partition_offload import HostGradientConductor,RefreshableFrozenConductor
    cpu_transfers(monkeypatch);value=model('native',False);value.requires_grad_(host);value.gradient_checkpointing=True
    cls=HostGradientConductor if host else RefreshableFrozenConductor
    conductor=cls(value.layers,3,'cuda',use_pinned_memory=False,ring_size=2)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    events=[];load=conductor.engine._submit_load;sync=conductor.engine.synchronize
    def submit(*args,**kwargs):
        events.append('read-host');return load(*args,**kwargs)
    def synchronize():
        events.append('host-reads-complete');return sync()
    monkeypatch.setattr(conductor.engine,'_submit_load',submit);monkeypatch.setattr(conductor.engine,'synchronize',synchronize)
    states=torch.randn(1,8,4,6,requires_grad=True);times=torch.tensor([300.]);text=torch.randn(1,5,16)
    with torch.no_grad():value(states,times,text,skip_layers=[3])
    assert 'read-host' in events and events[-1]=='host-reads-complete'
    events.clear();output=value(states,times,text).sample;output.square().mean().backward();conductor.finish_backward()
    assert 'read-host' in events and events[-1]=='host-reads-complete'
    conductor.cleanup();assert not torch.cuda.is_initialized()
