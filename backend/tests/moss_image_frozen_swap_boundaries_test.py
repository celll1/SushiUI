"""Public frozen-swap transport, ownership refusals and exception recovery."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.training_options import preflight_training

OPTIONS=dict(blocks_to_swap=1,block_swap_h2d_only=True,block_swap_ring_size=1,gradient_checkpointing=True,
    optimizer='adamw',gradient_accumulation_steps=3,use_ema=True,dit_partition_training_enabled=True)


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid_recompute'])
def test_public_create_edit_yaml_frozen_swap(tmp_path,monkeypatch,method,profile):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,profile)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['full_finetune','relora'])
def test_mutable_methods_cannot_request_frozen_mode(method):
    config=dict(OPTIONS,weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',mixed_precision=False)
    with pytest.raises(ValueError,match='frozen block swap requires LoRA or Control'):
        preflight_training(config,method=method)


def test_partition_mutable_and_depth_contracts():
    from core.models.moss_image.partition import validate
    with pytest.raises(ValueError,match='resident conventional'):
        validate(dict(OPTIONS,block_swap_h2d_only=False))
    preflight_training(dict(OPTIONS,tread_enable=True),method='lora')
    with pytest.raises(ValueError,match='without Control'):
        preflight_training(dict(OPTIONS,tread_enable=True,controlnet_type='lllite'),method='controlnet')
    with pytest.raises(ValueError,match='boolean'):
        preflight_training(dict(OPTIONS,block_swap_h2d_only='true'),method='lora')


def test_managed_trainability_change_and_exception_restore_context(monkeypatch):
    from moss_image_frozen_swap_test import adapted
    from ming_image_01_block_offload_test import cpu_transfers
    from core.models.moss_image.block_offload import setup_training_block_swap,checkpoint_context,_RECOMPUTE
    cpu_transfers(monkeypatch);value=adapted('native',torch.float32)
    owner=SimpleNamespace(transformer=value,config={},blocks_to_swap=3,block_swap_h2d_only=True,
        gradient_checkpointing=True,device='cuda',use_pinned_memory=False,block_swap_ring_size=1,layer_offload_conductor=None)
    setup_training_block_swap(owner);conductor=owner.layer_offload_conductor
    managed=next(p for p in value.layers[1].parameters() if id(p) in conductor.managed_tensor_ids())
    managed.requires_grad_(True)
    with pytest.raises(ValueError,match='trainable base'):conductor._acquire(1)
    managed.requires_grad_(False)
    normal,replay=checkpoint_context(value)['context_fn']()
    with pytest.raises(RuntimeError,match='cancel'):
        with replay:
            assert _RECOMPUTE.get() is conductor
            conductor._acquire(1)
            raise RuntimeError('cancel')
    assert _RECOMPUTE.get() is None
    conductor.abort_step();assert not conductor.engine.active and conductor.engine.stats().d2h_bytes==0
    conductor.cleanup();assert not torch.cuda.is_initialized()
