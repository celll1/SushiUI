"""Skipped native Iris blocks must not strand mutable transfer ownership."""
import pytest
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_memory_test import test_native_main_pixel_shared_core_updates_match_resident_with_transfer_replay as base_oracle
from iris_3b_control_memory_test import test_control_separate_transfer_ownership_matches_resident as control_oracle

MASKS=[(False,True,False,True),(True,False,True,False),(True,True,True,True),(False,False,False,False)]


@pytest.mark.parametrize('algorithm,format',[('full',None),('lora',None),('lora','int8_convrot')])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('mask',MASKS)
def test_stochastic_full_adapter_transfer_updates(algorithm,format,ring,mask):
    base_oracle(False,ring,algorithm,format,skip_state=mask)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('mask',MASKS)
def test_stochastic_control_unused_gradients_and_transfer_updates(kind,format,ring,mask):
    control_oracle(kind,'native',format,ring,skip_state=mask)


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('optimizer',['adafactor','adamw_groups'])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
def test_stochastic_public_full_adapter_transfer_and_optimizer_restore(tmp_path,monkeypatch,method,optimizer,format):
    from iris_3b_memory_test import test_real_shared_trainer_fused_optimizer_checkpoint_and_resume as lifecycle
    lifecycle(tmp_path,monkeypatch,method,False,optimizer,format,
        routing=dict(block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('groups',[False,True])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
def test_stochastic_public_control_transfer_sample_save_resume(tmp_path,monkeypatch,kind,groups,format):
    from iris_3b_control_memory_test import test_public_control_swap_constructor_update_sample_and_resume as lifecycle
    lifecycle(tmp_path,monkeypatch,kind,groups,format,
        routing=dict(block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0))


@pytest.mark.parametrize('method,kind',[('full_finetune',None),('lora',None),('controlnet','standard'),('controlnet','lllite')])
def test_public_stochastic_swap_request_yaml_edit(tmp_path,monkeypatch,method,kind):
    from iris_3b_routed_swap_test import test_public_routed_swap_request_yaml_edit as contract
    contract(tmp_path,monkeypatch,method,kind,
        policy=dict(tread_enable=False,block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0))


@pytest.mark.parametrize('method',['full','lora','controlnet'])
def test_stochastic_swap_requires_cuda_before_component_load(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from iris_3b_control_trainer_test import make
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b import loader
    donor,_,root=setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('loaded weights before CPU swap rejection'))
    values=dict(block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0,gradient_checkpointing=True)
    with pytest.raises(ValueError,match='requires CUDA'):
        if method=='controlnet':make(root,tmp_path/'fail',blocks_to_swap=1,train_config=values)
        else:
            cls=FullParameterTrainer if method=='full' else LoRATrainer
            cls(model_path=str(root),output_dir=str(tmp_path/'fail'),device='cpu',blocks_to_swap=1,
                weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=values)


@pytest.mark.parametrize('algorithm,format',[('full',None),('lora',None),('lora','int8_convrot')])
@pytest.mark.parametrize('ring',[1,2])
def test_stochastic_routed_base_transfer_updates(algorithm,format,ring):
    base_oracle(False,ring,algorithm,format,routing=dict(drop_ratio=.5,start_block=1,end_block=3),
        skip_state=(True,False,False,True))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
@pytest.mark.parametrize('ring',[1,2])
def test_stochastic_routed_control_transfer_updates(kind,format,ring):
    control_oracle(kind,'native',format,ring,routing=dict(drop_ratio=.5,start_block=1,end_block=3),
        skip_state=(True,False,False,True))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('groups',[False,True])
@pytest.mark.parametrize('format',[None,'int8_convrot'])
def test_stochastic_routed_public_control_sample_save_resume(tmp_path,monkeypatch,kind,groups,format):
    from iris_3b_control_memory_test import test_public_control_swap_constructor_update_sample_and_resume as lifecycle
    lifecycle(tmp_path,monkeypatch,kind,groups,format,
        routing=dict(block_skip_rate=.35,block_skip_protect_start=0,block_skip_protect_end=0,
            tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=1))


@pytest.mark.parametrize('ring',[1,2])
def test_frozen_input_external_control_checkpoint_tail_releases_after_autograd(ring):
    import torch
    from copy import deepcopy
    from torch.utils.checkpoint import checkpoint
    from iris_3b_memory_test import cpu_conductor
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__();self.linear=torch.nn.Linear(8,8).requires_grad_(False)
            self.control=(torch.nn.Parameter(torch.randn(8)*.03),)
        def forward(self,x):return self.linear(x+self.control[0]).tanh()
    reference=[torch.nn.Identity(),Block(),Block()];streamed=deepcopy(reference)
    conductor=cpu_conductor(streamed,ring);conductor.register_hooks()
    try:
        for _ in range(3):
            x=torch.randn(2,8)
            left=reference[2](reference[1](x))
            right=checkpoint(streamed[2],checkpoint(streamed[1],x,use_reentrant=False),use_reentrant=False)
            torch.testing.assert_close(right,left,rtol=0,atol=0)
            left.square().mean().backward();right.square().mean().backward()
            for a,b in zip(reference[1:],streamed[1:]):
                torch.testing.assert_close(b.control[0].grad,a.control[0].grad,rtol=0,atol=0)
                assert all(p.grad is None for p in b.parameters())
                a.control[0].grad=None;b.control[0].grad=None
            conductor.finish_backward();conductor.flush()
            assert not conductor.engine.active and not conductor._backward_seen and not conductor._recompute_seen
            assert all(fence.expected is None for fence in conductor._update_fences.values())
        assert not torch.cuda.is_initialized()
    finally:conductor.cleanup()
