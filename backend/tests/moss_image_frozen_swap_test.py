"""Frozen joint masters and resident adapter gradients across tiled replay."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.block_offload import setup_training_block_swap,move_component
from core.models.moss_image.partition import execute
from moss_image_partition_test import owner
from moss_image_unet_partition_test import model

PROFILES=['native','residual','gated','parent','hybrid','hybrid_recompute','parent_hybrid','nested','anisotropic']


def adapted(profile,dtype):
    from core.adapters import MiniMaxH3LoRALinearLayer
    from core.models.moss_image.lora import iter_targets
    value=model(profile,True).to(dtype).requires_grad_(False).train()
    for path,parent,slot,current in list(iter_targets(value)):
        branch=MiniMaxH3LoRALinearLayer(current,rank=2,alpha=2,lora_name=path,lora_dtype=dtype)
        with torch.no_grad():branch.lora_up.weight.normal_(std=.02)
        if isinstance(parent,torch.nn.ModuleDict):parent[slot]=branch
        else:setattr(parent,slot,branch)
    for name,p in value.named_parameters():
        if name.startswith(('rewiring','parent_token_io.','moss_partition_global_adapter.')):p.requires_grad_(True)
    value.gradient_checkpointing=True
    return value


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('partitioned',[False,True])
def test_frozen_slot_replay_matches_resident_all_gradients(monkeypatch,profile,dtype,ring,partitioned):
    from ming_image_01_block_offload_test import cpu_transfers
    cpu_transfers(monkeypatch);torch.manual_seed(91)
    expected=adapted(profile,dtype);actual=adapted(profile,dtype);actual.load_state_dict(expected.state_dict())
    actual._training_gradient_checkpointing_blocks=0
    config=dict(blocks_to_swap=3,block_swap_h2d_only=True,dit_partition_global_adapter_enabled=True)
    trainer=owner(actual,config);reference=owner(expected,config)
    trainer.blocks_to_swap=3;trainer.block_swap_h2d_only=True;trainer.layer_offload_conductor=None
    trainer.gradient_checkpointing=True;trainer.device=torch.device('cuda');trainer.use_pinned_memory=False;trainer.block_swap_ring_size=ring
    setup_training_block_swap(trainer);conductor=trainer.layer_offload_conductor;conductor.register_optimizer_hooks()
    assert conductor.frozen_base_only and all(not items for items in conductor._trainable.values())
    managed=conductor.managed_tensor_ids();assert not managed.intersection(id(p) for p in actual.parameters() if p.requires_grad)
    before={i:{key:value.clone() for key,value in planes.items()} for i,planes in conductor._masters.items()}
    states=torch.randn(2,8,8,12,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.ones(2,5,dtype=torch.bool)
    copies=[t.detach().clone().requires_grad_() for t in (states,times,text)]
    wanted=execute(reference,*copies,mask) if partitioned else expected(*copies,mask).sample
    output=execute(trainer,states,times,text,mask) if partitioned else actual(states,times,text,mask).sample
    atol=.005 if dtype==torch.bfloat16 else 4e-6;rtol=.04 if dtype==torch.bfloat16 else 3e-4
    torch.testing.assert_close(output,wanted,atol=atol,rtol=rtol)
    wanted.float().square().mean().backward();output.float().square().mean().backward();conductor.finish_backward();conductor.flush()
    for a,b in zip((states,times,text),copies):torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    for (name,a),(key,b) in zip(actual.named_parameters(),expected.named_parameters()):
        assert name==key and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol,msg=name)
    assert not conductor.engine.active and conductor.engine.stats().d2h_bytes==0
    for i,planes in before.items():
        for key,value in planes.items():assert torch.equal(value,conductor._masters[i][key])
    resident={id(p):p.data_ptr() for p in actual.parameters() if p.requires_grad}
    move_component(actual,'cpu');move_component(actual,'cuda')
    assert resident=={id(p):p.data_ptr() for p in actual.parameters() if p.requires_grad}
    conductor.cleanup();assert not torch.cuda.is_initialized()
