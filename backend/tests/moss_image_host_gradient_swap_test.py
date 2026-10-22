"""CPU-master gradients match resident multi-tile accumulation and updates."""
import pytest
import torch
from core.models.moss_image.partition_offload import HostGradientConductor
from core.models.moss_image.partition import execute
from moss_image_unet_partition_test import model
from moss_image_partition_test import owner

PROFILES=['native','residual','gated','parent','hybrid','hybrid_recompute','parent_hybrid','nested','anisotropic']


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('count',[2,4])
def test_host_master_gradients_and_updates_match_resident(monkeypatch,profile,dtype,ring,count,*,depth_kind=None,full_frame=False):
    from ming_image_01_block_offload_test import cpu_transfers
    cpu_transfers(monkeypatch);torch.manual_seed(83)
    reference=model(profile,True).to(dtype);value=model(profile,True).to(dtype);value.load_state_dict(reference.state_dict())
    for item in (reference,value):item.gradient_checkpointing=True
    value._training_gradient_checkpointing_blocks=0
    conductor=HostGradientConductor(value.layers,3,'cuda',use_pinned_memory=False,ring_size=ring)
    value._layer_offload_conductor=conductor;conductor.register_hooks();conductor.attach_root(value)
    ids={id(p):p.data_ptr() for index in conductor.swappable for p in value.layers[index].parameters()}
    original=[dict(layer.named_parameters()) for layer in value.layers]
    left=torch.optim.AdamW(reference.parameters(),lr=.001);right=torch.optim.AdamW(value.parameters(),lr=.001)
    config=dict(dit_partition_fixed_count=count,dit_partition_global_adapter_enabled=True,training_method='full_finetune')
    if depth_kind:
        from moss_image_partition_depth_test import options
        config.update(options(depth_kind),repa_enable=False)
    config.update(dit_partition_training_enabled=not full_frame,dit_partition_global_adapter_enabled=not full_frame)
    trainer=owner(value,config);expected=owner(reference,config)
    def forward(trainer,states,times,text,mask):
        return trainer.transformer(states,times,text,mask).sample if full_frame else execute(trainer,states,times,text,mask)
    atol=.008 if dtype==torch.bfloat16 else 4e-6;rtol=.05 if dtype==torch.bfloat16 else 3e-4
    for step in range(2):
        left.zero_grad(set_to_none=True);right.zero_grad(set_to_none=True)
        for micro in range(2):
            states=torch.randn(2,8,8,12,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
            text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.ones(2,5,dtype=torch.bool)
            others=[item.detach().clone().requires_grad_() for item in (states,times,text)]
            from core.models.moss_image.training_depth import training_forward
            rng=torch.get_rng_state()
            with training_forward(expected):wanted=forward(expected,*others,mask)
            torch.set_rng_state(rng)
            with training_forward(trainer):actual=forward(trainer,states,times,text,mask)
            torch.testing.assert_close(actual,wanted,atol=atol,rtol=rtol)
            (wanted.float().square().mean()/2).backward();(actual.float().square().mean()/2).backward()
            conductor.finish_backward();assert not conductor.engine.active
            for a,b in zip((states,times,text),others):torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
        for (name,a),(key,b) in zip(value.named_parameters(),reference.named_parameters()):
            assert name==key and (a.grad is None)==(b.grad is None),name
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol,msg=name)
        left.step();right.step();conductor.flush()
        for key,tensor in reference.state_dict().items():torch.testing.assert_close(value.state_dict()[key],tensor,atol=atol,rtol=rtol,msg=key)
        assert ids=={id(p):p.data_ptr() for index in conductor.swappable for p in value.layers[index].parameters()}
        for layer,wanted in zip(value.layers,original):
            assert all(dict(layer.named_parameters())[name] is p for name,p in wanted.items())
    assert conductor.engine.stats().d2h_bytes==0
    conductor.cleanup();assert not torch.cuda.is_initialized()
