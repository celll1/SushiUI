"""Anima network-morphism oracles, phase identity and trainable child-token paths."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from core.experiments.vae_token_lift import AnimaTokenLiftProbe, select_head_phases


def model():
    from core.models.anima.anima_models import Anima
    return Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=2, out_channels=2,
        model_channels=24, num_blocks=3, num_heads=2, mlp_ratio=1.,
        crossattn_emb_channels=12, use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)


@pytest.mark.parametrize('sigma', [0., .25, .75, 1.])
def test_lift_keeps_native_prediction_and_runs_four_times_the_tokens(sigma):
    torch.manual_seed(731)
    native = model().eval()
    probe = AnimaTokenLiftProbe(deepcopy(native)).eval()
    x, t, text = torch.randn(2,2,1,4,6), torch.full((2,),sigma), torch.randn(2,5,12)
    mask = torch.randn(2,1,4,6)
    counts = []
    handles = [b.register_forward_pre_hook(lambda module,args:counts.append(args[0].shape[2]*args[0].shape[3]))
               for b in probe.backbone.blocks]
    try:
        with torch.no_grad():
            expected = native(x,t,text,padding_mask=mask)
            actual = probe(x,t,text,padding_mask=mask)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == [24]*3
    torch.testing.assert_close(actual, expected, atol=8e-6, rtol=8e-6)


def test_head_selects_each_childs_matching_phase_without_averaging():
    values = torch.arange(1*1*4*6*4*3).reshape(1,1,4,6,12)
    result = select_head_phases(values,3)
    for y in range(4):
        for x in range(6):
            phase = (y%2)*2+x%2
            torch.testing.assert_close(result[0,:,0,y,x],values[0,0,y,x,3*phase:3*(phase+1)])


def test_zero_child_paths_receive_gradients_and_can_learn_distinct_features_with_checkpointing():
    torch.manual_seed(731)
    native = model().requires_grad_(False)
    native.enable_gradient_checkpointing()
    probe = AnimaTokenLiftProbe(native).train()
    x,t,text = torch.randn(2,2,1,4,6),torch.tensor([.2,.8]),torch.randn(2,5,12)
    mask = torch.zeros(2,1,4,6)
    before = probe(x,t,text,padding_mask=mask)
    target = torch.randn_like(before)
    loss = (before-target).square().mean()
    loss.backward()
    for gradient in (probe.fine_input.weight.grad,probe.phase.grad,probe.position_mix.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    optimizer = torch.optim.SGD([probe.phase,probe.position_mix,*probe.fine_input.parameters()],lr=.01)
    optimizer.step()
    hidden = []
    handle = native.final_layer.register_forward_pre_hook(lambda module,args:hidden.append(args[0].detach()))
    try:
        with torch.no_grad():
            after = probe(x,t,text,padding_mask=mask)
    finally:
        handle.remove()
    assert not torch.allclose(before,after)
    assert (hidden[0][:,:,0::2,0::2]-hidden[0][:,:,0::2,1::2]).abs().max() > 1e-5
    assert 'prepare_embedded_sequence' not in native.__dict__
    assert 'unpatchify' not in native.__dict__


def test_legacy_refiner_gets_its_original_coarse_context():
    class Refiner(nn.Module):
        def project_context(self,hidden,grid):
            assert hidden.shape[1:3] == tuple(n//2 for n in grid)
            return hidden.mean(-1).repeat_interleave(2,1).repeat_interleave(2,2)[:,None]

        def predict(self,x_t,q_base,hidden,step_context,**kwargs):
            return q_base+.02*self.project_context(hidden,x_t.shape[-2:])

    native = model().eval()
    native.latent_detail_refiner = Refiner()
    probe = AnimaTokenLiftProbe(deepcopy(native)).eval()
    x,t,text = torch.randn(2,2,1,4,6),torch.tensor([.2,.8]),torch.randn(2,5,12)
    with torch.no_grad():
        expected = native(x,t,text,padding_mask=torch.zeros(2,1,4,6))
        actual = probe(x,t,text,padding_mask=torch.zeros(2,1,4,6))
    torch.testing.assert_close(actual,expected,atol=8e-6,rtol=8e-6)
    assert 'project_context' not in probe.backbone.latent_detail_refiner.__dict__


def test_methods_are_restored_after_failure_and_partitions_are_rejected():
    native = model()
    probe = AnimaTokenLiftProbe(native)
    x,t,text = torch.randn(1,2,1,4,6),torch.tensor([.5]),torch.randn(1,5,12)
    with pytest.raises(ValueError,match='full-canvas'):
        probe(x,t,text,partition_box=object())

    def fail(*args,**kwargs):
        raise RuntimeError('expected failure')

    native.blocks[0].forward = fail
    with pytest.raises(RuntimeError,match='expected failure'):
        probe(x,t,text,padding_mask=torch.zeros(1,1,4,6))
    assert not hasattr(native,'_token_lift_active')
    assert 'prepare_embedded_sequence' not in native.__dict__
    assert 'unpatchify' not in native.__dict__
