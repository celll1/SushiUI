"""Typed cancellation through real tiny ACE samplers and backend cleanup."""
from unittest.mock import patch
import pytest
import torch
from acestep_audio_sampler_test import args
from acestep_vae_boundary_test import small_owner
from acestep_audio_backend_test import backend
from core.inference import cancellation


@pytest.mark.parametrize("after", [0, 1, 2])
def test_sampler_cancels_before_first_between_and_after_last_step(after):
    owner=small_owner().eval();seen=[]
    def record(*unused):seen.append(1)
    hook=owner.decoder.register_forward_hook(record)
    def check():
        if len(seen)>=after:raise cancellation.GenerationCancelled("cancelled")
    try:
        with pytest.raises(cancellation.GenerationCancelled),torch.no_grad():
            owner.generate_audio(**args(),cancel_callback=check)
    finally:hook.remove()
    assert len(seen)==after


def test_absent_and_noop_callback_are_bitwise_equal():
    owner=small_owner().eval();inputs=args()
    with torch.no_grad():
        expected=owner.generate_audio(**inputs)["target_latents"]
        actual=owner.generate_audio(**inputs,cancel_callback=lambda:None)["target_latents"]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)


@pytest.mark.parametrize("mode", ["text", "cover", "repaint", "outpaint"])
@pytest.mark.parametrize("stage", ["denoise", "decode"])
def test_backend_propagates_cancel_and_offloads_components(mode,stage,tmp_path):
    owner,_=backend(tmp_path);flag=[False]
    hook=None
    if stage=="denoise":
        hook=owner.acestep_components["dit"].decoder.register_forward_hook(lambda *a:flag.__setitem__(0,True))
    else:
        vae=owner.acestep_components["vae"];decode=vae.decode
        def decoded(*a,**kw):
            result=decode(*a,**kw);flag[0]=True;return result
        vae.decode=decoded
    params=dict(prompt="synthetic",seed=91,inference_steps=2,audio_duration=.1,mode=mode,
        repaint_start=.002,repaint_end=.005,total_duration=.02,input_offset_sec=.004)
    reference=torch.randn(2,389).clamp(-.5,.5)
    try:
        with patch.object(cancellation,"is_cancelled",lambda:flag[0]),patch.object(owner,"_acestep_load_reference_audio",return_value=(reference,48000)):
            with pytest.raises(cancellation.GenerationCancelled):
                if mode=="text":owner._generate_txt2aud_acestep(params)
                elif mode=="outpaint":owner._generate_audoutpaint_acestep(params,"synthetic")
                else:owner._generate_aud2aud_acestep(params,"synthetic")
    finally:
        if hook:hook.remove()
    assert owner.moves[-1]==("dit" if stage=="denoise" else "vae","cpu")
