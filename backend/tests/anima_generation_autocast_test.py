"""Generate can use FP32-owned Anima/conditioner with BF16 compute inputs."""
import pytest
import torch

from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_models import LLMAdapter
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
from core.models.anima.sampling_precision import sampling_autocast


def test_original_conditioner_failure_is_reproducible_without_autocast():
    module = LLMAdapter(10,12,12,num_layers=1,num_heads=2,self_attn=True).eval()
    source = torch.randn(1,3,10,dtype=torch.bfloat16)
    ids = torch.tensor([[1,2,3]])
    with torch.no_grad(), pytest.raises(RuntimeError,match="same dtype"):
        module(source,ids)
    with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16):
        output = module(source,ids)
    assert torch.isfinite(output).all() and output.dtype == torch.float32
    assert all(parameter.dtype == torch.float32 for parameter in module.parameters())


@pytest.mark.parametrize('route',['txt2img','img2img','inpaint'])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('batched',[False,True])
def test_real_conditioner_and_dit_routes_preserve_fp32_owned_weights(route,hybrid,batched):
    from anima_multiscale_overfit_test import model
    from examples.anima_multiscale_overfit_support import configure
    net=model().eval()
    if hybrid:configure(net,'6f16c6f_cnn16',8)
    net.llm_adapter=LLMAdapter(10,12,12,num_layers=1,num_heads=2,self_attn=True).eval()
    before={key:value.clone() for key,value in net.state_dict().items()}
    ids=torch.tensor([[1,2,3,0]])
    cond=dict(prompt_embeds=torch.randn(1,3,10,dtype=torch.bfloat16),
        t5_input_ids=ids,t5_attn_mask=ids.ne(0),source_mask=torch.tensor([[True,True,False]]))
    uncond=dict(cond,prompt_embeds=torch.zeros_like(cond['prompt_embeds']))
    seen=[]
    hook=net.llm_adapter.blocks[0].cross_attn.k_proj.register_forward_hook(
        lambda m,a,o:seen.append((o.dtype,torch.is_autocast_enabled("cpu"))))
    options=dict(anima_cfg_batch=batched)
    kwargs=dict(transformer=net,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,
        uncond_embeds=uncond,num_inference_steps=2,guidance_scale=3.5,
        generator=torch.Generator().manual_seed(63),device='cpu',dtype=torch.bfloat16,
        spectrum_params=options)
    if route=='txt2img':kwargs.update(height=64,width=64)
    else:kwargs.update(init_latents=torch.zeros(1,2,1,8,8),denoising_strength=1.)
    if route=='inpaint':kwargs['mask_latents']=torch.ones(1,1,1,8,8)
    try:value=getattr(ops,'sample_'+route)(**kwargs)
    finally:hook.remove()
    assert seen and all(dtype==torch.bfloat16 and active for dtype,active in seen)
    assert value.dtype==torch.float32 and torch.isfinite(value).all()
    assert not torch.is_autocast_enabled('cpu')
    assert all(torch.equal(value,net.state_dict()[key]) for key,value in before.items())
    assert all(parameter.dtype==torch.float32 and parameter.grad is None for parameter in net.parameters())
    if batched:assert options['anima_cfg_batch_actual']['applied']


@pytest.mark.parametrize('fail',[False,True])
def test_precision_scope_restores_after_completion_and_error(fail):
    @sampling_autocast
    def sample(device,dtype):
        assert torch.is_autocast_enabled('cpu')
        if fail:raise RuntimeError('cancelled')
        return torch.ones(1)
    if fail:
        with pytest.raises(RuntimeError,match='cancelled'):sample('cpu',torch.bfloat16)
    else:assert sample(device='cpu',dtype=torch.bfloat16).item()==1
    assert not torch.is_autocast_enabled('cpu')


def test_fp32_compute_does_not_enter_autocast():
    @sampling_autocast
    def sample(device,dtype):return torch.is_autocast_enabled('cpu')
    assert not sample('cpu',torch.float32)
