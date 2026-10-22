"""Iris shared-training hook acceptance with real tiny trunk and PiT blocks."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

_originals = (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init)
try:
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    torch.cuda._lazy_init = lambda *a, **k: None
    torch._C._cuda_init = lambda *a, **k: None
    from core.training.arch.iris_3b import Iris3BArchHandler
    from core.training.arch.base_arch import TrainStepContext, SampleContext
    from core.training.adapters.iris_3b_adapter import Iris3BFullParameterAdapter
    from core.models.iris_3b.loader import load_model, save_model
    from iris_3b_native_test import fixture_model
finally:
    (torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init) = _originals


def fixture():
    model, cfg, positive, negative = fixture_model()
    torch.manual_seed(30)
    pixels, noise = torch.randn(2,3,8,12), torch.randn(2,3,8,12)
    trainer = SimpleNamespace(transformer=model, iris_3b_config=cfg, device=torch.device("cpu"),
        training_dtype=torch.float32, weight_dtype=torch.float32, mixed_precision=False, attention_backend="native",
        _active_mnt_noise=noise, reconstruction_loss_weight=0., repa_enable=False,
        train_unet=True, train_text_encoder=False, learning_rate=.0001, config={},
        text_encoder=torch.nn.Linear(32,32).requires_grad_(False), convergence_diagnostics_enable=False,
        stash_cfg_null_per_sample_loss=lambda *a:None, _check_stop_requested=lambda:None)
    trainer.iris_3b_encoder=SimpleNamespace(decoder=trainer.text_encoder, cfg=cfg.text_encoder)
    trainer.blocks_to_swap=0
    ctx=TrainStepContext(latents=pixels, text_embeddings=positive.embeddings,
        attention_mask=positive.mask, timesteps=torch.tensor([.125,.775]))
    return trainer, ctx, positive, negative


@pytest.mark.parametrize("weight", [0., .4, 1.])
def test_shared_flow_loss_matches_independent_native_math_and_gradients(weight):
    trainer, ctx, _, _ = fixture()
    trainer.reconstruction_loss_weight=weight
    handler=Iris3BArchHandler()
    index=torch.tensor([125,775])
    cfg=trainer.iris_3b_config.flow
    base=1-torch.linspace(1., .001, cfg.num_train_timesteps,dtype=torch.float64)
    sigma64=cfg.shift*base/(1+(cfg.shift-1)*base)
    sigma=sigma64.float()[index].reshape(2,1,1,1)
    times=(sigma64*cfg.num_train_timesteps).long()[index].float()
    noisy=(1-sigma)*ctx.latents+sigma*trainer._active_mnt_noise
    reference=deepcopy(trainer.transformer)
    pred=reference(noisy,times,ctx.text_embeddings,y_mask=ctx.attention_mask).x
    expected_pred=(pred-(trainer._active_mnt_noise-ctx.latents)).square().mean()
    expected_recon=(noisy-sigma*pred-ctx.latents).square().mean()
    expected=(1-weight)*expected_pred+weight*expected_recon
    expected.backward()
    loss, pred_loss, recon_loss=handler.train_step(trainer,ctx)
    torch.testing.assert_close(loss,expected,rtol=0,atol=0)
    torch.testing.assert_close(pred_loss,expected_pred,rtol=0,atol=0)
    torch.testing.assert_close(recon_loss,expected_recon,rtol=0,atol=0)
    loss.backward()
    for (key,p),(_,q) in zip(trainer.transformer.named_parameters(),reference.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,rtol=1e-6,atol=1e-8,msg=key)


def test_full_adapter_checkpoint_and_optimizer_continuation(tmp_path):
    trainer,ctx,_,_=fixture();handler=Iris3BArchHandler()
    adapter=Iris3BFullParameterAdapter(trainer)
    adapter.prepare_models_for_training()
    groups=adapter.arch_param_groups()
    assert groups[0]['lr']==.0001 and groups[0]['component']=='unet'
    assert not any(p.requires_grad for p in trainer.text_encoder.parameters())
    opt=torch.optim.AdamW(groups)
    handler.train_step(trainer,ctx)[0].backward();opt.step();opt.zero_grad(set_to_none=True)
    saved=adapter.write_checkpoint(1,2,tmp_path/'full')
    with safe_open(str(saved),framework='pt') as f:
        assert f.metadata()['step']=='1' and f.metadata()['epoch']=='2'
    restored,cfg=load_model(saved,dtype=torch.float32)
    other=SimpleNamespace(**vars(trainer));other.transformer=restored;other.iris_3b_config=cfg
    restored.requires_grad_(True)
    otheropt=torch.optim.AdamW(Iris3BFullParameterAdapter(other).arch_param_groups())
    otheropt.load_state_dict(deepcopy(opt.state_dict()))
    for owner,optimizer in ((trainer,opt),(other,otheropt)):
        handler.train_step(owner,ctx)[0].backward();optimizer.step()
    for a,b in zip(trainer.transformer.parameters(),restored.parameters()):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError,match='declarations'):
        save_model(restored,cfg,tmp_path/'invalid.safetensors',extra_metadata={'model_type':'sd15'})


@pytest.mark.parametrize('depth',[0,1])
def test_repa_captures_image_tokens_at_zero_based_shared_depth(monkeypatch,depth):
    trainer,ctx,_,_=fixture();trainer.repa_enable=True
    trainer.transformer._repa_tap_depth=depth
    trainer._ensure_repa_on_device=lambda:None
    ctx.repa_pixels=ctx.latents
    seen=[]
    def alignment(owner,loss,tap,pixels,gh,gw):
        seen.append((tap,gh,gw))
        return loss+tap.square().mean()
    monkeypatch.setattr('core.training.repa.apply_repa_loss',alignment)
    loss=Iris3BArchHandler().train_step(trainer,ctx)[0]
    assert seen[0][0].shape==(2,6,64) and seen[0][1:]==(2,3)
    assert seen[0][0].requires_grad
    loss.backward()
    assert trainer.transformer.blocks[0].attn.q_proj_x.weight.grad is not None


def test_pixel_encode_and_diagnostics_do_not_need_vae():
    trainer,ctx,_,_=fixture();handler=Iris3BArchHandler()
    captured=[];trainer.convergence_diagnostics_enable=True
    trainer.capture_predicted_latent=captured.append
    assert torch.equal(handler.vae_encode(trainer,ctx.latents),ctx.latents)
    handler.train_step(trainer,ctx)
    assert len(captured)==1 and captured[0].shape==ctx.latents.shape and not captured[0].requires_grad
    assert handler.resolve_wiring(trainer).vae_scale_factor==1 and handler.pixel_align==4
    with pytest.raises(ValueError,match='stride'):
        handler.vae_encode(trainer,ctx.latents[:,:,:7])
    ctx.timesteps=torch.tensor([float('nan'),.5])
    with pytest.raises(ValueError,match='timestep'):
        handler.train_step(trainer,ctx)
    assert not torch.cuda.is_initialized()


def test_native_checkpointing_preserves_shared_training_gradients():
    trainer,ctx,_,_=fixture();other=SimpleNamespace(**vars(trainer))
    other.transformer=deepcopy(trainer.transformer)
    other.transformer.activation_checkpointing='full'
    handler=Iris3BArchHandler()
    for owner in (trainer,other):
        handler.train_step(owner,ctx)[0].backward()
    for a,b in zip(trainer.transformer.parameters(),other.transformer.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)


def test_sample_progress_and_stop_restore_modes_and_devices():
    trainer,ctx,positive,negative=fixture()
    class Encoder:
        def __init__(self):
            self.decoder=trainer.text_encoder
            self.cfg=trainer.iris_3b_config.text_encoder
        def to(self,device):
            self.decoder.to(device)
        def encode(self,prompts):
            return type(positive)(positive.embeddings[:1],positive.mask[:1])
        def null(self,prompt):
            return negative
    trainer.iris_3b_encoder=Encoder()
    progress=[]
    sample_ctx=SampleContext(prompt='fox',width=8,height=12,num_inference_steps=3,
        guidance_scale=3.,seed=17,sampler='dpmpp_2m',
        step_progress_callback=lambda *a:progress.append(a))
    image=Iris3BArchHandler().sample(trainer,sample_ctx)
    assert image.size==(8,12) and progress==[(1,3),(2,3),(3,3)]
    assert trainer.transformer.training
    def stop():
        raise KeyboardInterrupt('user stopped')
    trainer._check_stop_requested=stop
    with pytest.raises(KeyboardInterrupt,match='user stopped'):
        Iris3BArchHandler().sample(trainer,sample_ctx)
    assert trainer.transformer.training
    assert next(trainer.text_encoder.parameters()).device.type=='cpu'


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_full_checkpoint_export_dtype_preserves_live_parameters(tmp_path, dtype):
    trainer, _, _, _ = fixture()
    trainer.output_dtype=dtype
    before=deepcopy(trainer.transformer.state_dict())
    path=Iris3BFullParameterAdapter(trainer).write_checkpoint(2,1,tmp_path/'export.safetensors')
    with safe_open(str(path),framework="pt") as reader:
        assert all(reader.get_tensor(key).dtype==dtype for key in reader.keys())
    restored,_=load_model(path,dtype=torch.float32)
    for key,value in trainer.transformer.state_dict().items():
        assert torch.equal(value,before[key])
        assert torch.equal(restored.state_dict()[key],value.to(dtype).float())
