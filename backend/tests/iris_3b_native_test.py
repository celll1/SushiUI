"""Native Iris acceptance: flow math, CFG solver parity and strict artifacts."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from core.models.iris_3b.loader import configuration, load_model, parse_config, save_model
from core.models.iris_3b.runtime import IrisCancelled, sample, training_loss
from core.models.iris_3b.vendor.config import Config, ModelConfig, PixelStageConfig
from core.models.iris_3b.vendor.flow.solver import FlowDPMSolver
from core.models.iris_3b.vendor.models import IrisDiT
from core.models.iris_3b.vendor.text.base import TextEncoding


def tiny_config():
    cfg = Config()
    cfg.model = ModelConfig(block="single_stream", dual_depth=1, hidden_size=64, depth=2,
        num_heads=4, num_kv_heads=1, gated_attention=True, sandwich_norm=True,
        patch_size=4, modulation="shared_bias", text_dim=32, text_len=8,
        text_adapter="lap_blocks2", text_lap_num_layers=2, text_lap_num_heads=4,
        repa_layer=1, pixel=PixelStageConfig(depth=1, hidden_size=8,
            attn_hidden_size=64, num_heads=4, modulation="post"))
    cfg.text_encoder = replace(cfg.text_encoder, dim=32, max_length=8, hidden_layers=[1, 2])
    return cfg


def fixture_model():
    torch.manual_seed(23)
    cfg = tiny_config()
    model = IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.03)
    positive = TextEncoding(torch.randn(2, 8, 2, 32), torch.tensor([[1]*6+[0]*2, [1]*8]))
    negative = TextEncoding(torch.randn(1, 8, 2, 32), torch.ones(1, 8, dtype=torch.int64))
    return model, cfg, positive, negative


def test_flow_matches_independent_pixel_velocity_objective_and_backward():
    model, cfg, positive, _ = fixture_model()
    pixels, noise = torch.randn(2, 3, 8, 12), torch.randn(2, 3, 8, 12)
    indices = torch.tensor([125, 775])
    result = training_loss(model, cfg, pixels, positive.embeddings, positive.mask,
                           timestep_idx=indices, noise=noise, capture=(1,))
    base = 1 - torch.linspace(1., .001, cfg.flow.num_train_timesteps, dtype=torch.float64)
    sigma64 = cfg.flow.shift * base / (1 + (cfg.flow.shift - 1) * base)
    sigma = sigma64.float()[indices].reshape(2, 1, 1, 1)
    times = (sigma64 * cfg.flow.num_train_timesteps).long()[indices].float()
    prediction = model((1-sigma)*pixels + sigma*noise, times, positive.embeddings, y_mask=positive.mask).x
    expected = (prediction.float() - (noise - pixels).float()).square().mean()
    torch.testing.assert_close(result.loss, expected, rtol=0, atol=0)
    assert result.features[1].shape == (2, 6, 64)
    result.loss.backward()
    assert model.blocks[0].attn.q_proj_x.weight.grad is not None
    assert torch.isfinite(model.final_layer.linear.weight.grad).all()


@pytest.mark.parametrize("cfg_scale", [1., 3.])
def test_sampler_matches_native_dpm_solver_and_step_progress(cfg_scale):
    model, cfg, positive, negative = fixture_model()
    model.eval()
    cond, null = positive.embeddings, negative.embeddings.expand(2, -1, -1, -1)
    masks = torch.cat([negative.mask.expand(2, -1), positive.mask])
    def model_fn(x, t, y):
        return model(x, t, y, y_mask=positive.mask if y is cond else masks).x.float()
    noise = torch.randn(2, 3, 8, 12, generator=torch.Generator().manual_seed(12))
    solver = FlowDPMSolver(model_fn, num_timesteps=cfg.flow.num_train_timesteps, cfg_scale=cfg_scale)
    expected = solver.sample(noise, cond, null if cfg_scale != 1 else None, steps=4, order=2, shift=cfg.flow.shift).clamp(-1,1)
    progress = []
    actual = sample(model, cfg, positive, negative, height=8, width=12, steps=4,
                    cfg_scale=cfg_scale, seed=12, device="cpu", sampler="dpmpp_2m",
                    step_callback=lambda step,total,clean: progress.append((step,total)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert progress == [(1,4),(2,4),(3,4),(4,4)]


@pytest.mark.parametrize("sampler", ["dpmpp_2m", "euler", "heun"])
def test_img2img_zero_strength_and_inpaint_keeps_source(sampler):
    model, cfg, positive, negative = fixture_model()
    model.eval()
    source = torch.rand(2,3,8,12)*2-1
    mask = torch.zeros(2,1,8,12)
    mask[:,:,:,4:8] = 1
    kwargs = dict(height=8,width=12,steps=3,cfg_scale=3.,seed=9,device="cpu",sampler=sampler,source=source)
    zero = sample(model,cfg,positive,negative,strength=0,**kwargs)
    torch.testing.assert_close(zero,source,rtol=0,atol=0)
    generated = sample(model,cfg,positive,negative,mask=mask,strength=.7,**kwargs)
    keep = (mask == 0).expand_as(source)
    assert torch.equal(generated[keep], source[keep])
    assert torch.isfinite(generated).all()


def test_cancel_stops_before_forward():
    model,cfg,positive,negative = fixture_model()
    with pytest.raises(IrisCancelled):
        sample(model,cfg,positive,negative,height=8,width=12,steps=4,cfg_scale=3.,
               seed=1,device="cpu",sampler="euler",cancelled=lambda: True)


@pytest.mark.parametrize("sharded", [False, True])
def test_checkpoint_restores_all_weights_and_optimizer_continuation(tmp_path, sharded):
    model,cfg,positive,_ = fixture_model()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
    pixels = torch.randn(2,3,8,12)
    def step(current,opt):
        opt.zero_grad()
        loss = training_loss(current,cfg,pixels,positive.embeddings,positive.mask,
                             noise=torch.ones_like(pixels),timestep_idx=torch.tensor([250,750])).loss
        loss.backward()
        opt.step()
        return loss
    step(model,optimizer)
    path = save_model(model,cfg,tmp_path/'iris.safetensors',max_shard_bytes=10000 if sharded else None)
    restored, restored_cfg = load_model(path,dtype=torch.float32)
    assert configuration(restored_cfg) == configuration(cfg)
    for key,value in model.state_dict().items():
        assert torch.equal(value,restored.state_dict()[key]),key
    new_optimizer = torch.optim.AdamW(restored.parameters(),lr=1e-3)
    new_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    torch.testing.assert_close(step(model,optimizer),step(restored,new_optimizer),rtol=0,atol=0)
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,restored.state_dict()[key],rtol=1e-6,atol=1e-7)


def test_native_package_and_invalid_tensor_refusal(tmp_path):
    model,cfg,_,_ = fixture_model()
    OmegaConf.save(OmegaConf.create(configuration(cfg)),tmp_path/'config.yaml')
    state = model.state_dict()
    save_file(state,str(tmp_path/'model.safetensors'))
    loaded,_ = load_model(tmp_path,dtype=torch.float32)
    assert torch.equal(model.final_layer.linear.weight,loaded.final_layer.linear.weight)
    broken = dict(state)
    broken.pop('final_layer.linear.bias')
    save_file(broken,str(tmp_path/'model.safetensors'))
    with pytest.raises(ValueError,match='Missing Iris'):
        load_model(tmp_path,dtype=torch.float32)
    broken = dict(state)
    broken['final_layer.linear.bias'] = torch.full_like(state['final_layer.linear.bias'],float('nan'))
    save_file(broken,str(tmp_path/'model.safetensors'))
    with pytest.raises(ValueError,match='invalid tensor'):
        load_model(tmp_path,dtype=torch.float32)


def test_configuration_refuses_layerwise_geometry_drift():
    raw = configuration(tiny_config())
    raw['text_encoder']['hidden_layers'] = [1]
    with pytest.raises(ValueError,match='layer selection'):
        parse_config(raw)
