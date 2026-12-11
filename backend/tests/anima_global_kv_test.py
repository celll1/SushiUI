"""CPU verification suite for Anima tile-complete Global-Pass Decoupled KV."""
import json
from types import SimpleNamespace

import pytest
import torch

torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from api.param_defaults import TRAINING_DEFAULTS
from core.models.anima.anima_models import Anima
from core.models.anima.partition_generation import AnimaPartitionExecutor, partition_geometry
from core.models.anima.partition_global_kv import (
    ALGORITHM,
    METADATA_KEY,
    NAME,
    AnimaGlobalKVCoupling,
    capture_global_pass,
    configure_training,
    install,
    metadata as global_kv_metadata,
    pooled_full_canvas_rope,
    resolve_global_grid,
    snr_matched_downsample,
    validate_declaration,
    validate_loaded,
    validate_request,
)
from core.models.anima.partition_training import validate_training_options
from core.models.anima.residual_unet import model_topology_metadata, native_config, restore_topology
from core.models.anima.stagewise_config import install as install_stagewise
from core.models.anima.token_lift import pool_rotary
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.spec import OPERATORS, build_preset_spec
from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
from core.training.partition import PartitionBox


def _tiny_anima(*, num_blocks=8, hybrid=False):
    torch.manual_seed(0)
    cfg = dict(
        max_img_h=64, max_img_w=64, max_frames=1,
        in_channels=4, out_channels=4, patch_spatial=2, patch_temporal=1,
        model_channels=64, num_blocks=num_blocks, num_heads=4,
        mlp_ratio=2.0, crossattn_emb_channels=32,
        pos_emb_cls="rope3d", pos_emb_learnable=False, pos_emb_interpolation="crop",
        use_adaln_lora=True, adaln_lora_dim=16, concat_padding_mask=True,
        extra_per_block_abs_pos_emb=False, use_llm_adapter=False,
    )
    model = Anima(**cfg)
    model.attn_mode = "torch"
    if hybrid:
        base_spec = build_preset_spec(
            "anima",
            [{"name": "main", "block_count": num_blocks}],
            [dict(OPERATORS, id="middle", stream="main", parent=None, start_block=2, end_block=6,
                  down_factor=[2, 2], down="avg_pool", up="nearest",
                  align_corners=False, merge="identity_delta_add",
                  position_policy="parent_average", grid_policy="require_divisible",
                  delta_dtype="float32")],
            native_config(model),
        )
        spec = default_hybrid_spec(base_spec, {"main": cfg["model_channels"]})
        restore_topology(model, spec)
    return model


def test_resolve_global_grid_and_snr_downsample():
    assert resolve_global_grid(128, 128, 2304) == (48, 48)
    assert resolve_global_grid(256, 256, 2304) == (48, 48)
    gh, gw = resolve_global_grid(128, 80, 1024)
    assert gh % 2 == 0 and gw % 2 == 0 and gh * gw <= 1024 and gh > gw

    torch.manual_seed(42)
    noise = torch.randn(4, 16, 1, 64, 64)
    clean = torch.randn(4, 16, 1, 64, 64)
    # sigma = 1.0 preserves unit variance Gaussian noise
    xg_1, tg_1 = snr_matched_downsample(noise, torch.ones(4), 8, 8)
    assert torch.allclose(tg_1, torch.ones(4))
    assert abs(float(xg_1.std()) - 1.0) < 0.08
    # sigma = 0.0 preserves exact area mean
    xg_0, tg_0 = snr_matched_downsample(clean, torch.zeros(4), 8, 8)
    assert torch.allclose(tg_0, torch.zeros(4))
    expected_0 = torch.nn.functional.interpolate(clean[:, :, 0], size=(16, 16), mode="area").unsqueeze(2)
    assert torch.allclose(xg_0, expected_0, atol=1e-5)
    # non-integer ratio (64 -> 24) preserves unit noise variance at sigma=1
    xg_ni, tg_ni = snr_matched_downsample(noise, torch.ones(4), 12, 12)
    assert xg_ni.shape[-2:] == (24, 24)
    assert abs(float(xg_ni.std()) - 1.0) < 0.08


def test_pooled_full_canvas_rope_matches_pool_rotary():
    model = _tiny_anima()
    full_grid = torch.zeros(1, 1, 16, 16, 64)
    full_rope = model.pos_embedder(full_grid)
    expected = pool_rotary(full_rope, 16, 16, 8, 8)
    actual = pooled_full_canvas_rope(model.pos_embedder, 16, 16, 8, 8, torch.device("cpu"))
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_zero_init_equivalence_and_step1_nonzero_gradients(hybrid, use_bf16):
    model = _tiny_anima(num_blocks=8, hybrid=hybrid)
    decl = {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [0, 3, 6],
    }
    install(model, decl)
    model.eval()
    x_full = torch.randn(2, 4, 1, 16, 16)
    sigma = torch.tensor([0.7, 0.3])
    ctx = torch.randn(2, 6, 32)
    pad_full = torch.zeros(2, 1, 16, 16)
    box = PartitionBox(0, 0, 4, 4)
    x_tile = x_full[..., :8, :8]
    pad_tile = torch.zeros(2, 1, 8, 8)

    with torch.no_grad():
        ref = model(x_tile, sigma, ctx, padding_mask=pad_tile, partition_box=box)
        gkv = capture_global_pass(model, x_full, sigma, ctx, padding_mask=pad_full)
        out0 = model(x_tile, sigma, ctx, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv)
    assert torch.equal(out0, ref)

    # Step 1: gates receive immediate non-zero finite gradients
    model.train()
    opt = torch.optim.SGD(model.anima_global_kv.parameters(), lr=0.2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        gkv = capture_global_pass(model, x_full, sigma, ctx, padding_mask=pad_full)
        pred = model(x_tile, sigma, ctx, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv)
        loss = pred.float().square().mean()
    loss.backward()
    for anchor in model.anima_global_kv.anchors.values():
        assert anchor.direct_gate.grad is not None
        assert torch.isfinite(anchor.direct_gate.grad).all()
        assert float(anchor.direct_gate.grad.abs().sum()) > 0
        assert float(anchor.time_direct.weight.grad.abs().sum()) > 0
        assert float(anchor.up.weight.grad.abs().sum()) > 0
    for kv in model.anima_global_kv.kvs.values():
        assert kv.head_gate.grad is not None
        assert torch.isfinite(kv.head_gate.grad).all()
        assert float(kv.head_gate.grad.abs().sum()) > 0
        assert float(kv.time_gate.weight.grad.abs().sum()) > 0

    # Step 2: after gates move off zero, k_up/v_up and k_down/v_down also get non-zero grads
    opt.step()
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        pred2 = model(x_tile, sigma, ctx, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv)
        pred2.float().square().mean().backward()
    for kv in model.anima_global_kv.kvs.values():
        assert float(kv.k_up.weight.grad.abs().sum()) > 0
        assert float(kv.v_up.weight.grad.abs().sum()) > 0


def test_gradient_checkpointing_parity():
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [0, 3, 6],
    })
    with torch.no_grad():
        for a in model.anima_global_kv.anchors.values():
            a.direct_gate.fill_(0.15)
            a.time_direct.weight.normal_(0, 0.02)
            a.time_film.weight.normal_(0, 0.02)
            a.up.weight.normal_(0, 0.02)
        for k in model.anima_global_kv.kvs.values():
            k.head_gate.fill_(0.2)
            k.time_gate.weight.normal_(0, 0.02)
            k.k_up.weight.normal_(0, 0.02)
            k.v_up.weight.normal_(0, 0.02)
    x_full = torch.randn(1, 4, 1, 16, 16)
    sigma = torch.tensor([0.6])
    ctx = torch.randn(1, 5, 32)
    pad_full = torch.zeros(1, 1, 16, 16)
    box = PartitionBox(4, 4, 8, 8)
    x_tile = x_full[..., 8:16, 8:16]
    pad_tile = torch.zeros(1, 1, 8, 8)
    gkv = capture_global_pass(model, x_full, sigma, ctx, padding_mask=pad_full)

    grads = {}
    for mode in ("none", "standard", "cpu_offload"):
        model.train()
        for blk in model.blocks:
            blk.gradient_checkpoint_mode = mode
        model.zero_grad(set_to_none=True)
        out = model(x_tile, sigma, ctx, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv)
        out.square().mean().backward()
        grads[mode] = {n: p.grad.detach().clone() for n, p in model.anima_global_kv.named_parameters()}
    for mode in ("standard", "cpu_offload"):
        for n, ref_g in grads["none"].items():
            assert torch.allclose(grads[mode][n], ref_g, rtol=1e-4, atol=1e-5), f"{mode} mismatch on {n}"


def test_cfg_conditional_unconditional_isolation():
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [0, 3, 6],
    })
    with torch.no_grad():
        for a in model.anima_global_kv.anchors.values():
            a.direct_gate.fill_(0.3)
        for k in model.anima_global_kv.kvs.values():
            k.head_gate.fill_(0.3)
    model.eval()
    x_full = torch.randn(2, 4, 1, 16, 16)
    sigma = torch.tensor([0.8, 0.8])
    ctx_a = torch.randn(2, 6, 32)
    ctx_b = ctx_a.clone()
    ctx_b[0] = torch.randn(6, 32)  # Mutate ONLY conditional row 0
    pad_full = torch.zeros(2, 1, 16, 16)
    box = PartitionBox(0, 0, 4, 4)
    x_tile = x_full[..., :8, :8]
    pad_tile = torch.zeros(2, 1, 8, 8)

    with torch.no_grad():
        gkv_a = capture_global_pass(model, x_full, sigma, ctx_a, padding_mask=pad_full)
        out_a = model(x_tile, sigma, ctx_a, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv_a)
        gkv_b = capture_global_pass(model, x_full, sigma, ctx_b, padding_mask=pad_full)
        out_b = model(x_tile, sigma, ctx_b, padding_mask=pad_tile, partition_box=box, global_kv_state=gkv_b)
    assert float((out_a[0] - out_b[0]).abs().max()) > 1e-4
    assert torch.equal(out_a[1], out_b[1])


def test_metadata_transition_optimizer_groups_and_executor():
    model = _tiny_anima(num_blocks=8, hybrid=True)
    # Start from a stagewise checkpoint, then transition to global_kv
    install_stagewise(model, {
        "schema_version": 1, "algorithm": "stagewise_v1",
        "position_scale": 0.0, "position_encoding": "fixed_normalized_fourier_v2", "entry_graph": "retain",
    })
    cfg = dict(TRAINING_DEFAULTS,
               dit_partition_training_enabled=True, train_unet=True,
               anima_partition_execution="global_kv",
               anima_global_kv_rank=32, anima_global_kv_max_tokens=256,
               anima_global_kv_lr_factor=100.0, unet_lr=7e-7, lr=7e-7)
    validate_training_options(cfg, method="full_finetune")
    configure_training(model, cfg)
    assert getattr(model, "_anima_stagewise", None) is None
    assert getattr(model, NAME, None) is not None

    md = model_topology_metadata(model)
    assert METADATA_KEY in md and "sushi.anima.partition_stagewise" not in md
    parsed = validate_declaration(md[METADATA_KEY])
    assert parsed["rank"] == 32 and parsed["max_tokens"] == 256

    # Reload into a fresh model
    fresh = _tiny_anima(num_blocks=8, hybrid=True)
    install(fresh, parsed)
    missing, unexpected = fresh.load_state_dict(model.state_dict(), strict=True)
    validate_loaded(fresh, missing, unexpected)

    # Optimizer param group separation + LR multiplier
    trainer = SimpleNamespace(transformer=fresh, config=cfg, unet_lr=7e-7, lr=7e-7)
    adapter = AnimaFullParameterAdapter(trainer)
    groups = {g["name"]: g for g in adapter.arch_param_groups()}
    assert "anima_global_kv" in groups
    assert pytest.approx(groups["anima_global_kv"]["lr"]) == 7e-5
    assert len(groups["anima_global_kv"]["params"]) == len(list(fresh.anima_global_kv.parameters()))

    # Partition geometry & generation executor
    geom = partition_geometry(fresh)
    assert geom["execution"] == "global_kv_v1" and geom["global_adapter"] is False
    options = {}
    executor = AnimaPartitionExecutor(
        fresh,
        {"version": 1, "mode": "auto", "max_target_tokens": 48, "layout": None, "halo_tokens": 2},
        options=options,
    )
    fresh.eval()
    x = torch.randn(1, 4, 1, 16, 16)
    pred = executor(x, torch.tensor([0.5]), torch.randn(1, 4, 32), padding_mask=torch.zeros(1, 1, 16, 16))
    assert pred.shape == x.shape and torch.isfinite(pred).all()
    assert options["anima_partition_actual"]["execution"] == "global_kv_v1"
    assert options["anima_partition_actual"]["global_adapter"] is False

    # tile_budget + full_frame_mix validation passes for global_kv
    tb_cfg = dict(cfg,
                  dit_partition_mode="tile_budget",
                  anima_partition_tile_budgets=[{"max_tokens": 4096, "weight": 1.0}],
                  anima_partition_full_frame_mix_probability=0.5,
                  anima_partition_full_frame_mix_max_tokens=9216,
                  enable_bucketing=True, bucket_strategy="resize", multi_resolution_mode="max",
                  activation_dispatch_enable=True)
    validate_training_options(tb_cfg, method="full_finetune")

    # Invalid request checks
    with pytest.raises(ValueError):
        validate_request(dict(cfg, anima_global_kv_rank=8), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, anima_global_kv_max_tokens=64), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, anima_global_kv_lr_decay_steps=-1), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(cfg, method="lora")


def test_global_kv_lr_auto_converges_to_main_component_and_survives_resume():
    from core.training.lr_schedules import (
        ScheduleTimeline, build_lr_scheduler, log_cosine_converge_multiplier, resolve_spec,
    )

    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [3, 6],
    })
    cfg = {
        "anima_attn_mlp_lr_factor": 2.0,
        "anima_global_kv_lr_factor": 200.0,
        "anima_global_kv_lr_decay_steps": 100,
    }
    trainer = SimpleNamespace(transformer=model, config=cfg, unet_lr=1e-6, lr=1e-6)
    param_groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    opt = torch.optim.AdamW(param_groups)
    spec = resolve_spec({}, name="constant", total_steps=1000, warmup_steps=0)
    timeline = ScheduleTimeline()
    timeline.set_total_steps(1000)
    sched = build_lr_scheduler(opt, spec, timeline)

    idx = {g["name"]: i for i, g in enumerate(opt.param_groups)}
    gkv_i, attn_i = idx["anima_global_kv"], idx["attn_mlp"]
    assert pytest.approx(opt.param_groups[gkv_i]["lr"]) == 2e-4
    assert pytest.approx(opt.param_groups[attn_i]["lr"]) == 2e-6

    # Full-frame steps (no grad on anima_global_kv) must NOT advance coupling age
    for _ in range(10):
        opt.param_groups[attn_i]["params"][0].grad = torch.zeros_like(opt.param_groups[attn_i]["params"][0])
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-6) == 2e-4

    # Advance anima_global_kv optimizer age to midpoint (50/100 -> geometric mean sqrt(2e-4 * 2e-6) = 2e-5)
    for p in opt.param_groups[gkv_i]["params"]:
        opt.state[p]["step"] = torch.tensor(50.0)
    sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-5) == 2e-5
    assert pytest.approx(opt.param_groups[attn_i]["lr"], rel=1e-6) == 2e-6

    # Advance to maturity (age >= 100): matches nearest main component (attn_mlp = 2e-6)
    for p in opt.param_groups[gkv_i]["params"]:
        opt.state[p]["step"] = torch.tensor(100.0)
    sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-6) == opt.param_groups[attn_i]["lr"]

    # Resume simulation: fresh scheduler reading restored optimizer state preserves exact converged LR
    saved_state = opt.state_dict()
    opt2 = torch.optim.AdamW(AnimaFullParameterAdapter(trainer).arch_param_groups())
    opt2.load_state_dict(saved_state)
    sched2 = build_lr_scheduler(opt2, spec, ScheduleTimeline())
    from core.training.base_trainer import BaseTrainer
    BaseTrainer._fast_forward_one_lr_scheduler(sched2, 12)
    assert pytest.approx(opt2.param_groups[gkv_i]["lr"], rel=1e-6) == 2e-6
    assert log_cosine_converge_multiplier(0, 100, 0.01) == 1.0
    assert log_cosine_converge_multiplier(100, 100, 0.01) == 0.01


def test_experiment_contract_allows_stagewise_to_global_kv_transition():
    from core.training.anima_experiments import _compatible_contract
    base = {
        "version": 1,
        "settings": {
            "anima_cfg_penalty_mode": "terminal_lowfreq",
            "anima_mlp_constraint_radius": 0.005,
        },
        "reference_sha256": "abc",
        "cfg_null_drop_rate": 0.1,
        "world_size": 1,
        "targets": ["blocks.6.mlp.layer1.weight"],
        "partition": {
            "loss": "full_canvas_rms_replay_v1",
            "plan": {"mode": "token_threshold", "full_frame_max_tokens": 4096, "halo_tokens": 0},
            "execution": {"schema_version": 1, "algorithm": "stagewise_v1", "position_scale": 0.0},
        },
    }
    migrated = {
        **base,
        "partition": {
            "loss": "full_canvas_rms_replay_v1",
            "plan": {"mode": "token_threshold", "full_frame_max_tokens": 4096, "halo_tokens": 0},
            "execution": {"schema_version": 1, "algorithm": ALGORITHM, "rank": 64, "max_tokens": 2304},
        },
    }
    assert _compatible_contract(base, migrated)
    # Changing reference digest must still be rejected
    assert not _compatible_contract(base, dict(migrated, reference_sha256="different"))


def test_activation_dispatcher_oom_sentinel_does_not_inflate_offload_estimate():
    from core.memory_management.activation_dispatcher import ActivationDispatcher

    disp = ActivationDispatcher(budget_gb=30.0, seed_coef=6e-5, residual_frac=0.85, use_cross_bucket_fit=False)
    disp.mark_overflow(180, 208, 5)
    assert disp.decide(180, 208, 5, headroom_gb=30.0) == "escalate"
    offload_gb = disp.predicted_offloadable(180, 208, 5)
    assert 0.0 < offload_gb < 50.0


def _open_gates(model):
    with torch.no_grad():
        for a in model.anima_global_kv.anchors.values():
            a.direct_gate.fill_(0.15)
            a.up.weight.normal_(0, 0.02)
        for k in model.anima_global_kv.kvs.values():
            k.head_gate.fill_(0.2)
            k.k_up.weight.normal_(0, 0.02)
            k.v_up.weight.normal_(0, 0.02)


@pytest.mark.parametrize("hold", [True, False])
def test_backbone_hold_trains_only_the_coupling(hold):
    from core.models.anima.partition_global_kv import backbone_hold
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [3, 6],
    })
    _open_gates(model)
    model.train()
    for block in model.blocks:
        block.gradient_checkpoint_mode = "standard"
    x_full = torch.randn(1, 4, 1, 16, 16)
    sigma = torch.tensor([0.6])
    ctx = torch.randn(1, 5, 32)
    gkv = capture_global_pass(model, x_full, sigma, ctx, padding_mask=torch.zeros(1, 1, 16, 16))
    with backbone_hold(model, hold):
        out = model(x_full[..., 8:16, :], sigma, ctx, padding_mask=torch.zeros(1, 1, 8, 16),
                    partition_box=PartitionBox(4, 0, 8, 8), global_kv_state=gkv)
        out.square().mean().backward()
    coupling = {id(p) for p in model.anima_global_kv.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in coupling]
    assert all(p.requires_grad for p in model.parameters())
    for kv in model.anima_global_kv.kvs.values():
        assert float(kv.head_gate.grad.abs().sum()) > 0
    for anchor in model.anima_global_kv.anchors.values():
        assert float(anchor.direct_gate.grad.abs().sum()) > 0
    assert all(p.grad is None for p in backbone) == hold


def test_hold_arms_at_coupling_age_and_restarts_lr_convergence():
    from core.models.anima.partition_global_kv import arm_hold, gate_openness, hold_active, hold_state, restore_hold
    from core.training.lr_schedules import (
        ScheduleTimeline, build_lr_scheduler, log_cosine_converge_multiplier, resolve_spec,
    )
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [3, 6],
    })
    assert gate_openness(model) == (0.0, 0.0)
    cfg = {"anima_attn_mlp_lr_factor": 2.0, "anima_global_kv_lr_factor": 200.0,
           "anima_global_kv_lr_decay_steps": 100, "anima_global_kv_hold_steps": 30}
    trainer = SimpleNamespace(transformer=model, config=cfg, unet_lr=1e-6, lr=1e-6, optimizer_warmup_steps=10)
    opt = torch.optim.AdamW(AnimaFullParameterAdapter(trainer).arch_param_groups())
    sched = build_lr_scheduler(opt, resolve_spec({}, name="constant", total_steps=1000, warmup_steps=0),
                               ScheduleTimeline())
    gkv_i = next(i for i, g in enumerate(opt.param_groups) if g["name"] == NAME)

    def set_age(age):
        for p in opt.param_groups[gkv_i]["params"]:
            opt.state[p]["step"] = torch.tensor(float(age))

    set_age(500)
    opt.load_state_dict(opt.state_dict())  # a resume replaces every group dict
    trainer.optimizer = opt
    restore_hold(trainer, None)
    assert arm_hold(trainer) == 0 and hold_state(trainer) == {"origin": 500}
    sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-6) == 2e-6
    set_age(505)
    sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-6) == 2e-6 ** 0.5 * (
        2e-4 * log_cosine_converge_multiplier(5, 100, 0.01)) ** 0.5
    set_age(510)
    sched.step()
    assert pytest.approx(opt.param_groups[gkv_i]["lr"], rel=1e-6) == 2e-4 * log_cosine_converge_multiplier(10, 100, 0.01)
    assert hold_active(trainer)
    set_age(530)
    assert not hold_active(trainer)
    cfg["anima_global_kv_hold_steps"] = 40
    assert hold_active(trainer) and hold_state(trainer) == {"origin": 500}
    set_age(0)
    assert arm_hold(trainer) == 0 and hold_state(trainer) == {"origin": 0}


def test_hold_request_validation():
    cfg = dict(TRAINING_DEFAULTS, dit_partition_training_enabled=True, train_unet=True,
               anima_partition_execution="global_kv", anima_global_kv_hold_steps=4000)
    validate_request(cfg, method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, anima_global_kv_hold_steps=-1), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, train_text_encoder=True), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, anima_partition_execution="stagewise"), method="full_finetune")
    with pytest.raises(ValueError):
        validate_request(dict(cfg, num_optimizer_groups=4), method="full_finetune")


def test_disabled_hold_drops_restored_group_keys():
    from core.models.anima.partition_global_kv import arm_hold
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 16, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [3, 6],
    })
    cfg = {"anima_global_kv_lr_decay_steps": 100, "anima_global_kv_hold_steps": 0}
    trainer = SimpleNamespace(transformer=model, config=cfg, unet_lr=1e-6, lr=1e-6, optimizer_warmup_steps=10)
    opt = torch.optim.AdamW(AnimaFullParameterAdapter(trainer).arch_param_groups())
    for group in opt.param_groups:
        group["lr_converge_origin"], group["lr_converge_rearm_steps"] = 500, 10
    trainer.optimizer = opt
    assert arm_hold(trainer) is None
    assert all("lr_converge_origin" not in g and "lr_converge_rearm_steps" not in g for g in opt.param_groups)


def test_global_kv_checkpoint_returns_to_stagewise_without_the_coupling():
    from core.models.anima.stagewise_config import configure_training as configure_stagewise
    from core.training.anima_experiments import _compatible_contract
    model = _tiny_anima(num_blocks=8, hybrid=True)
    install(model, {
        "schema_version": 1, "algorithm": ALGORITHM,
        "hidden_dim": 64, "num_heads": 4, "rank": 32, "max_tokens": 256,
        "anchor_blocks": [2, 5], "kv_blocks": [3, 6],
    })
    cfg = dict(TRAINING_DEFAULTS, dit_partition_training_enabled=True, train_unet=True,
               anima_partition_execution="stagewise", unet_lr=7e-7, lr=7e-7)
    validate_training_options(cfg, method="full_finetune")
    configure_stagewise(model, cfg)
    assert configure_training(model, cfg) is None
    assert getattr(model, NAME, None) is None
    assert not any(name.startswith(NAME + ".") for name in model.state_dict())
    md = model_topology_metadata(model)
    assert "sushi.anima.partition_stagewise" in md and METADATA_KEY not in md
    trainer = SimpleNamespace(transformer=model, config=cfg, unet_lr=7e-7, lr=7e-7)
    assert NAME not in {g["name"] for g in AnimaFullParameterAdapter(trainer).arch_param_groups()}

    partition = {"loss": "full_canvas_rms_replay_v1",
                 "plan": {"mode": "token_threshold", "full_frame_max_tokens": 4096, "halo_tokens": 0}}
    base = {"version": 1, "settings": {"anima_cfg_penalty_mode": "terminal_lowfreq"}, "reference_sha256": "abc",
            "cfg_null_drop_rate": 0.1, "world_size": 1, "targets": []}
    saved = dict(base, partition=dict(partition, execution={"schema_version": 1, "algorithm": ALGORITHM}))
    current = dict(base, partition=dict(partition, execution={"schema_version": 1, "algorithm": "stagewise_v1"}))
    assert _compatible_contract(saved, current)
    assert not _compatible_contract(saved, dict(current, reference_sha256="different"))
