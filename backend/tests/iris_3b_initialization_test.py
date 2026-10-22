"""Native RGB teacher fitting and Iris hybrid initialization lineage."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from iris_3b_rewiring_test import fixture, cpu_threads, cpu_only
from core.models.iris_3b.loader import save_model, load_model
from core.models.iris_3b.residual_unet import restore_topology, stream_widths
from core.models.iris_3b.quantization import convert_model
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.initialization import frozen_native_teacher
from core.rewiring.fitting import FitExample, FitPhase, fit_teacher_modules, weights_digest, InitializationCancelled
from core.rewiring.provenance import META_RECORD, META_HASH


def prepared(tmp_path, format="float"):
    model, cfg, spec = fixture()
    model.eval()
    if format != "float":
        convert_model(model, format)
    source = save_model(model, cfg, tmp_path/"source.safetensors")
    source_hash = sha256(Path(source).read_bytes()).hexdigest()
    native = deepcopy(model)
    spec = default_hybrid_spec(spec, stream_widths(cfg.model))
    restore_topology(model, spec)
    generator = torch.Generator().manual_seed(312)
    clean = torch.linspace(-1,1,3*16*16).reshape(1,3,16,16)
    noise = torch.randn(clean.shape, generator=generator)
    text = torch.randn(1,8,2,32, generator=generator)
    mask = torch.tensor([[1]*6+[0]*2])
    data = [FitExample(((1-s)*clean+s*noise, torch.tensor([s*1000]), text), {"y_mask":mask})
            for s in (.7,.3)]
    trajectory = []
    x = noise.clone()
    with torch.no_grad():
        for s,t in ((.8,.4),(.4,.1)):
            args = (x.clone(), torch.tensor([s*1000]), text)
            velocity = native(*args, y_mask=mask).x.detach()
            trajectory.append(FitExample(args, {"y_mask":mask}, velocity))
            x = x+(t-s)*velocity
    calibration = torch.nn.Module()
    for index, example in enumerate(data+trajectory):
        for j,value in enumerate(example.args):
            calibration.register_buffer(f"input_{index}_{j}", value)
        calibration.register_buffer(f"mask_{index}", mask)
        if example.target is not None:
            calibration.register_buffer(f"target_{index}", example.target)
    phases = [FitPhase("data_noising",2,.01,data), FitPhase("native_trajectory",2,.005,trajectory)]
    kwargs = dict(source_sha256=source_hash, calibration_sha256=weights_digest(calibration),
                  sample_count=2, seed=312, clip_norm=1.)
    return model,cfg,native,phases,kwargs


def fit(model, phases, kwargs, **extra):
    return fit_teacher_modules(model, phases, lambda network,args,kw: network(*args,**kw).x,
        lambda parameters,lr: torch.optim.SGD(parameters,lr=lr), **kwargs, **extra)


@pytest.mark.parametrize("format", ["float", "int8", "int8_convrot", "fp8"])
@pytest.mark.parametrize("sharded", [False, True])
def test_actual_teacher_fit_preserves_native_and_artifact_lineage(tmp_path, format, sharded):
    model,cfg,native,phases,kwargs = prepared(tmp_path,format)
    inputs = phases[0].examples[0]
    before = deepcopy(model.state_dict())
    flags = [p.requires_grad for p in model.parameters()]
    modes = [m.training for m in model.modules()]
    rng = torch.get_rng_state().clone()
    with frozen_native_teacher(model) as teacher:
        actual = teacher(*inputs.args, **inputs.kwargs)
        expected = native(*inputs.args, **inputs.kwargs)
        torch.testing.assert_close(actual.x,expected.x,rtol=0,atol=0)
        assert not actual.x.requires_grad
    events = []
    record = fit(model,phases,kwargs,progress=events.append)
    assert record == model._hybrid_initialization
    assert record["initialized_weights_sha256"] == weights_digest(model.rewiring_modules)
    assert any(not torch.equal(value,model.state_dict()[key]) for key,value in before.items()
               if key.startswith("rewiring_modules."))
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items()
               if not key.startswith("rewiring_modules."))
    declaration = model._residual_unet_spec
    regions = {region["id"]:region for region in declaration["regions"]}
    for stream in ("main", "pixel"):
        ids = {item["id"] for item in declaration["boundaries"]
               if regions[item["region"]]["stream"] == stream}
        assert any(not torch.equal(value,model.state_dict()[key]) for key,value in before.items()
                   if any(key.startswith(f"rewiring_modules.{kind}.{name}.")
                          for name in ids for kind in ("down", "up"))), stream

    assert [p.requires_grad for p in model.parameters()] == flags
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(),rng)
    assert [row["completed"] for row in events] == [1,2,3,4]
    # Subsequent training changes current weights while retaining their origin.
    with torch.no_grad():
        next(model.rewiring_modules.parameters()).add_(.003)
    path = save_model(model,cfg,tmp_path/"fitted.safetensors",max_shard_bytes=40000 if sharded else None)
    restored,_ = load_model(path,dtype=torch.float32)
    restored.eval()
    assert restored._hybrid_initialization == record
    assert restored._hybrid_initialization["initialized_weights_sha256"] != weights_digest(restored.rewiring_modules)
    for key,value in model.state_dict().items():
        assert torch.equal(value,restored.state_dict()[key]), key
    # Safetensors storage alignment changes CPU GEMM rounding; tensors stay exact.
    torch.testing.assert_close(restored(*inputs.args,**inputs.kwargs).x,
                               model(*inputs.args,**inputs.kwargs).x,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError, match="must not be fitted again"):
        fit(restored,phases,kwargs)
    restore_topology(restored,None)
    assert not hasattr(restored,"_hybrid_initialization")


@pytest.mark.parametrize("reason", ["cancel", "progress", "nan"])
def test_failed_native_rgb_fits_roll_back_weights_rng_and_modes(tmp_path, reason):
    model,_,_,phases,kwargs = prepared(tmp_path)
    model.train()
    model.blocks[0].eval()
    before = deepcopy(model.state_dict())
    flags = [p.requires_grad for p in model.parameters()]
    modes = [m.training for m in model.modules()]
    rng = torch.get_rng_state().clone()
    extra = {}
    if reason == "cancel":
        calls = []
        def cancelled():
            calls.append(1)
            return len(calls)==4
        extra["cancelled"] = cancelled
        error = InitializationCancelled
    elif reason == "progress":
        def progress(event):
            if event["completed"]==2:
                torch.rand(3)
                raise RuntimeError("observer failed")
        extra["progress"] = progress
        error = RuntimeError
    else:
        phases[1].examples[1].target = torch.full_like(phases[1].examples[1].target,float("nan"))
        error = ValueError
    with pytest.raises(error):
        fit(model,phases,kwargs,**extra)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert not hasattr(model,"_hybrid_initialization")
    assert [p.requires_grad for p in model.parameters()] == flags
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize("tamper", ["missing", "different", "hash"])
def test_loader_refuses_index_shard_lineage_disagreement_before_tensors(tmp_path, monkeypatch, tamper):
    model,cfg,_,phases,kwargs = prepared(tmp_path)
    fit(model,phases,kwargs)
    path = save_model(model,cfg,tmp_path/"fitted.safetensors",max_shard_bytes=40000)
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    shard = Path(path).parent/next(iter(index["weight_map"].values()))
    with safe_open(str(shard),framework="pt",device="cpu") as handle:
        metadata = handle.metadata()
        state = {key:handle.get_tensor(key) for key in handle.keys()}
    if tamper == "missing":
        metadata.pop(META_RECORD);metadata.pop(META_HASH)
    elif tamper == "different":
        from core.rewiring.provenance import checkpoint_metadata
        record = deepcopy(model._hybrid_initialization);record["seed"]+=1
        metadata.update(checkpoint_metadata(record,model._residual_unet_spec))
    else:
        metadata[META_HASH] = "0"*64
    save_file(state,str(shard),metadata=metadata)
    def unexpected(*args,**kwargs):
        raise AssertionError("tensor loading began before lineage validation")
    monkeypatch.setattr("core.models.iris_3b.loader.read_state_dict",unexpected)
    with pytest.raises(ValueError):
        load_model(path,dtype=torch.float32)


@pytest.mark.parametrize("format", ["float", "int8"])
def test_initialized_full_training_and_optimizer_resume_retain_origin(tmp_path, monkeypatch, format):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    initial,data,_ = setup(tmp_path,monkeypatch,"pre_encoded_cache")
    initial.cleanup()
    model,cfg,_,phases,kwargs = prepared(tmp_path,format)
    record = fit(model,phases,kwargs)
    artifact = save_model(model,cfg,tmp_path/"initialized.safetensors")
    options = dict(model_path=str(artifact),output_dir=str(tmp_path/"finetune"),
        device="cpu",weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",
        mixed_precision=False,attention_backend="native",
        train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache",
                      "full_finetune_dequantize_int8_base":format != "float"})
    owner = FullParameterTrainer(**options)
    def train(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,optimizer_type="adamw",
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    try:
        train(owner,1)
        assert owner.transformer._hybrid_initialization == record
        assert weights_digest(owner.transformer.rewiring_modules) != record["initialized_weights_sha256"]
        if format != "float":
            assert owner.transformer._iris_full_initialization
        checkpoint = owner.output_dir/"finetune_step_000001.safetensors"
        assert checkpoint.is_file()
        restored,_ = load_model(checkpoint,dtype=torch.float32)
        assert restored._hybrid_initialization == record
        resumed = FullParameterTrainer(**options,resume_from_checkpoint=str(checkpoint))
        loaded = []
        original = resumed.load_optimizer_state
        def load_state(*args,**kwargs):
            result = original(*args,**kwargs)
            loaded.append(result)
            return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load_state)
        try:
            train(resumed,2)
            assert loaded == [True]
            continuation = resumed.output_dir/"finetune_step_000002.safetensors"
            assert continuation.is_file()
            reloaded,_ = load_model(continuation,dtype=torch.float32)
            assert reloaded._hybrid_initialization == record
            if format != "float":
                assert reloaded._iris_full_initialization == resumed.transformer._iris_full_initialization
        finally:
            resumed.cleanup()
    finally:
        owner.cleanup()
