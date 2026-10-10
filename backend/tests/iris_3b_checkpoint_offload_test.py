"""Iris checkpoint-input saved-tensor policy and actual CPU continuation."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_rewiring_test import fixture
from iris_3b_checkpoint_prefix_test import inputs
from core.models.iris_3b.checkpointing import configure


def options(mode):
    return dict(cpu_offload_checkpointing=mode in ("blocking", "both"),
                async_cpu_offload_checkpointing=mode in ("pinned", "both"))


def trace_storage(monkeypatch):
    original = torch.autograd.graph.save_on_cpu
    rows = []
    def context(*args, **kwargs):
        scope = original(*args, **kwargs)
        pack, unpack = scope.pack_hook, scope.unpack_hook
        def packed(value):
            result = pack(value)
            rows.append(("pack", kwargs["pin_memory"], value.device, result[1].device, result[1].is_pinned()))
            return result
        def unpacked(value):
            result = unpack(value)
            rows.append(("unpack", kwargs["pin_memory"], value[1].device, result.device, value[1].is_pinned()))
            return result
        scope.pack_hook, scope.unpack_hook = packed, unpacked
        return scope
    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", context)
    return rows


@pytest.mark.parametrize("topology", ["native", "residual"])
@pytest.mark.parametrize("limit", [None, 0, 2])
@pytest.mark.parametrize("mode", ["blocking", "pinned", "both"])
def test_saved_inputs_output_all_gradients_and_rng(tmp_path, monkeypatch, topology, limit, mode):
    from core.models.iris_3b.residual_unet import restore_topology
    model, _, spec = fixture()
    if topology == "residual": restore_topology(model, spec)
    reference = deepcopy(model).train()
    model.train()
    for item in (model, reference):
        item.activation_checkpointing = "full"
        configure(item, dict(dit_gradient_checkpointing_blocks=limit, **options(mode if item is model else "off")))
    rows = trace_storage(monkeypatch)
    x, t, text, mask = inputs()
    # Both topologies accept this divisible grid; the residual regions require4x4 patches.
    if topology == "residual": x = torch.randn(2, 3, 32, 32)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    rng = torch.random.get_rng_state().clone()
    left = reference(a, t, text, y_mask=mask).x
    left.square().mean().backward()
    expected_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(rng)
    right = model(b, t, text, y_mask=mask).x
    right.square().mean().backward()
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    torch.testing.assert_close(right, left, rtol=0, atol=0)
    torch.testing.assert_close(b.grad, a.grad, rtol=0, atol=0)
    for (name, p), (_, q) in zip(reference.named_parameters(), model.named_parameters()):
        if p.grad is None: assert q.grad is None, name
        else: torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0, msg=name)
    assert any(row[0] == "pack" for row in rows) and any(row[0] == "unpack" for row in rows)
    assert all(row[1] == (mode != "blocking") for row in rows)
    assert all(row[2].type == row[3].type == "cpu" for row in rows)
    rows.clear(); model.eval()
    with torch.no_grad(): model(x, t, text, y_mask=mask)
    assert not rows
    rows.clear(); model.train(); model.activation_checkpointing = "none"
    model(x, t, text, y_mask=mask).x.sum().backward()
    assert not rows


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("mode", ["blocking", "pinned", "both"])
@pytest.mark.parametrize("stratified", [False, True])
def test_actual_mnt_gas_updates_and_checkpoint_resume(tmp_path, monkeypatch, method, mode, stratified):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial, data, root = setup(tmp_path, monkeypatch, "pre_encoded_cache"); initial.cleanup()
    cls = FullParameterTrainer if method == "full_finetune" else LoRATrainer
    args = dict(model_path=str(root), device="cpu", weight_dtype="fp32", training_dtype="fp32",
                mixed_precision=False, attention_backend="native")
    run = dict(num_epochs=2, total_steps=4, batch_size=1, multi_noise_timesteps=2,
               multi_noise_mode="shared", gradient_accumulation_steps=2, optimizer_type="adamw",
               save_every_n_steps=2, max_optimizer_saves_to_keep=3, sample_every_n_steps=0,
               enable_bucketing=False, base_resolutions=[32], text_encoding_mode="pre_encoded_cache",
               latent_encoding_mode="onthefly_gpu")
    tensors, losses = [], []
    for setting in ("off", mode):
        torch.manual_seed(17)
        owner = cls(**args, output_dir=str(tmp_path/setting/"run"),
            train_config=dict(seed=17, gradient_checkpointing=True, text_encoding_mode="pre_encoded_cache", stratified_timesteps=stratified, **options(setting)))
        loss = []
        def progress(**event):
            if event.get("phase") == "training": loss.append(event["loss"])
        try:
            owner.train([data], **run, progress_callback=progress)
            tensors.append({k:v.clone() for k,v in owner.transformer.state_dict().items()})
            losses.append(loss)
            checkpoint = owner.output_dir/"run_step_000002.safetensors"
            assert checkpoint.is_file()
            assert checkpoint.with_name(checkpoint.stem+"_optimizer.pt").is_file()
            assert checkpoint.with_name(checkpoint.stem+"_state.json").is_file()
        finally: owner.cleanup()
        if setting != "off":
            resumed = cls(**args, output_dir=str(tmp_path/"resume"/"run"), resume_from_checkpoint=str(checkpoint),
                train_config=dict(seed=17, gradient_checkpointing=True, text_encoding_mode="pre_encoded_cache", stratified_timesteps=stratified, **options(setting)))
            try:
                resumed.train([data], **run)
                for k,v in resumed.transformer.state_dict().items():
                    torch.testing.assert_close(v, tensors[-1][k], rtol=0, atol=3e-8 if method == "full_finetune" else 0)
            finally: resumed.cleanup()
    assert losses[0] == losses[1]
    for k in tensors[0]: torch.testing.assert_close(tensors[0][k], tensors[1][k], rtol=0, atol=0)


@pytest.mark.parametrize("method", ["full_finetune", "lora"])
@pytest.mark.parametrize("mode", ["off", "blocking", "pinned", "both"])
def test_public_config_defaults_and_roundtrip(tmp_path, method, mode):
    import yaml
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.loader import save_model
    model,cfg,_ = fixture(); root=save_model(model,cfg,tmp_path/"iris.safetensors")
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=4,**options(mode))
    gen=TrainingConfigGenerator()
    generate=gen.generate_lora_config if method == "lora" else gen.generate_full_finetune_config
    process=yaml.safe_load(generate(request.model_dump(),run_name="offload",base_model_path=str(root),
        output_dir=str(tmp_path/"out"),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))["config"]["process"][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    published=yaml.safe_load((Path(__file__).parents[2]/"openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    for key,value in options(mode).items():
        assert restored[key] == process["train"][key] == value
        assert published[key]["default"] == TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]


@pytest.mark.parametrize("key", ["cpu_offload_checkpointing", "async_cpu_offload_checkpointing"])
def test_raw_invalid_flag_refused_before_load(key):
    from core.models.iris_3b.training_contract import validate_training_options
    for value in (None, "true", 1):
        with pytest.raises(ValueError, match="boolean"): validate_training_options({key:value})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="physical CUDA transfers required")
@pytest.mark.parametrize("mode", ["blocking", "pinned"])
def test_physical_checkpoint_input_cpu_storage(monkeypatch, mode):
    model, _, _ = fixture(); model = model.cuda().train()
    reference = deepcopy(model)
    for item in (model, reference):
        item.activation_checkpointing = "full"
        configure(item, options(mode if item is model else "off"))
    rows = trace_storage(monkeypatch)
    x,t,text,mask = [value.cuda() for value in inputs()]
    a,b=x.clone().requires_grad_(),x.clone().requires_grad_()
    left=reference(a,t,text,y_mask=mask).x
    left.square().mean().backward()
    right=model(b,t,text,y_mask=mask).x
    right.square().mean().backward();torch.cuda.synchronize()
    torch.testing.assert_close(right,left,rtol=0,atol=0)
    torch.testing.assert_close(b.grad,a.grad,rtol=0,atol=0)
    for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
        if p.grad is None: assert q.grad is None,name
        else: torch.testing.assert_close(q.grad,p.grad,rtol=0,atol=0,msg=name)
    copies=[row for row in rows if row[0]=="pack" and row[2].type=="cuda"]
    assert copies and all(row[3].type=="cpu" for row in copies)
    if mode=="pinned": assert all(row[4] for row in copies)
    assert any(row[0]=="unpack" and row[3].type=="cuda" for row in rows)
