"""Public Iris TE LoRA through shared training, previews and latest continuation."""
from copy import deepcopy
import pytest
import torch
from core.training.lora_trainer import LoRATrainer
from iris_3b_full_text_training_test import setup, train
from iris_3b_full_trainer_test import cpu_threads


def construct(root, output, mode, denoiser=True, algorithm="lora", decompose=False, **config):
    return LoRATrainer(model_path=root, output_dir=str(output), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", mixed_precision=False, attention_backend="native",
        adapter_algorithm=algorithm, weight_decompose=decompose,
        lora_rank=4, lora_alpha=6, train_unet=denoiser, train_text_encoder=True, text_encoder_lr=.0003,
        train_config=dict(seed=17, text_encoding_mode=mode, text_encoder_lr=.0003, train_adapter=False,
                          cfg_uncond_drop_rate=0., gradient_checkpointing=True) | config)


def verify_lifecycle(tmp_path, monkeypatch, mode, denoiser, mnt, gas, algorithm="lora", decompose=False):
    root, data = setup(tmp_path, monkeypatch)
    expected = construct(root, tmp_path / "reference", mode, denoiser, algorithm, decompose)
    owner = resumed = None
    try:
        train(expected, data, 4, mode, mnt, gas)
        expected_rng = torch.get_rng_state().clone()
        owner = construct(root, tmp_path / "run", mode, denoiser, algorithm, decompose)
        before = {name: {key: value.clone() for key,value in layer.branch_tensors().items()}
                  for name,layer in owner.lora_layers.items()}
        dit_before = {key: value.clone() for key,value in owner.transformer.state_dict().items()}
        calls = []
        native_encode = owner.iris_3b_encoder.encode_training
        def encode(prompts):
            encoded = native_encode(prompts)
            calls.append(encoded.embeddings.requires_grad)
            return encoded
        monkeypatch.setattr(owner.iris_3b_encoder, "encode_training", encode)
        train(owner, data, 2, mode, mnt, gas)
        assert owner._text_encoding_mode == "onthefly_gpu"
        assert calls and all(calls)
        assert any(not torch.equal(before[name][key],value)
                   for name,layer in owner.lora_layers.items() if name.startswith("lora_te1_")
                   for key,value in layer.branch_tensors().items())
        if not denoiser:
            assert all(torch.equal(value,owner.transformer.state_dict()[key]) for key,value in dit_before.items())
        groups = {group["component"]:group for group in owner.optimizer.param_groups}
        assert set(groups) == ({"unet","text_encoder_1"} if denoiser else {"text_encoder_1"})
        assert groups["text_encoder_1"]["lr"] == pytest.approx(.0003)
        assert list(owner.output_dir.rglob("step_*_sample_*.webp"))
        assert owner.text_encoder.training and owner.text_encoder.is_gradient_checkpointing
        from core.models.iris_3b.loader import load_components
        from core.models.iris_3b.lora import generation_adapters
        checkpoint = owner.output_dir / f"{owner.run_name}_step_000002.safetensors"
        loaded = load_components(root,dtype=torch.float32)
        was_training = owner.text_encoder.training
        try:
            owner.text_encoder.eval()
            expected_text = owner.iris_3b_encoder.encode(["red fox"]).embeddings
            with generation_adapters(loaded["transformer"],[dict(path=str(checkpoint),strength=1.)],
                                     decoder=loaded["text_encoder"].decoder,resolve_path=lambda path:path):
                actual_text = loaded["text_encoder"].encode(["red fox"]).embeddings
                torch.testing.assert_close(actual_text,expected_text,rtol=2e-5,atol=2e-6)
        finally:
            owner.text_encoder.train(was_training)
        resumed = LoRATrainer(model_path=root, output_dir=str(owner.output_dir), device="cpu",
            weight_dtype="fp32", training_dtype="fp32", mixed_precision=False, attention_backend="native",
            adapter_algorithm=algorithm, weight_decompose=decompose,
            lora_rank=4, lora_alpha=6, train_unet=denoiser, train_text_encoder=True, text_encoder_lr=.0003,
            resume_from_checkpoint="latest", train_config=deepcopy(owner.config))
        for name,layer in owner.lora_layers.items():
            for key,value in layer.branch_tensors().items():
                torch.testing.assert_close(resumed.lora_layers[name].branch_tensors()[key],value,rtol=0,atol=0)
        train(resumed, data, 4, mode, mnt, gas)
        assert torch.equal(expected_rng, torch.get_rng_state())
        for name,layer in expected.lora_layers.items():
            for key,value in layer.branch_tensors().items():
                torch.testing.assert_close(resumed.lora_layers[name].branch_tensors()[key],value,rtol=2e-5,atol=1e-6)
        assert {float(state["step"]) for state in resumed.optimizer.state.values()} == {float(4 // gas)}
    finally:
        for current in (resumed, owner, expected):
            if current is not None:
                current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("mode", ["onthefly_gpu", "pre_encoded_cache", "cpu_prefetch", "swap_onthefly"])
@pytest.mark.parametrize("denoiser,mnt,gas", [(True, 1, 1), (False, 2, 2)])
def test_actual_lora_te_updates_preview_save_latest_and_rng_continuation(tmp_path, monkeypatch, mode, denoiser, mnt, gas):
    verify_lifecycle(tmp_path,monkeypatch,mode,denoiser,mnt,gas)


@pytest.mark.parametrize("algorithm,decompose", [("loha",False),("lokr",False),("lora",True),("loha",True),("lokr",True)])
def test_public_decoder_adapter_families_latest_continuation(tmp_path, monkeypatch, algorithm, decompose):
    verify_lifecycle(tmp_path,monkeypatch,"onthefly_gpu",False,2,2,algorithm,decompose)


def test_config_only_te_selection_reaches_live_training(tmp_path, monkeypatch):
    root,data = setup(tmp_path,monkeypatch)
    owner = LoRATrainer(model_path=root,output_dir=str(tmp_path/"config-only"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",
        lora_rank=4,lora_alpha=6,train_unet=False,train_text_encoder=False,
        train_config=dict(train_unet=False,train_text_encoder=True,train_adapter=False,
                          text_encoding_mode="pre_encoded_cache",gradient_checkpointing=True,seed=17))
    try:
        assert owner.train_text_encoder
        assert owner.lora_layers and all(name.startswith("lora_te1_") for name in owner.lora_layers)
        before = {name:{key:value.clone() for key,value in layer.branch_tensors().items()}
                  for name,layer in owner.lora_layers.items()}
        train(owner,data,2,"pre_encoded_cache",1,1)
        assert owner._text_encoding_mode == "onthefly_gpu"
        assert any(not torch.equal(before[name][key],value) for name,layer in owner.lora_layers.items()
                   for key,value in layer.branch_tensors().items())
    finally:
        owner.cleanup()


@pytest.mark.parametrize("method", ["lora", "full_finetune"])
@pytest.mark.parametrize("text_lr,component_lr", [(None,None),(.0003,None),(.0003,0.),(.0003,.0007)])
def test_decoder_component_lr_precedence_and_explicit_zero(tmp_path, monkeypatch, method, text_lr, component_lr):
    root,data = setup(tmp_path,monkeypatch)
    from core.training.full_parameter_trainer import FullParameterTrainer
    cls = LoRATrainer if method == "lora" else FullParameterTrainer
    extra = dict(lora_rank=4,lora_alpha=6) if method == "lora" else {}
    owner = cls(model_path=root,output_dir=str(tmp_path/"lr"),device="cpu",weight_dtype="fp32",
        training_dtype="fp32",mixed_precision=False,attention_backend="native",train_unet=False,
        train_text_encoder=True,text_encoder_lr=text_lr,text_encoder_1_lr=component_lr,
        train_config=dict(train_adapter=False,cfg_uncond_drop_rate=0.,seed=17),**extra)
    try:
        before = {key:value.clone() for key,value in owner.text_encoder.state_dict().items()}
        train(owner,data,2,"onthefly_gpu",1,1)
        expected = component_lr if component_lr is not None else text_lr if text_lr is not None else owner.learning_rate
        group = next(group for group in owner.optimizer.param_groups if group["component"] == "text_encoder_1")
        assert group["lr"] == pytest.approx(expected)
        if expected == 0:
            assert all(torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in before.items())
        else:
            assert any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in before.items())
    finally:
        owner.cleanup()


@pytest.mark.parametrize("sigma_schedule", [False, True])
def test_lora_decoder_with_guidance_and_live_sigma_null(tmp_path, monkeypatch, sigma_schedule):
    root,data = setup(tmp_path,monkeypatch)
    owner = construct(root,tmp_path/"guided","onthefly_gpu",False,
        qwen_guidance_loss_weight=.6,qwen_guidance_loss_mix_mode="stochastic",
        qwen_cfg_null_sigma_schedule=sigma_schedule,cfg_uncond_drop_rate=1. if sigma_schedule else .3,
        cfg_uncond_drop_per_mnt=sigma_schedule)
    try:
        before = {name:{key:value.clone() for key,value in layer.branch_tensors().items()}
                  for name,layer in owner.lora_layers.items()}
        calls = []
        native = owner.iris_3b_encoder.encode_training
        def encode(prompts):
            result = native(prompts)
            calls.append((tuple(prompts),result.embeddings.requires_grad))
            return result
        monkeypatch.setattr(owner.iris_3b_encoder,"encode_training",encode)
        train(owner,data,4,"onthefly_gpu",2,2)
        assert calls and all(grad for _,grad in calls)
        if sigma_schedule:
            assert any(prompts == ("",) for prompts,_ in calls)
        assert any(not torch.equal(before[name][key],value) for name,layer in owner.lora_layers.items()
                   for key,value in layer.branch_tensors().items())
    finally:
        owner.cleanup()
