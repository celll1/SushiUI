"""Merged decoder companions and coupled ReLoRA base identity."""
from types import SimpleNamespace
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from iris_3b_full_text_training_test import setup, train
from iris_3b_lora_text_training_test import construct
from iris_3b_full_trainer_test import cpu_threads
from core.training.relora_utils import merge_lora_into_base, reinitialize_lora
from core.models.iris_3b.relora_artifacts import write_base, resolve_base, native_base
from core.models.iris_3b.loader import load_components
from core.models.iris_3b.lora import generation_adapters, validate_text_adapter_resume
from core.adapters import AdapterIncompatible


def merged_owner(tmp_path, monkeypatch, denoiser):
    root,data = setup(tmp_path,monkeypatch)
    owner = construct(root,tmp_path/"run","onthefly_gpu",denoiser)
    train(owner,data,2,"onthefly_gpu",1,1)
    before = {key:value.clone() for key,value in owner.text_encoder.state_dict().items()}
    assert merge_lora_into_base(owner.lora_layers) == len(owner.lora_layers)
    reinitialize_lora(owner.lora_layers)
    owner.merge_count = 1
    owner.optimizer.zero_grad(set_to_none=True)
    from core.models.iris_3b.runtime import training_loss
    encoded = owner.iris_3b_encoder.encode_training(["red fox","blue dog"])
    loss = training_loss(owner.transformer,owner.iris_3b_config,torch.zeros(2,3,8,12),
                         encoded.embeddings,encoded.mask,noise=torch.ones(2,3,8,12),
                         timestep_idx=torch.tensor([250,750])).loss
    loss.backward()
    owner.optimizer.step()
    assert any(layer.lora_up.weight.abs().any() for name,layer in owner.lora_layers.items()
               if name.startswith("lora_te1_"))
    assert any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in before.items())
    owner.text_encoder.eval()
    owner.transformer.eval()
    return owner,root


@pytest.mark.parametrize("denoiser", [False, True])
def test_merged_decoder_companion_restore_and_adapter_generation(tmp_path, monkeypatch, denoiser):
    owner,root = merged_owner(tmp_path,monkeypatch,denoiser)
    try:
        path = owner.output_dir/"merged.safetensors"
        record = write_base(owner,path,2,1)
        owner.adapter._relora_base_record = record
        try:
            owner.adapter.save_checkpoint(owner.lora_layers,2,1,path)
        finally:
            del owner.adapter._relora_base_record
        with safe_open(path,framework="pt") as handle:
            metadata = handle.metadata()
        base_path = resolve_base(path,metadata)
        loaded = load_components(base_path,dtype=torch.float32)
        expected = owner.iris_3b_encoder.encode(["red fox"])
        current = loaded["text_encoder"].encode(["red fox"])
        with native_base(owner.text_encoder):
            expected_base = owner.iris_3b_encoder.encode(["red fox"])
        torch.testing.assert_close(current.embeddings,expected_base.embeddings,rtol=0,atol=0)
        assert not torch.equal(expected_base.embeddings,expected.embeddings)
        assert loaded["text_encoder"].decoder._iris_relora_base_sha256 == record["sha256"]
        assert not any("lora_" in key or "original_module" in key for key in loaded["text_encoder"].decoder.state_dict())
        resume = SimpleNamespace(text_encoder=loaded["text_encoder"].decoder,lora_layers=owner.lora_layers)
        validate_text_adapter_resume(resume,metadata,load_file(path))
        with generation_adapters(loaded["transformer"],[dict(path=str(path),strength=1.)],
                                 decoder=loaded["text_encoder"].decoder,resolve_path=lambda p:p):
            actual = loaded["text_encoder"].encode(["red fox"])
            torch.testing.assert_close(actual.embeddings,expected.embeddings,rtol=2e-5,atol=2e-6)
            pixels,time = torch.zeros(1,3,8,12),torch.tensor([500.])
            with torch.no_grad():
                reference_pixels = owner.transformer(pixels,time,expected.embeddings,y_mask=expected.mask).x
                actual_pixels = loaded["transformer"](pixels,time,actual.embeddings,y_mask=actual.mask).x
            torch.testing.assert_close(actual_pixels,reference_pixels,rtol=2e-5,atol=2e-6)
        fresh = load_components(root,dtype=torch.float32)
        with pytest.raises(AdapterIncompatible,match="recorded merged decoder base"):
            with generation_adapters(loaded["transformer"],[dict(path=str(path))],
                                     decoder=fresh["text_encoder"].decoder,resolve_path=lambda p:p):
                pass
        resume.text_encoder = fresh["text_encoder"].decoder
        with pytest.raises(ValueError,match="recorded merged decoder base"):
            validate_text_adapter_resume(resume,metadata,load_file(path))
    finally:
        owner.cleanup()


def test_base_writer_failure_restores_both_adapter_trees(tmp_path, monkeypatch):
    owner,_ = merged_owner(tmp_path,monkeypatch,True)
    try:
        before = [dict(module.named_modules()) for module in (owner.transformer,owner.text_encoder)]
        def fail(model,cfg,path,**kwargs):
            assert not any("lora_" in key or "original_module" in key for key in model.state_dict())
            assert kwargs["text_decoder"] is not None
            assert not any("lora_" in key or "original_module" in key for key in kwargs["text_decoder"][0])
            raise RuntimeError("base write failed")
        monkeypatch.setattr("core.models.iris_3b.loader.save_model",fail)
        with pytest.raises(RuntimeError,match="base write failed"):
            write_base(owner,owner.output_dir/"broken.safetensors",2,1)
        for module,slots in zip((owner.transformer,owner.text_encoder),before):
            assert all(dict(module.named_modules())[key] is value for key,value in slots.items())
        assert not list(owner.output_dir.glob("broken*"))
    finally:
        owner.cleanup()


def test_frozen_learned_decoder_retained_in_later_relora_base(tmp_path, monkeypatch):
    owner,_ = merged_owner(tmp_path,monkeypatch,False)
    try:
        first = write_base(owner,owner.output_dir/"first.safetensors",2,1)
        loaded = load_components(owner.output_dir/first["file"],dtype=torch.float32)
        frozen = SimpleNamespace(transformer=loaded["transformer"],iris_3b_config=loaded["config"],
            iris_3b_encoder=loaded["text_encoder"],lora_layers={},merge_count=2)
        second = write_base(frozen,owner.output_dir/"second.safetensors",4,1)
        restored = load_components(owner.output_dir/second["file"],dtype=torch.float32)
        for key,value in loaded["text_encoder"].decoder.state_dict().items():
            assert torch.equal(value,restored["text_encoder"].decoder.state_dict()[key])
    finally:
        owner.cleanup()
