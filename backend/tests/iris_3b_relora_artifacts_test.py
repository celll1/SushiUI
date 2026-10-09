"""ReLoRA Iris merged-base export before public resume enablement."""
from copy import deepcopy
import json

import pytest
import torch
from safetensors import safe_open

from iris_3b_full_trainer_test import setup,cpu_threads
from core.training.relora_trainer import ReLoRATrainer
from core.models.iris_3b.loader import load_model
from core.models.iris_3b.relora_artifacts import META_BASE,resolve_base,native_base,write_base
from core.models.iris_3b.lora import generation_adapters
from core.adapters import AdapterIncompatible


@pytest.mark.parametrize("unit",["steps","epochs"])
def test_actual_relora_merge_exports_complete_base_and_adapter(tmp_path,monkeypatch,unit):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    owner=ReLoRATrainer(model_path=str(root),output_dir=str(tmp_path/"relora_run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",lora_rank=4,lora_alpha=6,relora_merge_every=1,
        relora_merge_unit=unit,restart_warmup_steps=0,train_config={"seed":17})
    try:
        owner.train([data],num_epochs=3,total_steps=3,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        assert owner.merge_count==(3 if unit=="steps" else 2)
        path=owner.output_dir/"relora_run_step_000003.safetensors"
        with safe_open(str(path),framework="pt",device="cpu") as handle:metadata=handle.metadata()
        base_path=resolve_base(path,metadata)
        from core.training.base_trainer import _list_checkpoint_entries,_checkpoint_member_files
        assert base_path not in _list_checkpoint_entries(owner.output_dir)
        assert base_path in _checkpoint_member_files(path)
        loaded,cfg=load_model(base_path,dtype=torch.float32)
        assert not any("lora_" in key for key in loaded.state_dict())
        x=torch.randn(1,3,32,32);time=torch.tensor([400.])
        text=owner.iris_3b_encoder.encode(["red fox"])
        inputs=(x,time,text.embeddings);kwargs={"y_mask":text.mask}
        with generation_adapters(loaded,[{"path":str(path)}],resolve_path=str):
            torch.testing.assert_close(loaded(*inputs,**kwargs).x,owner.transformer(*inputs,**kwargs).x,rtol=1e-6,atol=1e-7)
        wrong,_=load_model(root,dtype=torch.float32)
        original_wrong={name:module for name,module in wrong.named_modules()}
        with pytest.raises(AdapterIncompatible,match="recorded merged base"):
            with generation_adapters(wrong,[{"path":str(path)}],resolve_path=str):pass
        assert all(dict(wrong.named_modules())[name] is module for name,module in original_wrong.items())
        from core.training.lora_trainer import resolve_lora_resume_checkpoint
        assert resolve_lora_resume_checkpoint(owner,"latest")==path
        original={name:module for name,module in owner.transformer.named_modules()}
        def fail(*a,**kw):raise RuntimeError("disk full")
        monkeypatch.setattr("core.models.iris_3b.loader.save_model",fail)
        with pytest.raises(RuntimeError,match="disk full"):write_base(owner,tmp_path/"failure.safetensors",3,2)
        assert all(dict(owner.transformer.named_modules())[name] is module for name,module in original.items())
        assert not list(tmp_path.glob("*.tmp"))
        bad=dict(metadata);record=json.loads(metadata[META_BASE]);record["file"]="../outside_relora_base.safetensors"
        bad[META_BASE]=json.dumps(record)
        with pytest.raises(ValueError,match="sibling"):resolve_base(path,bad)
        with base_path.open("ab") as handle:handle.write(b"corrupted")
        with pytest.raises(ValueError,match="SHA-256 mismatch"):resolve_base(path,metadata)
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


def test_public_relora_remains_gated_until_resume_and_generation_preflight():
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    assert "relora" in TRAINING_UNSUPPORTED["iris_3b"]


@pytest.mark.parametrize("key,value",[("schema_version",True),("schema_version",2),
    ("step",-1),("epoch",True),("completed_merges",-1),("file","C:/x_relora_base.safetensors"),
    ("file","x\\y_relora_base.safetensors"),("sha256","x"*64)])
def test_invalid_base_record_refuses_before_opening_files(tmp_path,key,value):
    record={"schema_version":1,"file":"x_relora_base.safetensors","sha256":"a"*64,
            "completed_merges":0,"step":1,"epoch":0}
    record[key]=value
    with pytest.raises(ValueError):resolve_base(tmp_path/"adapter.safetensors",{META_BASE:json.dumps(record)})
