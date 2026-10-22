"""Iris checkpoint cadence follows actual epoch/MNT boundaries."""
import json
import pytest
import torch
from safetensors import safe_open
from iris_3b_full_trainer_test import setup, cpu_threads

@pytest.mark.parametrize("method", ["full", "lora"])
@pytest.mark.parametrize("mnt", [1, 2])
@pytest.mark.parametrize("unit", ["steps", "epochs"])
def test_real_checkpoint_cadence_retention_and_output_precision(tmp_path,monkeypatch,method,mnt,unit):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    original,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    # Three actual batches: epoch saves must not use the nominal item count.
    data.items=[dict(data.items[0],caption=f"fox {index}") for index in range(3)]
    kind=FullParameterTrainer if method=="full" else LoRATrainer
    owner=kind(model_path=str(root),output_dir=str(tmp_path/"cadence"),run_name="iris-cadence",device="cpu",weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",output_dtype="bf16",mixed_precision=False,attention_backend="native",train_config=dict(seed=17,text_encoding_mode="pre_encoded_cache"))
    writes=[]
    original_save=owner.save_checkpoint
    def save(step,epoch):
        writes.append((step,epoch))
        return original_save(step,epoch)
    monkeypatch.setattr(owner,"save_checkpoint",save)
    try:
        owner.train([data],num_epochs=4,total_steps=12*mnt,batch_size=1,save_every_n_steps=2*mnt,save_every_n_epochs=2 if unit=="epochs" else 0,max_step_saves_to_keep=3,max_optimizer_saves_to_keep=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",multi_noise_timesteps=mnt)
        expected=[6*mnt,12*mnt] if unit=="epochs" else [n*mnt for n in (2,4,6,8,10,12)]
        assert [step for step,epoch in writes]==expected
        if unit=="epochs":
            assert [epoch for step,epoch in writes]==[1,3]
        weights=sorted(owner.output_dir.glob("iris-cadence_step_*.safetensors"))
        assert [int(p.stem.rsplit("_",1)[1]) for p in weights]==expected[-3:]
        optimizers=list(owner.output_dir.glob("*_optimizer.pt"))
        assert len(optimizers)==1 and f"{12*mnt:06d}" in optimizers[0].name
        for path in weights:
            with safe_open(str(path),framework="pt") as f:
                tensors=[f.get_tensor(key) for key in f.keys()]
                assert tensors and all(torch.isfinite(t).all() for t in tensors)
                expected_dtype=torch.bfloat16 if method=="full" else torch.float32
                assert all(t.dtype==expected_dtype for t in tensors if t.is_floating_point())
            state=json.loads(path.with_name(path.stem+"_state.json").read_text())
            assert state["global_step"]==int(path.stem.rsplit("_",1)[1])
    finally:
        owner.cleanup()

@pytest.mark.parametrize("limit", [2,7])
def test_epoch_interval_still_saves_partial_final_pass(tmp_path,monkeypatch,limit):
    owner,data,_=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    data.items=[dict(data.items[0],caption=f"fox {i}") for i in range(3)]
    writes=[];original=owner.save_checkpoint
    def save(step,epoch):
        writes.append(step)
        return original(step,epoch)
    monkeypatch.setattr(owner,"save_checkpoint",save)
    try:
        owner.train([data],num_epochs=4,total_steps=limit,batch_size=1,save_every_n_steps=1,save_every_n_epochs=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        assert writes==([2] if limit==2 else [6,7])
        assert (owner.output_dir/f"run_step_{limit:06d}.safetensors").is_file()
    finally:
        owner.cleanup()
