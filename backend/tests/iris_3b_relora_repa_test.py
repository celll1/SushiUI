"""ReLoRA owns REPA projector updates/state without resetting them at merges."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from core.training.relora_trainer import ReLoRATrainer
from core.training.repa import repa_sidecar_path
from core.models.iris_3b.loader import save_model
from core.models.iris_3b.residual_unet import stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_rewiring_test import fixture
from iris_3b_repa_test import Teacher


@pytest.mark.parametrize("hybrid,depth",[(False,1),(False,3),(True,1),(True,3)])
def test_actual_repa_merge_mnt_and_continuation(tmp_path,monkeypatch,hybrid,depth):
    initial,data,_=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    initial.cleanup()
    data.items=data.items*4
    model,cfg,spec=fixture()
    root=save_model(model,cfg,tmp_path/"native.safetensors")
    if hybrid:
        spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    from core.training import repa
    monkeypatch.setattr(repa,"assert_repa_teacher_fixed_resolution",lambda *a,**k:16)
    monkeypatch.setattr(repa,"load_repa_encoder",lambda *a,**k:(Teacher(),3,16))
    monkeypatch.setattr(ReLoRATrainer,"_refuse_unsupported_relora",staticmethod(lambda _:None))
    merge=ReLoRATrainer.perform_merge_reinit_cycle
    merges=[]
    def cycle(owner,*args):
        weights=deepcopy(owner.repa_projector.state_dict())
        states={param:deepcopy(owner.optimizer.state[param]) for param in owner.repa_projector.parameters()}
        result=merge(owner,*args)
        for name,value in owner.repa_projector.state_dict().items():
            torch.testing.assert_close(value,weights[name],rtol=0,atol=0)
        for param,state in states.items():
            for key,value in state.items():
                torch.testing.assert_close(owner.optimizer.state[param][key],value,rtol=0,atol=0)
        merges.append(owner.merge_count)
        return result
    monkeypatch.setattr(ReLoRATrainer,"perform_merge_reinit_cycle",cycle)
    arguments=dict(model_path=str(root),device="cpu",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",lora_rank=4,lora_alpha=6,
        relora_merge_every=2,restart_warmup_steps=2,learning_rate=.0003,
        train_config=dict(seed=17,gradient_checkpointing=True,cpu_offload_checkpointing=True,
            text_encoding_mode="pre_encoded_cache",dit_rewiring_mode="configure",dit_rewiring_spec=spec,
            repa_enable=True,repa_encoder_source="siglip2",repa_siglip2_repo="tiny-test",
            repa_align_depth=depth,repa_encoder_resolution=16,repa_weight=.6,repa_proj_lr_factor=2.))
    train=dict(num_epochs=10,total_steps=8,batch_size=1,multi_noise_timesteps=2,
        multi_noise_mode="shared",optimizer_type="adamw",save_every_n_steps=2,sample_every_n_steps=0,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,enable_bucketing=False,
        base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
    owner=ReLoRATrainer(**arguments,output_dir=str(tmp_path/"run"))
    resumed=None
    before=deepcopy(owner.repa_projector.state_dict())
    try:
        owner.train([data],**train)
        assert owner.merge_count==4 and merges==[1,2,3,4]
        assert any(not torch.equal(value,owner.repa_projector.state_dict()[name]) for name,value in before.items())
        assert all(param.grad is None for param in owner.repa_encoder.parameters())
        groups=[group for group in owner.optimizer.param_groups if group.get("component")=="repa_projector"]
        assert len(groups)==1 and {id(param) for param in groups[0]["params"]}=={id(param) for param in owner.repa_projector.parameters()}
        weights=[deepcopy(module.state_dict()) for module in (owner.transformer,owner.repa_projector)]
        optimizer=deepcopy(owner.optimizer.state_dict())
        rng=torch.get_rng_state().clone()
        scheduler=owner.lr_scheduler.last_epoch
        path=owner.output_dir/"run_step_000006.safetensors"
        from core.models.iris_3b.relora_bundle import validate_bundle
        record=validate_bundle(path)
        assert record["repa"] and Path(repa_sidecar_path(path)).name in record["files"]
        resumed=ReLoRATrainer(**arguments,output_dir=str(tmp_path/"resume"/"run"),resume_from_checkpoint=str(path))
        from safetensors.torch import load_file
        saved=load_file(repa_sidecar_path(path))
        for name,value in resumed.repa_projector.state_dict().items():
            torch.testing.assert_close(value,saved[name],rtol=0,atol=0)
        resumed.train([data],**train)
        assert torch.equal(rng,torch.get_rng_state())
        assert resumed.merge_count==4 and resumed.lr_scheduler.last_epoch==scheduler
        for module,reference in zip((resumed.transformer,resumed.repa_projector),weights):
            for name,value in module.state_dict().items():
                torch.testing.assert_close(value,reference[name],rtol=2e-5,atol=1e-6)
        current=resumed.optimizer.state_dict()
        assert current["param_groups"]==optimizer["param_groups"]
        assert current["state"].keys()==optimizer["state"].keys()
        for index,state in current["state"].items():
            for name,value in state.items():
                expected=optimizer["state"][index][name]
                if torch.is_tensor(value):
                    torch.testing.assert_close(value,expected,rtol=2e-5,atol=1e-6)
                else:
                    assert value==expected
    finally:
        for active in (resumed,owner):
            if active is not None:
                active.cleanup()
    assert not torch.cuda.is_initialized()
