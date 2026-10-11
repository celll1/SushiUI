"""REPA on residual/hybrid Iris uses restored image grids and trainable projectors."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from iris_3b_rewiring_test import fixture,cpu_only,cpu_threads
from core.models.iris_3b.residual_unet import restore_topology,stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.training import validate_training_features
from core.training.arch.iris_3b import Iris3BArchHandler
from core.training.repa import RepaProjector,repa_sidecar_path


class Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor=torch.nn.Parameter(torch.ones(1),requires_grad=False)
    def forward(self,*,pixel_values):
        grid=torch.arange(1,13,device=pixel_values.device,dtype=pixel_values.dtype).reshape(1,4,3)
        return SimpleNamespace(last_hidden_state=grid.expand(pixel_values.shape[0],-1,-1))


def targets(batch,height,width):
    grid=torch.arange(1,13,dtype=torch.float32).reshape(1,2,2,3).permute(0,3,1,2)
    return F.interpolate(grid,size=(height,width),mode="bilinear",align_corners=False).flatten(2).transpose(1,2).expand(batch,-1,-1)


@pytest.mark.parametrize("hybrid", [False,True])
@pytest.mark.parametrize("depth", [0,1,2,3])
@pytest.mark.parametrize("checkpoint", ["none","full"])
def test_restored_tap_loss_and_all_gradients_match_block_output_oracle(hybrid,depth,checkpoint):
    from iris_3b_training_test import fixture as training_fixture
    owner,ctx,_,_=training_fixture()
    model,cfg,spec=fixture()
    if hybrid:
        spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    validate_training_features(dict(dit_rewiring_spec=spec,repa_enable=True),"iris_3b")
    restore_topology(model,spec)
    model.train();model.activation_checkpointing=checkpoint
    model._repa_tap_depth=depth
    owner.transformer=model;owner.iris_3b_config=cfg
    ctx.latents=torch.randn(2,3,16,24)
    ctx.repa_pixels=ctx.latents.detach().clone()
    owner._active_mnt_noise=torch.randn_like(ctx.latents)
    owner.repa_enable=True;owner.repa_weight=.6;owner.repa_size=16
    owner.repa_encoder=Teacher();owner.repa_projector=RepaProjector(cfg.model.hidden_size,3,hidden=16)
    owner._ensure_repa_on_device=lambda:None
    metrics=[];owner.log_extra_metric=lambda *value:metrics.append(value)
    reference=deepcopy(model);projector=deepcopy(owner.repa_projector)
    raw=[]
    handle=reference.blocks[depth].register_forward_hook(lambda module,args,output:raw.append(output[0]))
    count=cfg.flow.num_train_timesteps
    base=1-torch.linspace(1.,.001,count,dtype=torch.float64)
    shifted=cfg.flow.shift*base/(1+(cfg.flow.shift-1)*base)
    indices=(ctx.timesteps*count).long()
    sigma=shifted.float()[indices].reshape(2,1,1,1)
    noisy=(1-sigma)*ctx.latents+sigma*owner._active_mnt_noise
    time=(shifted*count).long()[indices].float()
    try:
        prediction=reference(noisy,time,ctx.text_embeddings,y_mask=ctx.attention_mask).x
    finally:
        handle.remove()
    assert len(raw)==1
    tap=raw[0]
    if depth in (1,2):
        assert tap.shape[1]==6
        tap=F.interpolate(tap.transpose(1,2).reshape(2,-1,2,3),size=(4,6),
                          mode="bilinear",align_corners=False).flatten(2).transpose(1,2)
    else:
        assert tap.shape[1]==24
    projected=F.normalize(projector(tap).float(),dim=-1)
    expected_repa=1-(projected*F.normalize(targets(2,4,6),dim=-1)).sum(-1).mean()
    expected_pred=(prediction-(owner._active_mnt_noise-ctx.latents)).square().mean()
    expected=expected_pred+.6*expected_repa
    expected.backward()
    actual=Iris3BArchHandler().train_step(owner,ctx)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.backward()
    for left,right in [(model,reference),(owner.repa_projector,projector)]:
        for (name,a),(_,b) in zip(left.named_parameters(),right.named_parameters()):
            assert (a.grad is None)==(b.grad is None),name
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7,msg=name)
    assert metrics[0][0]=="repa_loss"
    assert metrics[0][1]==pytest.approx(float(expected_repa.detach()),abs=1e-7)
    assert all(p.grad is None for p in owner.repa_encoder.parameters())


@pytest.mark.parametrize("method,hybrid", [("full",False),("lora",False),("full",True)])
@pytest.mark.parametrize("depth", [0,1,3])
@pytest.mark.parametrize("resume", ["path","latest"])
def test_shared_train_projector_group_sidecar_and_optimizer_resume(tmp_path,monkeypatch,method,hybrid,depth,resume,partition_options=None):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training import repa
    from core.models.iris_3b.loader import save_model
    original,data,_=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    original.cleanup()
    model,cfg,spec=fixture()
    source=save_model(model,cfg,tmp_path/"native.safetensors")
    if hybrid:
        spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    monkeypatch.setattr(repa,"assert_repa_teacher_fixed_resolution",lambda *a,**k:16)
    monkeypatch.setattr(repa,"load_repa_encoder",lambda *a,**k:(Teacher(),3,16))
    kind=FullParameterTrainer if method=="full" else LoRATrainer
    options=dict(model_path=str(source),output_dir=str(tmp_path/"repa"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",learning_rate=.0003,
        train_config=dict(seed=17,text_encoding_mode="pre_encoded_cache",gradient_checkpointing=True,
            dit_rewiring_mode="configure",dit_rewiring_spec=spec,repa_enable=True,
            repa_encoder_source="siglip2",repa_siglip2_repo="tiny-test",repa_align_depth=depth,
            repa_encoder_resolution=16,repa_weight=.6,repa_proj_lr_factor=2.,lr_warmup_steps=0))
    options['train_config'].update(partition_options or {})
    owner=kind(**options)
    from iris_3b_partition_crop_loss_test import spy_actual_crop
    from iris_3b_partition_regularization_test import spy_regularizers
    crop_calls=spy_actual_crop(monkeypatch) if owner.config.get('crop_decode_loss_enable') else None
    regularizer_calls=spy_regularizers(monkeypatch,(32,32)) if owner.config.get('regularization_type')=='both' else None
    def train(trainer,steps):
        from core.training.losses.regularization import setup_regularization_losses
        from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
        setup_regularization_losses(trainer,trainer.config)
        crop={key:trainer.config[key] for key in CROP_LOSS_KEYS if key in trainer.config}
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,optimizer_type="adamw",lr_scheduler_type="constant",
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",**crop)
    before=deepcopy(owner.repa_projector.state_dict())
    try:
        train(owner,1)
        assert any(not torch.equal(value,owner.repa_projector.state_dict()[name]) for name,value in before.items())
        groups=[group for group in owner.optimizer.param_groups if group.get("component")=="repa_projector"]
        assert len(groups)==1 and groups[0]["lr"]==pytest.approx(.0006)
        assert {id(p) for p in groups[0]["params"]}=={id(p) for p in owner.repa_projector.parameters()}
        checkpoint=owner.output_dir/"repa_step_000001.safetensors"
        sidecar=repa_sidecar_path(checkpoint)
        saved=load_file(sidecar)
        for name,value in owner.repa_projector.state_dict().items():
            torch.testing.assert_close(saved[name],value,rtol=0,atol=0)
        resumed=kind(**options,resume_from_checkpoint="latest" if resume=="latest" else str(checkpoint))
        for name,value in resumed.repa_projector.state_dict().items():
            torch.testing.assert_close(value,saved[name],rtol=0,atol=0)
        loaded=[]
        original_load=resumed.load_optimizer_state
        def load(*args,**kwargs):
            result=original_load(*args,**kwargs)
            loaded.append(result)
            return result
        monkeypatch.setattr(resumed,"load_optimizer_state",load)
        try:
            train(resumed,2)
            assert loaded==[True]
            assert (resumed.output_dir/"repa_step_000002.safetensors").is_file()
            if crop_calls is not None:assert crop_calls and any(value>0 for value in crop_calls)
            if regularizer_calls is not None:
                assert all(values for values in regularizer_calls.values())
                for name,values in regularizer_calls.items():
                    if owner.config.get(name+'_penalty_mode')=='abs':assert any(value>0 for value in values)
        finally:
            resumed.cleanup()
    finally:
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("requested", ["checkpoint","latest"])
def test_adapter_resume_uses_checkpoint_projector_even_when_base_has_one(tmp_path,requested):
    from core.training.base_trainer import BaseTrainer
    base=tmp_path/"base.safetensors"
    checkpoint=tmp_path/"run_step_000001.safetensors"
    base.touch();checkpoint.touch()
    for path in (base,checkpoint):
        from pathlib import Path
        Path(repa_sidecar_path(path)).touch()
    owner=SimpleNamespace(model_path=str(base),resume_from_checkpoint=str(checkpoint) if requested=="checkpoint" else "latest",
        _manages_own_resume=True,lora_layers={},output_dir=tmp_path,run_name="run")
    assert BaseTrainer._repa_resume_sidecar_path(owner)==repa_sidecar_path(checkpoint)


def test_iris_repa_gate_preserves_other_topology_feature_refusals():
    _,cfg,spec=fixture()
    for hybrid in (False,True):
        selected=default_hybrid_spec(spec,stream_widths(cfg.model)) if hybrid else spec
        validate_training_features(dict(dit_rewiring_spec=selected,repa_enable=True),"iris_3b")
        validate_training_features(dict(dit_rewiring_spec=selected,repa_enable=True,
                                        dit_partition_training_enabled=True),"iris_3b")
        for key in ("tread_enable","blockskip_enable"):
            with pytest.raises(ValueError,match="incompatible"):
                validate_training_features(dict(dit_rewiring_spec=selected,repa_enable=True,**{key:True}),"iris_3b")


def test_non_lora_owned_resume_retains_base_projector_resolution(tmp_path):
    from pathlib import Path
    from core.training.base_trainer import BaseTrainer
    base = tmp_path / "base.safetensors"
    Path(repa_sidecar_path(base)).touch()
    owner = SimpleNamespace(model_path=str(base), resume_from_checkpoint="latest",
                            _manages_own_resume=True)
    assert BaseTrainer._repa_resume_sidecar_path(owner) == repa_sidecar_path(base)
