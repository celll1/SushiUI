"""Actual native control trainer construction, updates, artifacts and resume."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
import torch
from iris_3b_full_trainer_test import setup, cpu_threads
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from core.training.ops.training_method import resolve_training_method


def make(root, folder, mode="preprocessor", resume=None, **options):
    config=dict(seed=17, text_encoding_mode="cpu_prefetch", bucket_strategy="resize")
    config.update(options.pop("train_config", {}))
    return Iris3BControlTrainer(model_path=str(root), output_dir=str(folder),
        device="cpu",weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
        attention_backend="native", controlnet_type=options.pop("controlnet_type","lllite"),lllite_conditioning_channels=5,
        lllite_rank=3,conditioning_mode=mode,train_config=config,
        resume_from_checkpoint=resume,**options)


@pytest.mark.parametrize("mode", ["preprocessor", "outpaint"])
def test_actual_control_update_save_and_resume(tmp_path, monkeypatch, mode):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    owner=make(root,tmp_path/"control/run",mode)
    assert resolve_training_method(owner)=="controlnet"
    assert owner.is_iris_3b and owner.vae is None and owner.unet is None
    assert not owner.train_unet and not owner.train_text_encoder
    assert owner.conditioning_channels==(4 if mode=="outpaint" else 3)
    base=deepcopy(owner.transformer.state_dict());text=deepcopy(owner.text_encoder.state_dict())
    control=deepcopy(owner.controlnet.state_dict())
    groups=owner.setup_trainable_parameters()
    assert {id(p) for group in groups for p in group["params"]}=={id(p) for p in owner.controlnet.parameters()}
    opts=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=1,
        save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
        base_resolutions=[32],latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch")
    try:
        owner.train([data],total_steps=2,**opts)
        checkpoint=owner.output_dir/"run_step_000002.safetensors"
        assert checkpoint.is_file() and owner._is_complete_controlnet_checkpoint(checkpoint)
        assert any(not torch.equal(v,owner.controlnet.state_dict()[k]) for k,v in control.items())
        for k,v in base.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
        for k,v in text.items():assert torch.equal(v,owner.text_encoder.state_dict()[k]),k
        saved=deepcopy(owner.controlnet.state_dict())
        optimizer=deepcopy(owner.optimizer.state_dict())
        resumed=make(root,owner.output_dir,mode,"latest")
        try:
            assert Path(resumed._loaded_checkpoint_path)==checkpoint
            for k,v in saved.items():assert torch.equal(v,resumed.controlnet.state_dict()[k]),k
            observed=[]
            from core.training.ops import iris_3b_ops
            original=iris_3b_ops.train_step
            def record(trainer,ctx):
                if not observed:
                    actual=trainer.optimizer.state_dict()
                    assert actual["state"].keys()==optimizer["state"].keys()
                    for key,values in optimizer["state"].items():
                        for name,value in values.items():
                            if torch.is_tensor(value):assert torch.equal(value,actual["state"][key][name]),(key,name)
                            else:assert value==actual["state"][key][name]
                observed.append(True)
                return original(trainer,ctx)
            monkeypatch.setattr(iris_3b_ops,"train_step",record)
            resumed.train([data],total_steps=3,resume_from_checkpoint="latest",**opts)
            assert observed
            assert (resumed.output_dir/"run_step_000003.safetensors").is_file()
            final=json.loads((resumed.output_dir/"run_step_000003_state.json").read_text())
            assert final["global_step"]==3
            assert {float(state["step"]) for state in resumed.optimizer.state.values()}=={3.}
            for k,v in base.items():assert torch.equal(v,resumed.transformer.state_dict()[k]),k
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize("profile", ["native", "residual", "hybrid"])
@pytest.mark.parametrize("format", [None, "int8_convrot"])
def test_actual_control_constructor_and_checkpoint_with_rewired_or_packed_base(tmp_path, monkeypatch, profile, format):
    from iris_3b_control_network_test import models
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.quantization import convert_model
    donor,_,_=setup(tmp_path,monkeypatch,"cpu_prefetch")
    cfg=deepcopy(donor.iris_3b_config);donor.cleanup()
    model=models(profile,True);cfg.model=model.cfg
    if format:assert convert_model(model,format)["converted"]>0
    root=save_model(model,cfg,tmp_path/f"{profile}.safetensors")
    owner=make(root,tmp_path/"control/run")
    try:
        assert resolve_training_method(owner)=="controlnet"
        assert all(not p.requires_grad for p in owner.transformer.parameters())
        assert all(not p.requires_grad for p in owner.text_encoder.parameters())
        assert owner.controlnet.base_contract["topology"]==getattr(owner.transformer,"_residual_unet_spec",None)
        owner.save_checkpoint(2,1)
        checkpoint=owner.output_dir/"run_step_000002.safetensors"
        assert owner._is_complete_controlnet_checkpoint(checkpoint)
        resumed=make(root,owner.output_dir,resume="latest")
        try:
            assert resumed.adapter.checkpoint_metadata["step"]==2
            for k,v in owner.controlnet.state_dict().items():assert torch.equal(v,resumed.controlnet.state_dict()[k])
        finally:resumed.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize("bad", ["garbage", "filename", "dimensions", "state_step"])
def test_resume_selection_and_counter_contract(tmp_path, monkeypatch, bad):
    from safetensors.torch import load_file,save_file
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    owner=make(root,tmp_path/"control/run")
    try:
        owner.save_checkpoint(1,0)
        correct=owner.output_dir/"run_step_000001.safetensors"
        wrong=owner.output_dir/"run_step_000099.safetensors"
        if bad=="garbage":wrong.write_bytes(b"broken")
        if bad=="filename":wrong.write_bytes(correct.read_bytes())
        if bad=="dimensions":save_file({"x":torch.ones(1)},str(wrong),metadata={"model_type":"iris_3b"})
        if bad=="state_step":
            (owner.output_dir/"run_step_000001_state.json").write_text(json.dumps(dict(global_step=2)))
            with pytest.raises(ValueError,match="state step"):
                make(root,owner.output_dir,resume="latest")
            return
        assert owner._find_latest_controlnet_checkpoint()==correct
        assert not owner._is_complete_controlnet_checkpoint(wrong)
    finally:owner.cleanup()


@pytest.mark.parametrize("bad", ["swap", "partition", "compile", "routing", "standard_unfused"])
def test_native_constructor_refuses_unwired_combinations_before_component_loading(tmp_path,monkeypatch,bad):
    from core.training.ops import iris_3b_ops
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    calls=[]
    monkeypatch.setattr(iris_3b_ops,"load_components",lambda *a,**kw:calls.append(True))
    opts={}
    if bad=="swap":opts["blocks_to_swap"]=-1
    if bad=="standard_unfused":opts.update(controlnet_type="standard",blocks_to_swap=1,train_config={"optimizer":"adamw"})
    if bad=="partition":opts.update(train_config={"dit_partition_training_enabled":True},conditioning_mode="outpaint",outpaint_seam_grad_lambda=.1)
    if bad=="compile":opts["train_config"]={"torch_compile":"default"}
    if bad=="routing":opts["train_config"]={"tread_enable":True}
    kwargs=dict(model_path=str(root),output_dir=str(tmp_path/"fail"),controlnet_type="lllite")
    kwargs.update(opts)
    with pytest.raises(ValueError,match="nonnegative" if bad=="swap" else "optimizer groups" if bad=="standard_unfused" else "pending"):Iris3BControlTrainer(**kwargs)
    assert not calls


@pytest.mark.parametrize("control_type",["lllite","standard"])
@pytest.mark.parametrize("text_mode", ["onthefly_gpu", "swap_onthefly", "pre_encoded_cache", "cpu_prefetch"])
@pytest.mark.parametrize("mnt", [1,2])
def test_actual_control_uninterrupted_and_resumed_updates_match(tmp_path,monkeypatch,text_mode,mnt,control_type):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    opts=dict(num_epochs=8,batch_size=1,multi_noise_timesteps=mnt,
        save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
        base_resolutions=[32],latent_encoding_mode="onthefly_gpu",text_encoding_mode=text_mode)
    config=dict(text_encoding_mode=text_mode)
    full=make(root,tmp_path/"full/run",train_config=config,controlnet_type=control_type)
    short=None
    try:
        full.train([data],total_steps=4,**opts)
        short=make(root,tmp_path/"short/run",train_config=config,controlnet_type=control_type)
        short.train([data],total_steps=2,**opts)
        resumed=make(root,short.output_dir,resume="latest",train_config=config,controlnet_type=control_type)
        try:
            resumed.train([data],total_steps=4,resume_from_checkpoint="latest",**opts)
            for trainer in (full,resumed):
                state=json.loads((trainer.output_dir/"run_step_000004_state.json").read_text())
                assert state["global_step"]==4
            for k,v in full.controlnet.state_dict().items():
                torch.testing.assert_close(v,resumed.controlnet.state_dict()[k],rtol=0,atol=0,msg=k)
            a,b=full.optimizer.state_dict(),resumed.optimizer.state_dict()
            assert a["param_groups"]==b["param_groups"]
            for key,values in a["state"].items():
                for name,value in values.items():
                    if torch.is_tensor(value):torch.testing.assert_close(value,b["state"][key][name],rtol=0,atol=0)
                    else:assert value==b["state"][key][name]
        finally:resumed.cleanup()
    finally:
        full.cleanup()
        if short is not None:short.cleanup()


@pytest.mark.parametrize("case", ["saved", "missing", "rank"])
def test_control_owns_frozen_saved_global_summary_only(tmp_path,monkeypatch,case):
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.partition_global import install,declaration,NAME
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch")
    if case!="missing":
        install(donor.transformer,declaration(donor.transformer,rank=3,summary_tokens=2))
        root=save_model(donor.transformer,donor.iris_3b_config,tmp_path/"global.safetensors")
    donor.cleanup()
    options=dict(dit_partition_global_adapter_enabled=True,dit_partition_global_rank=4 if case=="rank" else 3,
        dit_partition_global_tokens=2)
    if case!="saved":
        with pytest.raises(ValueError,match="missing global|dimensions"):
            make(root,tmp_path/"fail",train_config=options)
        return
    owner=make(root,tmp_path/"global-control/run",train_config=options)
    try:
        module=getattr(owner.transformer,NAME)
        assert all(not p.requires_grad for p in module.parameters())
        assert owner.controlnet.base_contract["global_summary"] is not None
        groups=owner.setup_trainable_parameters()
        assert not {id(p) for p in module.parameters()} & {id(p) for g in groups for p in g["params"]}
        data.items[0]["reference_images"]=[data.items[0]["image_path"]]
        before=deepcopy(module.state_dict())
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,multi_noise_timesteps=1,
            save_every_n_steps=0,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch")
        for key,value in before.items():assert torch.equal(value,module.state_dict()[key])
        assert all(p.grad is None for p in module.parameters())
        owner.save_checkpoint(1,0)
        assert owner._is_complete_controlnet_checkpoint(owner.output_dir/"run_step_000001.safetensors")
    finally:owner.cleanup()


@pytest.mark.parametrize("mode", ["preprocessor", "outpaint"])
def test_actual_non_square_condition_and_rgb_weight_geometry(tmp_path,monkeypatch,mode):
    import numpy as np
    from PIL import Image
    from core.training.ops import iris_3b_ops
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    image=data.items[0]["image_path"]
    grid=np.zeros((24,48,3),dtype=np.uint8)
    grid[:,:,0]=np.arange(48,dtype=np.uint8)[None,:]*5
    grid[:,:,1]=np.arange(24,dtype=np.uint8)[:,None]*9
    grid[:,:,2]=100
    Image.fromarray(grid).save(image)
    data.items[0].update(width=48,height=24,reference_images=[image])
    owner=make(root,tmp_path/"geometry/run",mode,outpaint_edge_feather_min_px=2,outpaint_edge_feather_max_px=2)
    original=iris_3b_ops.train_step;seen=[]
    def observe(trainer,ctx):
        rgb=(ctx.latents.float()+1)/2
        condition=ctx.condition_images
        assert condition.shape[-2:]==rgb.shape[-2:]
        if mode=="preprocessor":torch.testing.assert_close(condition,rgb,rtol=0,atol=1e-7)
        else:
            known=condition[:,3:4]==1
            assert known.any() and (condition[:,3:4]==0).any()
            assert ((condition[:,3:4]>0)&(condition[:,3:4]<1)).any()
            torch.testing.assert_close(condition[:,:3]*known,rgb*known,rtol=0,atol=1e-7)
            assert tuple(ctx.condition_loss_weight_map.shape)==(rgb.shape[0],1,*rgb.shape[-2:])
        seen.append(True)
        return original(trainer,ctx)
    monkeypatch.setattr(iris_3b_ops,"train_step",observe)
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,multi_noise_timesteps=1,
            save_every_n_steps=0,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch")
        assert seen
    finally:owner.cleanup()


@pytest.mark.parametrize("bad", ["crop", "augmentation", "cache"])
def test_runtime_geometry_guards_precede_dataset_processing(tmp_path,monkeypatch,bad):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    owner=make(root,tmp_path/"guards/run")
    opts={}
    if bad=="crop":opts["bucket_strategy"]="crop"
    if bad=="augmentation":owner.config["crop_augment_enable"]=True
    if bad=="cache":opts["latent_encoding_mode"]="pre_encoded_cache"
    try:
        with pytest.raises(ValueError,match="alignment|aligned"):
            owner.train([data],**opts)
        assert getattr(owner,"optimizer",None) is None
    finally:owner.cleanup()


def test_explicit_control_resume_owns_source_sidecars_across_run_names(tmp_path,monkeypatch):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    source=make(root,tmp_path/"source/run")
    opts=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=1,save_every_n_steps=1,
        sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode="onthefly_gpu",text_encoding_mode="cpu_prefetch")
    try:
        source.train([data],total_steps=2,**opts)
        checkpoint=source.output_dir/"run_step_000002.safetensors"
        state_path=source.output_dir/"run_step_000002_state.json"
        original=state_path.read_bytes()
        restored=make(root,tmp_path/"destination/other",resume=str(checkpoint))
        try:
            assert restored._resume_sidecar_path(2,"_state.json")==state_path
            restored.train([data],total_steps=3,resume_from_checkpoint=str(checkpoint),**opts)
            state=json.loads((restored.output_dir/"other_step_000003_state.json").read_text())
            assert state["global_step"]==3
            assert {float(v["step"]) for v in restored.optimizer.state.values()}=={3.}
            assert state_path.read_bytes()==original
        finally:restored.cleanup()
    finally:source.cleanup()
