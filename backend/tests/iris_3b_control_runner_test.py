"""Public request/YAML preparation and actual runner constructor expression."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import yaml
from api.routes import TrainingRunCreateRequest
from api.param_defaults import TRAINING_DEFAULTS
from api.arch_capabilities import TRAINING_UNSUPPORTED, training_required_values
from core.training.training_config import TrainingConfigGenerator
from core.training.train_runner import _prepare_training_process_config, create_controlnet_trainer, _control_conditioning_config
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from iris_3b_full_trainer_test import setup,cpu_threads


def runner_constructor(process,train,network,root,output,resume=None):
    tree=ast.parse(Path("backend/core/training/train_runner.py").read_text(encoding="utf-8"))
    main=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="main")
    branch=next(node for node in ast.walk(main) if isinstance(node,ast.If)
        and ast.unparse(node.test)=="network_type == 'controlnet'")
    statements=[]
    for node in branch.body:
        statements.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=="trainer" for target in node.targets):break
    seen=[]
    def construct(**kwargs):
        seen.append(deepcopy(kwargs))
        return create_controlnet_trainer(**(kwargs | dict(device="cpu")))
    scope=dict(process_config=process,train_config=train,network_config=network,
        run=SimpleNamespace(base_model_path=str(root),output_dir=str(output),run_name="public"),
        run_id=44,TRAINING_DEFAULTS=TRAINING_DEFAULTS,create_controlnet_trainer=construct,
        _control_conditioning_config=_control_conditioning_config)
    exec(compile(ast.Module(body=statements,type_ignores=[]),"actual-control-runner","exec"),scope)
    assert len(seen)==1 and seen[0]["train_config"]==train
    return scope["trainer"],seen[0]


def prepare(root,output,mode,text_mode,resume=None,control_type="lllite",init_from_base=True,optimizer="adamw",**settings):
    req=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),
        controlnet_type=control_type,controlnet_init_from_unet=init_from_base,lllite_conditioning_channels=5,lllite_rank=3,
        conditioning_mode="outpaint" if mode=="outpaint_rgb" else mode,outpaint_mask_channel=mode!="outpaint_rgb",bucket_strategy="resize",base_resolutions=[32],
        train_text_encoder=False,weight_dtype="fp32",training_dtype="fp32",output_dtype="fp32",
        mixed_precision=False,optimizer=optimizer,attention_backend="native",attention_impl="conduit",
        text_encoding_mode=text_mode,latent_encoding_mode="swap_onthefly",total_steps=4 if resume else 2,
        multi_noise_timesteps=2,gradient_accumulation_steps=2,resume_from_checkpoint=resume,
        outpaint_crop_min_area=.25,outpaint_crop_max_area=.55,outpaint_edge_anchor_prob=.7,outpaint_corner_anchor_prob=.2,
        outpaint_known_loss_weight=.2,outpaint_seam_loss_boost=.7,outpaint_seam_ring_width=2,
        outpaint_seam_grad_lambda=.1,outpaint_loss_normalize=True,
        outpaint_edge_feather_min_px=1.,outpaint_edge_feather_max_px=3.,**settings)
    payload=req.model_dump();payload["_explicit_fields"]=sorted(req.model_fields_set)
    config=yaml.safe_load(TrainingConfigGenerator.generate_controlnet_config(payload,
        run_name="public",base_model_path=str(root),output_dir=str(output)))
    process,train,network,method=_prepare_training_process_config(config,str(root))
    assert method=="controlnet"
    return process,train,network


@pytest.mark.parametrize("control_type,init_from_base",[("lllite",True),("standard",True),("standard",False)])
@pytest.mark.parametrize("mode",["preprocessor","outpaint","outpaint_rgb"])
@pytest.mark.parametrize("text_mode",["cpu_prefetch","onthefly_gpu"])
def test_request_yaml_runner_native_updates_and_resume(tmp_path,monkeypatch,mode,text_mode,control_type,init_from_base,packed_format=None):
    donor,data,root=setup(tmp_path,monkeypatch,text_mode);donor.cleanup()
    if packed_format is not None:
        from iris_3b_quantization_test import fixture
        from core.models.iris_3b.quantization import convert_model
        from core.models.iris_3b.loader import save_model
        model,cfg=fixture();assert convert_model(model,packed_format)["converted"]>0
        root=save_model(model,cfg,root)
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    output=tmp_path/"public";process,train,network=prepare(root,output,mode,text_mode,control_type=control_type,init_from_base=init_from_base)
    owner,forwarded=runner_constructor(process,train,network,root,output)
    assert isinstance(owner,Iris3BControlTrainer)
    if control_type=="standard":
        assert owner.controlnet.branch.activation_checkpointing==("full" if owner.gradient_checkpointing else "none")
        for key in ("_training_gradient_checkpointing_blocks","_iris_checkpoint_offload"):
            assert getattr(owner.controlnet.branch,key)==getattr(owner.transformer,key)
    assert owner.conditioning_channels==(4 if mode=="outpaint" else 3)
    if control_type=="lllite":assert forwarded["lllite_rank"]==3
    assert forwarded["lllite_conditioning_channels"]==5 and forwarded["outpaint_seam_grad_lambda"]==.1
    if mode.startswith("outpaint"):
        assert owner.outpaint_crop_min_area==.25 and owner.outpaint_crop_max_area==.55
        assert owner.outpaint_edge_anchor_prob==.7 and owner.outpaint_corner_anchor_prob==.2
        assert owner.outpaint_mask_channel==(mode!="outpaint_rgb")
        assert owner.outpaint_loss_normalize and owner.outpaint_seam_ring_width==2
        assert owner.outpaint_edge_feather_min_px==1. and owner.outpaint_edge_feather_max_px==3.
    before=deepcopy(owner.controlnet.state_dict());base=deepcopy(owner.transformer.state_dict())
    options=dict(num_epochs=8,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode=train["text_encoding_mode"],
        latent_encoding_mode=train["latent_encoding_mode"],multi_noise_timesteps=train["multi_noise_timesteps"],
        gradient_accumulation_steps=train["gradient_accumulation_steps"],optimizer_type=train["optimizer"],
        bucket_strategy=train["bucket_strategy"])
    if mode.startswith("outpaint"):
        from core.training.ops import iris_3b_ops
        original=iris_3b_ops.train_step
        observed=[]
        def capture(trainer,ctx):
            if trainer is owner:
                from core.utils.crop_mask_condition import build_crop_mask_condition
                from PIL import Image
                import numpy as np
                source=np.asarray(Image.open(data.items[0]["image_path"]).convert("RGB").resize((32,32)))
                planner=owner.get_outpaint_planner()
                rect=planner.rect_for(0,data.items[0]["image_path"],32,32)
                _,gate=build_crop_mask_condition(source,rect,(32,32),edge_feather_px=planner.feather_for(0,data.items[0]["image_path"]))
                known=torch.from_numpy(1-gate)[None,None].float()
                # Independent neighborhood oracle for the two generate-side rings.
                binary=known[0,0].numpy().astype(bool)
                first=np.zeros_like(binary); second=np.zeros_like(binary)
                for y in range(32):
                    for x in range(32):
                        if binary[y,x]:continue
                        first[y,x]=binary[max(0,y-1):min(32,y+2),max(0,x-1):min(32,x+2)].any()
                        second[y,x]=not first[y,x] and binary[max(0,y-2):min(32,y+3),max(0,x-2):min(32,x+3)].any()
                ring1=torch.from_numpy(first)[None,None].float()
                ring2=torch.from_numpy(second)[None,None].float()
                expected=.2+.8*(1-known)+.7*ring1+.35*ring2
                assert ctx.condition_loss_weight_map.shape[-2:]==(32,32)
                torch.testing.assert_close(ctx.condition_loss_weight_map.cpu(),expected,rtol=0,atol=1e-7)
                observed.append(True)
            return original(trainer,ctx)
        monkeypatch.setattr(iris_3b_ops,"train_step",capture)
    try:
        owner.train([data],total_steps=2,**options)
        if mode.startswith("outpaint"):assert observed
        path=output/"public_step_000002.safetensors"
        assert path.is_file() and path.with_name(path.stem+"_optimizer.pt").is_file()
        assert any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in before.items())
        for key,value in base.items():assert torch.equal(value.view(torch.uint8),owner.transformer.state_dict()[key].view(torch.uint8))
        process2,train2,network2=prepare(root,output,mode,text_mode,"latest",control_type=control_type,init_from_base=init_from_base)
        resumed,received=runner_constructor(process2,train2,network2,root,output)
        try:
            assert received["resume_from_checkpoint"]=="latest" and Path(resumed._loaded_checkpoint_path)==path
            for key,value in owner.controlnet.state_dict().items():assert torch.equal(value,resumed.controlnet.state_dict()[key])
            resumed.train([data],total_steps=4,resume_from_checkpoint="latest",**options)
            assert (output/"public_step_000004.safetensors").is_file()
            assert any(not torch.equal(value,resumed.controlnet.state_dict()[key]) for key,value in owner.controlnet.state_dict().items())
            assert {float(state["step"]) for state in resumed.optimizer.state.values()}=={2.}
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("patch,message",[(dict(controlnet_type="unknown"),"control type"),
    (dict(bucket_strategy="unknown"),"image geometry"),
    (dict(blocks_to_swap=-1),"nonnegative"),(dict(num_optimizer_groups=-1),"nonnegative"),
    (dict(lllite_rank=0),"positive integer"),(dict(lllite_conditioning_channels=True),"positive integer"),
    (dict(condition_cache_mode="broken"),"condition_cache_mode"),
    (dict(condition_preprocessors=["unknown"]),"canonical processor names"),(dict(torch_compile="broken"),"torch_compile")])
def test_yaml_preflight_refuses_before_loading(tmp_path,monkeypatch,patch,message):
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    import core.models.iris_3b.loader as loader
    monkeypatch.setattr(loader,"load_model",lambda *a,**k:pytest.fail("preflight loaded model"))
    req=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),controlnet_type="lllite",total_steps=2,**{k:v for k,v in patch.items() if k not in ("controlnet_type","torch_compile")})
    payload=req.model_dump()|patch
    config=yaml.safe_load(TrainingConfigGenerator.generate_controlnet_config(payload,run_name="bad",base_model_path=str(root),output_dir=str(tmp_path/"bad")))
    if "condition_cache_mode" in patch:
        config["config"]["process"][0]["network"]["controlnet"]["condition_cache_mode"]=patch["condition_cache_mode"]
    with pytest.raises(ValueError,match=message):_prepare_training_process_config(config,str(root))


def test_non_iris_factory_and_capability_requirements(monkeypatch):
    from core.model_loader import ModelLoader
    monkeypatch.setattr(ModelLoader,"detect_model_type",lambda path:"sdxl")
    seen=[]
    monkeypatch.setattr("core.training.controlnet_trainer.ControlNetTrainer",lambda **kwargs:seen.append(kwargs) or "legacy")
    assert create_controlnet_trainer(model_path="sdxl",controlnet_type="standard")=="legacy"
    assert seen==[dict(model_path="sdxl",controlnet_type="standard")]
    assert "controlnet" not in TRAINING_UNSUPPORTED.get("iris_3b",{})
    required=training_required_values("iris_3b","controlnet")
    assert "controlnet_type" not in required and required["bucket_strategy"]["value"]=="resize"


@pytest.mark.parametrize("control_type",["lllite","standard"])
def test_public_pretrained_control_is_weight_initialization_not_optimizer_resume(tmp_path,monkeypatch,control_type):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    process,train,network=prepare(root,tmp_path/"source","preprocessor","cpu_prefetch",control_type=control_type)
    owner,_=runner_constructor(process,train,network,root,tmp_path/"source")
    try:
        with torch.no_grad():
            for parameter in owner.controlnet.parameters():parameter.add_(.03)
        owner.save_checkpoint(4,2)
        artifact=owner.output_dir/"public_step_000004.safetensors"
        process2,train2,network2=prepare(root,tmp_path/"new","preprocessor","cpu_prefetch",control_type=control_type)
        from core.extensions.controlnet_manager import ControlNetManager
        monkeypatch.setattr("core.extensions.controlnet_manager.controlnet_manager",ControlNetManager(str(owner.output_dir)))
        network2["controlnet"]["pretrained_path"]=artifact.name
        fresh,forwarded=runner_constructor(process2,train2,network2,root,tmp_path/"new")
        try:
            assert forwarded["controlnet_pretrained_path"]==artifact.name
            assert Path(fresh.controlnet_pretrained_path)==artifact.resolve()
            for key,value in owner.controlnet.state_dict().items():assert torch.equal(value,fresh.controlnet.state_dict()[key])
            assert fresh.adapter.checkpoint_metadata["step"]==4 and fresh._loaded_checkpoint_path is None
            assert all(not p.requires_grad for p in fresh.transformer.parameters())
        finally:fresh.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize("mode",["none","blocking","pinned","both"])
@pytest.mark.parametrize("prefix",[0,2])
def test_public_standard_checkpoint_prefix_offload_and_query_chunks(tmp_path,monkeypatch,mode,prefix):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    process,train,network=prepare(root,tmp_path/"memory","preprocessor","cpu_prefetch",control_type="standard",
        gradient_checkpointing=True,dit_gradient_checkpointing_blocks=prefix,
        cpu_offload_checkpointing=mode in ("blocking","both"),async_cpu_offload_checkpointing=mode in ("pinned","both"),
        qwen_full_kv_query_chunk_tokens=3)
    owner,_=runner_constructor(process,train,network,root,tmp_path/"memory")
    try:
        branch=owner.controlnet.branch
        assert branch.activation_checkpointing=="full" and branch._training_gradient_checkpointing_blocks==prefix
        assert branch._iris_checkpoint_offload==("pinned" if mode in ("pinned","both") else "blocking" if mode=="blocking" else None)
        assert owner.config["qwen_full_kv_query_chunk_tokens"]==3
        owner.train([data],num_epochs=3,total_steps=2,batch_size=1,sample_every_n_steps=0,save_every_n_steps=1,
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode="swap_onthefly",text_encoding_mode="cpu_prefetch")
        assert (owner.output_dir/"public_step_000002.safetensors").is_file()
        assert all(p.grad is None for p in owner.transformer.parameters())
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_public_standard_packed_base_updates_artifact_and_resume(tmp_path,monkeypatch,format):
    test_request_yaml_runner_native_updates_and_resume(tmp_path,monkeypatch,"preprocessor","cpu_prefetch","standard",True,packed_format=format)


def test_yaml_preflight_accepts_native_control_compile_without_loading(tmp_path,monkeypatch):
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    import core.models.iris_3b.loader as loader
    monkeypatch.setattr(loader,"load_model",lambda *a,**k:pytest.fail("preflight loaded model"))
    request=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),
        controlnet_type="lllite",total_steps=2,torch_compile="default")
    rendered=TrainingConfigGenerator.generate_controlnet_config(request.model_dump(),run_name="compiled",
        base_model_path=str(root),output_dir=str(tmp_path/"compiled"))
    _,train,_,method=_prepare_training_process_config(yaml.safe_load(rendered),str(root))
    assert method=="controlnet" and train["torch_compile"]=="default"
