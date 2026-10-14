"""Injected source/target/condition alignment through the real Iris trainer."""
from copy import deepcopy
import io
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_control_trainer_test import make


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("recipe",["generated_live","generated_cache","outpaint"])
@pytest.mark.parametrize("text_mode",["onthefly_gpu","cpu_prefetch"])
@pytest.mark.parametrize("latent_mode",["onthefly_gpu","swap_onthefly","pre_encoded_cache"])
def test_real_injected_images_conditions_update_and_resume(tmp_path,monkeypatch,kind,recipe,text_mode,latent_mode,geometry="resize",injection_ratio=1):
    from core.training import danbooru_image_augment as module
    from core.training.arch.iris_3b import Iris3BArchHandler
    from core.tagger import download_speed_monitor
    donor,data,root=setup(tmp_path,monkeypatch,text_mode);donor.cleanup()
    data.items[0]["reference_images"]=[data.items[0]["image_path"]]
    y,x=np.mgrid[:48,:80] if geometry=="augment" else np.mgrid[:24,:40]
    rgba=np.stack(((x*7+y*3)%256,(x*2+y*11)%256,(x*5+y*13)%256,((x+y)%3)*100+55),axis=-1).astype(np.uint8)
    image=Image.fromarray(rgba)
    flattened=Image.alpha_composite(Image.new("RGBA",image.size,(255,255,255,255)),image).convert("RGB")
    buffer=io.BytesIO();image.save(buffer,format="PNG");payload=buffer.getvalue()
    clients=[];collectors=[]
    class Client:
        def __init__(self,**kwargs):clients.append(self)
        def fetch_posts(self,*args,**kwargs):
            return [dict(id=931+i,file_ext="png",rating="g",score=20,
                tag_string_general="online_fox striped_tail") for i in range(4)]
        def download_inmemory(self,post):return payload,"png",["online fox","striped tail"]
    monkeypatch.setattr(module,"DanbooruClient",Client)
    original_collector=module.DanbooruImageCollector
    def collector(**kwargs):
        value=original_collector(**kwargs);collectors.append(value);return value
    monkeypatch.setattr(module,"DanbooruImageCollector",collector)
    monkeypatch.setattr(original_collector,"start",lambda self:self._collect_one_page("static",self._static_queries[0]))
    monkeypatch.setattr(download_speed_monitor,"get_speed_monitor",lambda:SimpleNamespace(configure=lambda **kwargs:None,metrics=lambda:{}))
    strategy="resize" if geometry=="augment" else geometry
    config=dict(danbooru_aug_enable=True,danbooru_aug_queries="fox",danbooru_aug_deficiency_enable=False,
        danbooru_aug_injection_interval=1,danbooru_aug_injection_ratio=injection_ratio,danbooru_aug_buffer_size=5,
        danbooru_aug_weight_static=1.,danbooru_aug_weight_deficiency=0.,text_encoding_mode=text_mode,
        latent_encoding_mode=latent_mode,bucket_strategy=strategy,
        crop_augment_enable=geometry=="augment",crop_full_image_prob=0.,crop_max_bucket_prob=1.,crop_min_area_ratio=.3,crop_min_short_side_px=16,crop_aspect_mode="free" if geometry=="augment" else "source")
    mode="outpaint" if recipe=="outpaint" else "preprocessor"
    def trainer(resume=None):
        return make(root,tmp_path/"control/run",mode,resume,controlnet_type=kind,train_config=config,
            condition_preprocessors=[] if mode=="outpaint" else ["invert"],
            condition_cache_mode="pre_generate" if recipe=="generated_cache" else "on_the_fly",
            outpaint_edge_feather_min_px=0.,outpaint_edge_feather_max_px=0.,outpaint_known_loss_weight=.2)
    captured={};capture_rows=[]
    if geometry!="resize":
        import random
        from iris_3b_control_geometry_test import transform
        from core.training.base_trainer import BaseTrainer
        original_encode=BaseTrainer.encode_image
        def encoded(owner,*args,**kwargs):
            captured.clear()
            if kwargs["image"].size==image.size:
                rng=random.Random();rng.setstate(random.getstate());state=rng.getstate()
                size=(kwargs["target_width"],kwargs["target_height"])
                target=transform(flattened,size,kwargs["bucket_strategy"],kwargs.get("crop_box"),rng)
                if geometry=="augment":assert kwargs.get("crop_box") is not None
                rng.setstate(state)
                condition=transform(Image.fromarray(255-np.asarray(flattened)),size,kwargs["bucket_strategy"],kwargs.get("crop_box"),rng)
                captured["target"]=torch.from_numpy(np.asarray(target).copy()).permute(2,0,1)[None].float()/127.5-1
                captured["condition"]=torch.from_numpy(np.asarray(condition).copy()).permute(2,0,1)[None].float()/255
                capture_rows.append(dict(captured))
            else:capture_rows.clear()
            return original_encode(owner,*args,**kwargs)
        monkeypatch.setattr(BaseTrainer,"encode_image",encoded)
    planned_groups=[]
    if geometry=="augment":
        from core.models.iris_3b import online_crops
        original_plan=online_crops.plan_batches
        def plan(*args,**kwargs):
            groups=original_plan(*args,**kwargs)
            planned_groups.append(groups)
            for group in groups:
                assert len({(item["width"],item["height"]) for item,_ in group})==1
                assert all(item.get("_crop_spec") is not None for item,_ in group)
            return groups
        monkeypatch.setattr(online_crops,"plan_batches",plan)
    seen=[];real=Iris3BArchHandler.train_step
    def train_step(self,owner,ctx):
        h,w=ctx.latents.shape[-2:]
        expected=torch.from_numpy(np.asarray(flattened.resize((w,h),Image.Resampling.LANCZOS)).copy()).permute(2,0,1)[None].float()/127.5-1
        if geometry!="resize":expected=torch.cat([row["target"] for row in capture_rows]) if capture_rows else None
        if expected is not None and ctx.latents.shape==expected.shape and torch.allclose(ctx.latents.cpu(),expected,atol=2e-7,rtol=0):
            assert ctx.use_condition_images
            if mode=="preprocessor":
                inverted=Image.fromarray(255-np.asarray(flattened))
                condition=torch.from_numpy(np.asarray(inverted.resize((w,h),Image.Resampling.LANCZOS)).copy()).permute(2,0,1)[None].float()/255
                if geometry!="resize":condition=torch.cat([row["condition"] for row in capture_rows])
                torch.testing.assert_close(ctx.condition_images.cpu(),condition,rtol=0,atol=0)
            else:
                known=ctx.condition_images[:,3:4].bool().expand(-1,3,-1,-1)
                assert known.any() and (~known).any()
                torch.testing.assert_close(ctx.condition_images[:,:3][known],((ctx.latents+1)/2)[known],rtol=0,atol=2e-7)
                torch.testing.assert_close(ctx.condition_loss_weight_map,torch.where(ctx.condition_images[:,3:4].bool(),.2,1.),rtol=0,atol=0)
            seen.append((owner.output_dir,ctx.latents.shape))
        result=real(self,owner,ctx)
        capture_rows.clear()
        return result
    monkeypatch.setattr(Iris3BArchHandler,"train_step",train_step)
    from core.training.base_trainer import BaseTrainer
    def forbidden_cache(*args,**kwargs):pytest.fail("native RGB recipe entered VAE disk caching")
    monkeypatch.setattr(BaseTrainer,"_setup_latent_caches",forbidden_cache)
    monkeypatch.setattr(BaseTrainer,"_validate_and_generate_latent_caches",forbidden_cache)
    owner=trainer();frozen=deepcopy(owner.transformer.state_dict());initial=deepcopy(owner.controlnet.state_dict())
    options=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=1,optimizer_type="adamw",
        save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[{"positive":"fox"}],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",enable_bucketing=geometry=="augment",base_resolutions=[32],
        latent_encoding_mode=latent_mode,text_encoding_mode=text_mode,bucket_strategy=strategy)
    try:
        owner.train([data],total_steps=2,**options)
        assert seen and clients and collectors[0].get_metrics()["total_injected_batches"]>=1
        assert (owner.output_dir/"run_step_000002.safetensors").is_file()
        assert (owner.output_dir/"samples/step_000002_sample_0.webp").is_file()
        assert any(not torch.equal(value,owner.controlnet.state_dict()[name]) for name,value in initial.items())
        for name,value in frozen.items():assert torch.equal(value,owner.transformer.state_dict()[name]),name
        if recipe=="generated_cache":assert list(owner.condition_provider().folder.glob("*.png"))
        before=len(seen);resumed=trainer("latest")
        try:
            for name,value in owner.controlnet.state_dict().items():assert torch.equal(value,resumed.controlnet.state_dict()[name]),name
            resumed.train([data],total_steps=4,resume_from_checkpoint="latest",**options)
            assert len(seen)>before
            assert (resumed.output_dir/"run_step_000004.safetensors").is_file()
            for name,value in frozen.items():assert torch.equal(value,resumed.transformer.state_dict()[name]),name
        finally:resumed.cleanup()
    finally:owner.cleanup()
    if geometry=="augment":
        assert planned_groups
        if injection_ratio>1:assert any(len(groups)>1 for groups in planned_groups)
    assert all(value._stop.is_set() for value in collectors)
    assert not torch.cuda.is_initialized()


def test_online_paired_only_control_refused_before_loading(tmp_path,monkeypatch):
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    def forbidden(*args,**kwargs):pytest.fail("invalid Control recipe reached component loading")
    monkeypatch.setattr("core.training.ops.iris_3b_ops.load_components",forbidden)
    with pytest.raises(ValueError,match="at least one condition preprocessor"):
        make(root,tmp_path/"invalid","preprocessor",train_config={"danbooru_aug_enable":True})


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("mode",["preprocessor","outpaint"])
@pytest.mark.parametrize("latent_mode",["onthefly_gpu","swap_onthefly","pre_encoded_cache"])
def test_public_online_control_recipe(tmp_path,monkeypatch,kind,mode,latent_mode):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from iris_3b_control_runner_test import runner_constructor
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    request=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),total_steps=2,
        controlnet_type=kind,conditioning_mode=mode,condition_preprocessors=["invert"] if mode=="preprocessor" else None,
        condition_cache_mode="pre_generate",danbooru_aug_enable=True,danbooru_aug_queries="fox",latent_encoding_mode=latent_mode,
        train_text_encoder=False,optimizer="adamw",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",attention_impl="conduit",bucket_strategy="resize")
    payload=request.model_dump();payload["_explicit_fields"]=sorted(request.model_fields_set)
    output=tmp_path/"public"
    config=yaml.safe_load(TrainingConfigGenerator.generate_controlnet_config(payload,
        run_name="public",base_model_path=str(root),output_dir=str(output)))
    process,train,network,method=_prepare_training_process_config(config,str(root))
    assert train["latent_encoding_mode"]==latent_mode
    assert method=="controlnet" and train["danbooru_aug_enable"] and train["danbooru_aug_queries"]=="fox"
    owner,forwarded=runner_constructor(process,train,network,root,output)
    try:
        assert owner.config["latent_encoding_mode"]==latent_mode
        assert owner.supports_generated_online_conditions==(mode=="preprocessor")
        assert (owner.condition_preprocessors or [])==(["invert"] if mode=="preprocessor" else [])
    finally:owner.cleanup()


@pytest.mark.parametrize("architecture",["sd15","sdxl"])
def test_vae_control_outpaint_keeps_disk_cache_geometry_guard(monkeypatch,architecture):
    from core.training.base_trainer import BaseTrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    def loaded_base(owner,**kwargs):
        owner.config=dict(kwargs["train_config"])
        owner.is_iris_3b=False
        owner.is_sdxl=architecture=="sdxl"
    monkeypatch.setattr(BaseTrainer,"__init__",loaded_base)
    with pytest.raises(ValueError,match="disk latent cache.*center crop"):
        ControlNetTrainer(controlnet_type="standard",conditioning_mode="outpaint",
            train_config={"bucket_strategy":"resize","latent_encoding_mode":"pre_encoded_cache"})


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("recipe",["generated_cache","outpaint"])
@pytest.mark.parametrize("geometry",["crop","random_crop"])
def test_injected_control_crop_geometry_update_sample_save_resume(tmp_path,monkeypatch,kind,recipe,geometry):
    test_real_injected_images_conditions_update_and_resume(tmp_path,monkeypatch,kind,recipe,
        "cpu_prefetch","pre_encoded_cache",geometry)


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("recipe",["generated_cache","outpaint"])
def test_injected_control_epoch_crops_update_sample_save_resume(tmp_path,monkeypatch,kind,recipe):
    test_real_injected_images_conditions_update_and_resume(tmp_path,monkeypatch,kind,recipe,
        "cpu_prefetch","pre_encoded_cache","augment")


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("recipe",["generated_cache","outpaint"])
def test_multi_item_injected_epoch_crops_are_shape_grouped_and_resume(tmp_path,monkeypatch,kind,recipe):
    test_real_injected_images_conditions_update_and_resume(tmp_path,monkeypatch,kind,recipe,
        "cpu_prefetch","pre_encoded_cache","augment",2)
