"""Real collector decoding/drain and native Iris injected optimizer updates."""
import io
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package


def settings(profile):
    return dict(danbooru_aug_enable=True,danbooru_aug_queries=" fox \n tree ",
        danbooru_aug_weight_static=2.,danbooru_aug_weight_deficiency=.5,
        danbooru_aug_deficiency_enable=True,danbooru_aug_deficiency_min_count=3,
        danbooru_aug_deficiency_top_k=2,danbooru_aug_deficiency_manual="rare tail, green eye",
        danbooru_aug_injection_interval=profile+1,danbooru_aug_injection_ratio=profile+1,
        danbooru_aug_min_score=12,danbooru_aug_max_posts_per_query=7,
        danbooru_aug_api_interval=.125,danbooru_aug_dl_speed_kbps=321,
        danbooru_aug_buffer_size=5,danbooru_aug_include_rating_tag=True,
        danbooru_aug_max_caption_tags=3,danbooru_quality_tag_enable=True,
        danbooru_quality_tag_thresholds="10 high quality, -10 low quality",
        danbooru_quality_tag_attach_negative=True,danbooru_speed_check_enable=False,
        danbooru_speed_degraded_kbps=120,danbooru_speed_min_slow_streak=3,
        danbooru_speed_min_slow_seconds=4,danbooru_speed_cooldown_seconds=5,
        danbooru_aug_shuffle_tags=True,danbooru_aug_shuffle_keep_first_n=1,
        danbooru_aug_tag_dropout_rate=.25,danbooru_aug_tag_dropout_keep_first_n=1,
        danbooru_aug_caption_dropout_rate=0.,danbooru_aug_keep_tokens=1)


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("text_mode",["onthefly_gpu","swap_onthefly","pre_encoded_cache","cpu_prefetch"])
@pytest.mark.parametrize("requested_mode",["onthefly_gpu","pre_encoded_cache"])
@pytest.mark.parametrize("profile",[0,1])
def test_injected_rgb_and_caption_reach_actual_training(tmp_path,monkeypatch,method,text_mode,requested_mode,profile,epoch_crops=False):
    from core.training.lora_trainer import LoRATrainer
    from core.training.arch.iris_3b import Iris3BArchHandler
    from core.training import danbooru_image_augment as module
    from core.tagger import download_speed_monitor
    owner,data,root=setup(tmp_path,monkeypatch,text_mode)
    if epoch_crops:
        from core.training.base_trainer import BaseTrainer
        real_encode=BaseTrainer.encode_image
        def encode(trainer,*args,**kwargs):
            if kwargs["image"].getpixel((0,0))==(240,240,240):assert kwargs.get("crop_box") is not None
            return real_encode(trainer,*args,**kwargs)
        monkeypatch.setattr(BaseTrainer,"encode_image",encode)
    options=settings(profile)
    if epoch_crops:options.update(crop_augment_enable=True,crop_full_image_prob=0.,crop_max_bucket_prob=1.,crop_min_area_ratio=.3,crop_min_short_side_px=8)
    options.update(seed=17,text_encoding_mode=text_mode,latent_encoding_mode=requested_mode)
    if method=="lora":
        owner.cleanup()
        owner=LoRATrainer(model_path=str(root),output_dir=str(tmp_path/"adapter"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
            attention_backend="native",lora_rank=4,lora_alpha=6,train_config=options)
    else:owner.config.update(options)
    data.items=[dict(data.items[0]) for _ in range(profile+1)]
    buffer=io.BytesIO();Image.new("RGB",(32,32),(240,240,240)).save(buffer,format="PNG")
    payload=buffer.getvalue();clients=[];collectors=[];constructor=[];monitor=[]
    class Client:
        def __init__(self,**kwargs):self.options=kwargs;self.calls=[];clients.append(self)
        def fetch_posts(self,query,**kwargs):
            self.calls.append((query,kwargs))
            return [dict(id=100*len(self.calls)+index,file_ext="png",rating="g",score=20,
                tag_string_general="fox red_tail green_eye tree",tag_string_character="test_fox")
                for index in range(3)]
        def download_inmemory(self,post):return payload,"png",["fox","tree"]
    monkeypatch.setattr(module,"DanbooruClient",Client)
    original=module.DanbooruImageCollector
    def collector(**kwargs):
        constructor.append(kwargs);value=original(**kwargs);collectors.append(value);return value
    monkeypatch.setattr(module,"DanbooruImageCollector",collector)
    def prime(self):
        with monkeypatch.context() as patch:
            patch.setattr(module.random,"random",lambda:0.)
            assert self._pick_path()=="static"
            patch.setattr(module.random,"random",lambda:.99)
            assert self._pick_path()=="deficiency"
        self._collect_one_page("static",self._static_queries[0])
        self._collect_one_page("deficiency",self._deficiency_queries[0])
        ready=[item for bucket in self._buckets.values() for item in bucket]
        assert len(ready)==5
        assert ready[0].tag_data==[
            {"tag":"general","category":"Rating"},
            {"tag":"fox","category":"General"},
            {"tag":"red tail","category":"General"},
            {"tag":"high quality","category":"Quality"}]
        assert self._build_tag_data(dict(rating="g",score=-5))[0][-1]=={
            "tag":"low quality","category":"Quality"}
    monkeypatch.setattr(original,"start",prime)
    monkeypatch.setattr(download_speed_monitor,"get_speed_monitor",
        lambda:SimpleNamespace(configure=lambda **kwargs:monitor.append(kwargs),metrics=lambda:{}))
    seen=[];real=Iris3BArchHandler.train_step
    def train_step(self,trainer,ctx):
        if epoch_crops and ctx.latents.mean()>.8:
            assert trainer.crop_planner is not None
        seen.append((ctx.latents.detach().clone(),ctx.text_embeddings.detach().clone()))
        return real(self,trainer,ctx)
    monkeypatch.setattr(Iris3BArchHandler,"train_step",train_step)
    try:
        before={name:value.clone() for name,value in owner.transformer.state_dict().items()}
        owner.train([data],num_epochs=1,total_steps=profile+2,batch_size=1,optimizer_type="adamw",
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=epoch_crops,base_resolutions=[32],
            text_encoding_mode=text_mode,latent_encoding_mode=requested_mode)
        assert collectors[0]._stop.is_set()
        assert owner._latent_encoding_mode=="onthefly_gpu"
        assert len(seen)==profile+2
        injected=[pair for pair in seen if pair[0].mean()>.8]
        assert len(injected)==1 and injected[0][0].shape[:2]==(profile+1,3)
        if not epoch_crops:assert injected[0][0].shape[-2:]==(32,32)
        torch.testing.assert_close(injected[0][0],torch.full_like(injected[0][0],240/127.5-1))
        assert torch.isfinite(injected[0][1]).all() and not torch.equal(injected[0][1][:1],seen[0][1][:1])
        assert any(not torch.equal(value,before[name]) for name,value in owner.transformer.state_dict().items())
        assert list(owner.output_dir.glob(f"*step_{profile+2:06d}.safetensors"))
        assert collectors[0].get_metrics()["total_injected_batches"]==1
        expected=dict(static_queries=["fox","tree"],bucket_resolutions=owner._danbooru_injection_buckets([32]),
            weight_static=2.,weight_deficiency=.5,min_score=12,max_posts_per_query=7,api_interval=.125,
            dl_speed_kbps=321,buffer_size=5,include_rating_tag=True,max_caption_tags=3,
            quality_tag_enable=True,quality_tag_thresholds="10 high quality, -10 low quality",
            quality_tag_attach_negative=True,control_dir=str(owner.output_dir))
        actual=constructor[0];assert all(actual[key]==value for key,value in expected.items())
        assert set(actual["deficiency_queries"])=={"red_fox","rare_tail","green_eye"}
        assert monitor==[dict(enabled=False,degraded_kbps=120,min_slow_streak=3,min_slow_seconds=4.,cooldown_seconds=5.)]
        caption=owner._danbooru_caption_config
        assert {key:caption[key] for key in ("caption_dropout_rate","keep_tokens","shuffle_tokens",
            "shuffle_keep_first_n","tag_dropout_rate","tag_dropout_keep_first_n")}==dict(
            caption_dropout_rate=0.,keep_tokens=1,shuffle_tokens=True,shuffle_keep_first_n=1,
            tag_dropout_rate=.25,tag_dropout_keep_first_n=1)
        assert all(call[1]["min_score"]==12 for call in clients[0].calls)
    finally:owner.cleanup()
    assert collectors[0]._stop.is_set()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("value",["true",1,None])
def test_invalid_raw_enable_refused_before_load(package,tmp_path,monkeypatch,value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*args,**kwargs):pytest.fail("invalid enable reached model weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="danbooru_aug_enable"):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
            train_config={"danbooru_aug_enable":value})


@pytest.mark.parametrize("method",["lora","full_finetune"])
@pytest.mark.parametrize("profile",[0,1])
def test_api_and_yaml_preserve_online_recipe(package,method,profile):
    import yaml
    from api.routes import TrainingRunCreateRequest
    options=settings(profile)
    request=TrainingRunCreateRequest(training_method=method,base_model_path=str(package),
        latent_encoding_mode="pre_encoded_cache",**options)
    restored=TrainingRunCreateRequest.model_validate(yaml.safe_load(yaml.safe_dump(request.model_dump())))
    assert restored.latent_encoding_mode=="pre_encoded_cache"
    assert all(getattr(restored,key)==value for key,value in options.items())


@pytest.mark.parametrize("method",["full","lora"])
def test_injected_epoch_crops_reach_full_and_lora(tmp_path,monkeypatch,method):
    test_injected_rgb_and_caption_reach_actual_training(tmp_path,monkeypatch,method,"cpu_prefetch","pre_encoded_cache",0,True)
