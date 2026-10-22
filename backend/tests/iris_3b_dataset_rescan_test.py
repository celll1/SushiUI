"""Physical rescan and raw snapshot contracts used by Iris training."""
import asyncio
import os
import time
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from database.models import Dataset,DatasetBase
from core.training.dataset_drift import detect_drift,rescan_dataset_inline,normalize_rescan_mode
from core.training.train_runner import get_dataset_items_fast


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("caption_only",[False,True])
@pytest.mark.parametrize("mode",["off","path","smart","force"])
def test_physical_images_and_captions_reach_training_snapshot(tmp_path,monkeypatch,mode,caption_only,method):
    from core.datasets import scanning
    # Thumbnail output is not part of the training snapshot contract.
    monkeypatch.setattr(scanning,"create_thumbnail",lambda *a,**k:None)
    root=tmp_path/"images";root.mkdir()
    for name in ("kept","removed"):
        Image.new("RGB",(32,48),(40,80,120)).save(root/f"{name}.png")
        (root/f"{name}.txt").write_text("old fox",encoding="utf-8")
    engine=create_engine(f"sqlite:///{tmp_path/'datasets.db'}");DatasetBase.metadata.create_all(engine)
    with Session(engine) as db:
        row=Dataset(name="iris calibration",path=str(root));db.add(row);db.commit()
        asyncio.run(rescan_dataset_inline(row.id,db))
        old=get_dataset_items_fast(db,row.id);assert len(old)==2
        if not caption_only:
            (root/"removed.png").unlink()
            Image.new("RGB",(48,32),(80,40,120)).save(root/"new.png")
            (root/"new.txt").write_text("new cat",encoding="utf-8")
        (root/"kept.txt").write_text("updated dog",encoding="utf-8")
        stamp=time.time()+5;os.utime(root/"kept.txt",(stamp,stamp))
        report=detect_drift(row.id,db,check_caption_mtime=mode=="smart")
        assert (report.items_missing,report.items_new)==((0,0) if caption_only else (1,1))
        if mode=="smart":assert report.captions_stale>=1
        if mode!="off" and (mode=="force" or report.has_drift):
            asyncio.run(rescan_dataset_inline(row.id,db))
        snapshot=get_dataset_items_fast(db,row.id)
        assert all(os.path.isfile(item["image_path"]) for item in snapshot)
        if caption_only:
            assert len(snapshot)==2
            assert {item["raw_caption"] for item in snapshot}==({"old fox","updated dog"} if mode in ("smart","force") else {"old fox"})
        elif mode=="off":
            assert len(snapshot)==1 and snapshot[0]["raw_caption"]=="old fox"
        else:
            assert {item["raw_caption"] for item in snapshot}=={"updated dog","new cat"}
            assert {(item["width"],item["height"]) for item in snapshot}=={(32,48),(48,32)}
    engine.dispose()
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    import torch
    training=tmp_path/"training";training.mkdir()
    owner,data,base=setup(training,monkeypatch,"pre_encoded_cache")
    if method=="lora":
        owner.cleanup()
        owner=LoRATrainer(model_path=str(base),output_dir=str(training/"adapter"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
            attention_backend="native",lora_rank=2,lora_alpha=2,
            train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache"})
    data.items=[dict(item,caption=item["raw_caption"]) for item in snapshot]
    before={name:value.detach().clone() for name,value in owner.transformer.state_dict().items()}
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",
            multi_noise_timesteps=2,lr_scheduler_type="constant")
        assert {float(state["step"]) for state in owner.optimizer.state.values()}=={2.}
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
        assert all(torch.isfinite(value).all() for value in owner.transformer.state_dict().values())
    finally:owner.cleanup()


def test_yaml_missing_setting_uses_central_default_and_preserves_legacy_bool():
    from core.training.training_config import _build_train_section
    from api.param_defaults import TRAINING_DEFAULTS
    kwargs=dict(total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch="iris_3b")
    for value in ("off","path","smart","force",True,False,None):
        section=_build_train_section({"rescan_before_training":value},**kwargs)
        assert section["rescan_before_training"] is value or section["rescan_before_training"]==value
    assert _build_train_section({},**kwargs)["rescan_before_training"]==TRAINING_DEFAULTS["rescan_before_training"]
    assert normalize_rescan_mode(True)=="path" and normalize_rescan_mode(False)=="off"
