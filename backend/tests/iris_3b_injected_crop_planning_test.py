"""Real seeded planner grouping for injected compressed image headers."""
import io
from PIL import Image
from core.training.crop_planner import CropPlanner
from core.models.iris_3b.online_crops import plan_batches


def test_real_crop_planner_groups_shapes_preserves_payload_and_excludes_unfit():
    buffer=io.BytesIO();Image.new("RGBA",(128,96),(30,70,120,80)).save(buffer,format="PNG")
    payload=buffer.getvalue();dataset=object()
    batch=[(dict(image_path=f"danbooru://{100+i}",caption=f"caption {i}",width=64,height=64,
        _danbooru_image_bytes=payload,_danbooru=True),dataset) for i in range(24)]
    config=dict(seed=17,crop_augment_enable=True,crop_full_image_prob=0.,crop_max_bucket_prob=.5,
        crop_min_area_ratio=.3,crop_min_short_side_px=16,crop_aspect_mode="free")
    planner=CropPlanner(config,[32,64],"max",16)
    groups=plan_batches(batch,planner,3,set())
    assert len(groups)>1
    flattened=[pair for group in groups for pair in group]
    assert len(flattened)==len(batch)
    assert {item["image_path"] for item,_ in flattened}=={item["image_path"] for item,_ in batch}
    for group in groups:
        assert len({(item["width"],item["height"]) for item,_ in group})==1
        for item,owner in group:
            spec=planner.spec_for(3,item["image_path"],128,96)
            assert item["_crop_spec"]==spec and (item["width"],item["height"])==(spec.bucket_w,spec.bucket_h)
            assert item["_danbooru_image_bytes"] is payload and owner is dataset
    assert all("_crop_spec" not in item and item["width"]==64 and item["height"]==64 for item,_ in batch)
    again=plan_batches(batch,planner,3,set())
    assert groups==again
    shape=(groups[0][0][0]["width"],groups[0][0][0]["height"])
    allowed=plan_batches(batch,planner,3,{shape})
    assert sum(map(len,allowed))==len(batch)-len(groups[0])
    assert all((item["width"],item["height"])!=shape for group in allowed for item,_ in group)
    assert plan_batches(batch,planner,3,{(item["width"],item["height"]) for item,_ in flattened})==[]
    next_epoch=plan_batches(batch,planner,4,set())
    current={item["image_path"]:item["_crop_spec"] for item,_ in flattened}
    assert any(current[item["image_path"]]!=item["_crop_spec"] for group in next_epoch for item,_ in group)
