"""Dataset indexing and clip decoding for animated image sources."""
import asyncio
from dataclasses import replace
import shutil
import subprocess

from PIL import Image, features
import pytest


def animation(path):
    frames = [Image.new("RGB", (12, 8), color) for color in ("red", "lime", "blue")]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[100, 300, 100], loop=0, lossless=True)


@pytest.mark.parametrize("suffix", ("gif", "webp"))
def test_variable_frame_delays_and_native_indices(tmp_path, suffix):
    if suffix == "webp" and not features.check("webp"):
        pytest.skip("Pillow WebP support is unavailable")
    from core.models.components.wiring import LTX2_TEMPORAL
    from core.training.video_loader import load_clip
    from utils.dataset_scanner import extract_poster_frame, probe_video_metadata

    path = tmp_path / f"animation.{suffix}"
    animation(path)
    probe = probe_video_metadata(str(path))
    assert probe == dict(video_path=str(path), fps=6, num_frames=3, duration=.5, width=12, height=8, codec=suffix)
    poster = tmp_path / "poster.png"
    assert extract_poster_frame(str(path), str(poster))
    with Image.open(poster) as image:
        assert image.getpixel((1, 1)) == (255, 0, 0)
    spec = replace(LTX2_TEMPORAL, frame_multiple=1, min_decodable_frames=1, fps_fixed=10)
    clip = load_clip(str(path), 5, target_w=12, target_h=8, spec=spec)
    assert clip[:, :, 0, 0].argmax(1).tolist() == [0, 1, 1, 1, 2]
    indexed = load_clip(str(path), 3, target_w=12, target_h=8, spec=replace(spec, fps_fixed=None))
    assert indexed[:, :, 0, 0].argmax(1).tolist() == [0, 1, 2]


def test_scan_updates_existing_animated_webp_and_preserves_caption(tmp_path, monkeypatch):
    if not features.check("webp"):
        pytest.skip("Pillow WebP support is unavailable")
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from core.datasets import scanning
    from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem
    from utils import dataset_structure_detector, taglist_loader

    webp = tmp_path / "existing.webp"
    animation(webp)
    animation(tmp_path / "new.gif")
    Image.new("RGB", (12, 8), "black").save(tmp_path / "static.webp")
    monkeypatch.setattr(dataset_structure_detector, "detect_dataset_structure", lambda *a, **k: {"structure_type": "single"})
    monkeypatch.setattr(taglist_loader, "load_all_tags", lambda *a, **k: set())
    monkeypatch.setattr(scanning.taglist_cache, "initialize", lambda *a, **k: None)
    monkeypatch.setattr(scanning, "create_thumbnail", lambda *a, **k: None)
    engine = create_engine(f"sqlite:///{tmp_path / 'datasets.db'}")
    DatasetBase.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as db:
        dataset = Dataset(name="animation", path=str(tmp_path), recursive=True)
        db.add(dataset)
        db.flush()
        legacy = DatasetItem(dataset_id=dataset.id, item_type="single", base_name="existing",
                             image_path=str(webp), width=12, height=8, file_size=webp.stat().st_size)
        db.add(legacy)
        db.flush()
        legacy_id = legacy.id
        db.add(DatasetCaption(item_id=legacy_id, caption_type="tags", content="rating:general", source="manual"))
        db.commit()
        result = asyncio.run(scanning.scan_dataset_index(dataset.id, db))
        assert result["items_found"] == 2
        items = {item.base_name: item for item in db.query(DatasetItem)}
        assert items["existing"].id == legacy_id and items["existing"].item_type == "video"
        assert items["existing"].exif_data["duration"] == .5
        assert items["new"].item_type == "video" and items["new"].exif_data["codec"] == "gif"
        assert items["static"].item_type == "single"
        assert db.query(DatasetCaption).one().content == "rating:general"
        assert dataset.revision == 1


def test_webm_uses_existing_container_path(tmp_path):
    executable = shutil.which("ffmpeg")
    if not executable or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are unavailable")
    from core.models.components.wiring import LTX2_TEMPORAL
    from core.training.video_loader import load_clip
    from utils.dataset_scanner import probe_video_metadata

    path = tmp_path / "container.webm"
    subprocess.run([executable, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=16x16:r=10:d=0.5",
                    "-c:v", "libvpx-vp9", str(path)], check=True, capture_output=True, timeout=20)
    probe = probe_video_metadata(str(path))
    assert probe["codec"] == "vp9" and probe["num_frames"] == 5
    spec = replace(LTX2_TEMPORAL, frame_multiple=1, min_decodable_frames=1)
    clip = load_clip(str(path), 3, target_w=16, target_h=16, spec=spec)
    assert clip.shape == (3, 3, 16, 16)
    assert clip[:, :, 0, 0].argmax(1).tolist() == [0, 0, 0]
