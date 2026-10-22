"""Rapid/concurrent saves preserve prior files and explicit-name refusal."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image
import pytest
from config.settings import settings
from utils import image_utils


@pytest.fixture
def frozen_output(tmp_path, monkeypatch):
    class FixedClock:
        @staticmethod
        def now():
            return datetime(2026, 10, 10, 12, 0, 0)
    monkeypatch.setattr(image_utils, "datetime", FixedClock)
    monkeypatch.setattr(settings, "outputs_dir", str(tmp_path))
    return tmp_path


def test_same_second_and_seed_preserve_both_images_and_metadata(frozen_output):
    first = image_utils.save_image_with_metadata(Image.new("RGB", (8, 8), "red"), {"seed": 14, "prompt": "red"})
    before = (frozen_output / first).read_bytes()
    second = image_utils.save_image_with_metadata(Image.new("RGB", (8, 8), "blue"), {"seed": 14, "prompt": "blue"})
    assert first != second and (frozen_output / first).read_bytes() == before
    with Image.open(frozen_output / first) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0) and image.info["prompt"] == "red"
    with Image.open(frozen_output / second) as image:
        assert image.getpixel((0, 0)) == (0, 0, 255) and image.info["prompt"] == "blue"


def test_concurrent_identical_seed_writers_never_share_outputs(frozen_output):
    def save(index):
        image = Image.new("RGB", (8, 8), (index, 80, 120))
        return image_utils.save_image_with_metadata(image, {"seed": 14, "prompt": str(index)})
    with ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(save, range(24)))
    assert len(set(names)) == 24
    for index, name in enumerate(names):
        with Image.open(frozen_output / name) as image:
            assert image.getpixel((0, 0)) == (index, 80, 120)
            assert image.info["prompt"] == str(index)


def test_explicit_name_still_refuses_overwrite(frozen_output):
    first = image_utils.save_image_with_metadata(Image.new("RGB", (8, 8), "red"), {}, output_filename="fixed.png")
    before = (frozen_output / first).read_bytes()
    with pytest.raises(FileExistsError):
        image_utils.save_image_with_metadata(Image.new("RGB", (8, 8), "blue"), {}, output_filename="fixed.png")
    assert (frozen_output / first).read_bytes() == before


def test_failed_save_removes_only_its_reserved_output(frozen_output):
    original = image_utils.save_image_with_metadata(Image.new("RGB", (8, 8)), {"seed": 14})
    before = (frozen_output / original).read_bytes()
    class FailingImage:
        def save(self, *args, **kwargs):
            raise RuntimeError("write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        image_utils.save_image_with_metadata(FailingImage(), {"seed": 14})
    assert list(frozen_output.glob("*.png")) == [frozen_output / original]
    assert (frozen_output / original).read_bytes() == before
