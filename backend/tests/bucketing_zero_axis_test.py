"""Alignment must not introduce empty axes into the image bucket table."""
import pytest
from core.training.bucketing import RESOLUTIONS_1024,get_bucket_sizes,get_bucket_for_image_size,BucketResolution
from core.training.crop_planner import CropPlanner


@pytest.mark.parametrize('resolution,alignment',[(64,64),(128,64),(64,32),(128,32),(512,8),(1024,8)])
def test_bucket_tables_have_positive_aligned_axes(resolution,alignment):
    buckets=get_bucket_sizes(resolution,alignment)
    assert buckets and all(b.width>=alignment and b.height>=alignment and b.width%alignment==b.height%alignment==0 for b in buckets)


def test_existing_full_resolution_bucket_order_is_preserved():
    assert get_bucket_sizes(1024,8)==RESOLUTIONS_1024


@pytest.mark.parametrize('size,expected',[((320,192),(128,64)),((192,320),(64,128))])
def test_low_resolution_bucket_selection_excludes_empty_axes(size,expected):
    assert get_bucket_for_image_size(*size,get_bucket_sizes(64,64),divisibility=64)==BucketResolution(64,64)
    assert get_bucket_for_image_size(*size,get_bucket_sizes(128,64),divisibility=64)==BucketResolution(*expected)


@pytest.mark.parametrize('max_prob',[0.,1.])
def test_low_resolution_full_crop_has_a_real_window(max_prob):
    from api.param_defaults import TRAINING_DEFAULTS
    planner=CropPlanner(dict(TRAINING_DEFAULTS,crop_augment_enable=True,crop_full_image_prob=1.,crop_max_bucket_prob=max_prob),[64],divisibility=64)
    for size in [(320,192),(192,320)]:
        spec=planner.spec_for(0,'source',*size)
        assert spec.bucket_w==spec.bucket_h==64
        assert spec.crop_box[2]>0 and spec.crop_box[3]>0
