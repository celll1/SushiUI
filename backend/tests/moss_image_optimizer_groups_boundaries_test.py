"""Architecture and public-contract combinations for MOSS optimizer partitions."""
import pytest
from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation as run_actual


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['residual','parent','hybrid'])
def test_structural_grouped_continuation(tmp_path,monkeypatch,method,profile):
    run_actual(tmp_path,monkeypatch,method,profile=profile)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_packed_source_grouped_continuation(tmp_path,monkeypatch,method):
    run_actual(tmp_path,monkeypatch,method,packed=True)


@pytest.mark.parametrize('method',['full','lora'])
def test_adafactor_grouped_continuation(tmp_path,monkeypatch,method):
    run_actual(tmp_path,monkeypatch,method,optimizer='adafactor',mnt=1)


@pytest.mark.parametrize('method',['full','lora'])
def test_component_schedules_and_depth_decay(tmp_path,monkeypatch,method):
    run_actual(tmp_path,monkeypatch,method,lr_options=dict(lr_layer_decay=.8,
        lr_group_schedules=dict(unet='cosine',adapter='constant',text_encoder='linear')))


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_changed_group_recipe_refuses(tmp_path,monkeypatch,method):
    run_actual(tmp_path,monkeypatch,method,corrupt=True)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_group_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(num_optimizer_groups=3,blocks_to_swap=3,block_swap_ring_size=2,optimizer='adamw',
            gradient_checkpointing=True,gradient_accumulation_steps=1,use_ema=False))


@pytest.mark.parametrize('method',['full','lora'])
def test_bf16_grouped_continuation(tmp_path,monkeypatch,method):
    run_actual(tmp_path,monkeypatch,method,dtype='bf16')
