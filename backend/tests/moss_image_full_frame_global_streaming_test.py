"""Whole-canvas global summaries retain method ownership and saved contracts."""
import pytest


@pytest.mark.parametrize('method',['full','relora'])
def test_full_canvas_global_qwen_pending_generation(tmp_path,monkeypatch,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'gated',True,
        partitioned=False,global_summary=True,depth_kind='combined')


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_full_canvas_frozen_global_qwen_ema_pending(tmp_path,monkeypatch,method):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'gated',True,False,
        global_summary=True,depth_kind='combined' if method=='lora' else None)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_full_canvas_global_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_global_test import OPTIONS
    root=tmp_path/'source';root.mkdir();source(root,'gated')
    config=dict(OPTIONS,blocks_to_swap=1,optimizer='adamw',gradient_checkpointing=True,
        block_swap_h2d_only=method in ('lora','controlnet'),dit_partition_training_enabled=False,
        full_finetune_dequantize_int8_base=method in ('full_finetune','relora'))
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=config)
