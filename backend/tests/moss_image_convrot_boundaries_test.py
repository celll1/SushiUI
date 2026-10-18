"""Caption/text scopes, cache-policy continuation, swap, depth and public inputs."""
import pytest
import torch


@pytest.mark.parametrize('mode',['dequant','transient_bf16','cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('scope',['caption','text'])
def test_caption_and_text_pending_generation(tmp_path,monkeypatch,mode,scope):
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation
    test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,mode,'gated',True,scope=scope)


@pytest.mark.parametrize('resume_mode',['transient_bf16','prefetch_bf16'])
def test_equivalent_backward_policies_can_resume(tmp_path,monkeypatch,resume_mode):
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation
    test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,'cached_bf16','native',True,resume_mode=resume_mode)


@pytest.mark.parametrize('mode',['dequant','transient_bf16'])
def test_corrupt_saved_base_function_refuses(tmp_path,monkeypatch,mode):
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation
    test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,mode,'native',True,corrupt=True)


@pytest.mark.parametrize('partitioned',[False,True])
def test_transient_frozen_block_streaming(tmp_path,monkeypatch,partitioned):
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation
    test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,'transient_bf16','hybrid_recompute',partitioned,
        depth_kind='combined',blocks=3)


@pytest.mark.parametrize('mode',['cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('kind',['combined','folded'])
def test_cache_depth_and_partition_replay(tmp_path,monkeypatch,mode,kind):
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation
    test_actual_qwen_pending_optimizer_preview_and_generation(tmp_path,monkeypatch,mode,'gated',True,depth_kind=kind)


@pytest.mark.parametrize('mode',['dequant','transient_bf16','cached_bf16','prefetch_bf16'])
def test_public_create_edit_yaml(tmp_path,monkeypatch,mode):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native',packed=True)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',model_path_override=str(root/'base'),
        extra_training_options=dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16',
            qwen_convrot_backward_cache_blocks=3,qwen_convrot_backward_prefetch_depth=1))


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
def test_sampler_receipt_declares_and_clears_base_function(tmp_path,monkeypatch,function):
    from moss_image_convrot_generation_test import loaded,artifact
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    model=loaded(tmp_path,monkeypatch).eval();path,_,_=artifact(tmp_path,model,function)
    session=make_session(str,lambda *a:None);owner=component(model)
    load_session(session,[dict(path=str(path))],model,owner)
    receipt={};text=torch.randn(1,5,model.config.text_dim,dtype=torch.bfloat16)
    def sample():
        with torch.no_grad():return sample_latents(model,MOSSImageScheduler(),text,None,negative=None,negative_mask=None,
            height=32,width=32,steps=1,cfg=1.,generator=torch.Generator().manual_seed(17),uncond_skip_layers=[],
            slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,receipt=receipt)
    sample();assert receipt['convrot_base_forward']['declared_adapters'][0]['base_function']==function
    session.unload([owner]);sample();assert 'convrot_base_forward' not in receipt
