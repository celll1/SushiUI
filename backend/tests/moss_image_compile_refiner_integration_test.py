"""Compiled Full refiners preserve Qwen/EMA/pending continuation and exported generation."""
import pytest
import torch
from moss_image_compile_test import backend


def compiled_owners(monkeypatch):
    import moss_image_unet_partition_test as common
    original=common.training_owner;owners=[]
    def owner(*args,extra=None,**kwargs):
        value=original(*args,extra=dict(extra or {},torch_compile='default',torch_compile_dynamic=False),**kwargs)
        if value.train_text_encoder:
            value._compile_refiner_text_before={name:p.detach().clone() for name,p in value.text_encoder.named_parameters()}
            value._compile_refiner_text_grads=[]
            parameter=next(p for name,p in value.text_encoder.named_parameters() if name.startswith('language_model.') and p.requires_grad)
            value._compile_refiner_text_hook=parameter.register_hook(lambda grad: value._compile_refiner_text_grads.append(float(grad.detach().abs().sum())))
        owners.append(value);return value
    monkeypatch.setattr(common,'training_owner',owner)
    return owners


def assert_compiled(owners,graphs):
    assert owners and graphs
    for trainer in owners:
        report=trainer.transformer._moss_compile_report
        assert all(item['status']=='executed' for item in report['blocks'].values())
        assert all(p.dtype==torch.float32 for p in trainer.transformer.latent_detail_refiner.parameters())
        if trainer.train_text_encoder:
            try:
                assert any(norm>0 for norm in trainer._compile_refiner_text_grads)
                assert any(not torch.equal(p,trainer._compile_refiner_text_before[name]) for name,p in trainer.text_encoder.named_parameters())
            finally:trainer._compile_refiner_text_hook.remove()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_refiner_qwen_ema_pending_generation(tmp_path,monkeypatch,aligned,mode):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    graphs,calls=backend(monkeypatch);owners=compiled_owners(monkeypatch)
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,aligned,mode,
        extra=dict(torch_compile='default',torch_compile_dynamic=False),partitioned=True)
    assert_compiled(owners,graphs)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_full_canvas_refiner_qwen_pending_generation(tmp_path,monkeypatch,mode):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    graphs,calls=backend(monkeypatch);owners=compiled_owners(monkeypatch)
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,False,mode,
        extra=dict(torch_compile='default',torch_compile_dynamic=False),partitioned=False)
    assert_compiled(owners,graphs)


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','base_only'])
def test_actual_pixel_repa_projector_continuation(tmp_path,monkeypatch,aligned,mode):
    from moss_image_partition_refiner_test import test_refiner_partition_repa_projector_updates_and_continues
    graphs,calls=backend(monkeypatch);owners=compiled_owners(monkeypatch)
    test_refiner_partition_repa_projector_updates_and_continues(tmp_path,monkeypatch,aligned,mode)
    assert_compiled(owners,graphs)


def test_public_refiner_compile_create_edit_yaml(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();saved_components(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(root/'base'),
        extra_training_options=dict(torch_compile='default',torch_compile_dynamic=False,
            latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,latent_refiner_training_mode='joint'))
