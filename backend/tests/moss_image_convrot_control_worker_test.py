"""Public API/YAML reaches the actual CPU Control worker with ConvRot ownership."""
import pytest
import torch
from moss_image_convrot_control_test import source


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
def test_public_worker_uses_control_convrot_policy(tmp_path,monkeypatch,mode):
    from moss_image_convrot_cpu_backend import cpu_backend
    import moss_image_online_runner_test as worker
    cpu_backend(monkeypatch);root=tmp_path/'optimized-source';root.mkdir();source(root,'native',True)
    original=worker.public
    def public(*args,**kwargs):
        kwargs['model_path_override']=str(root/'base')
        return original(*args,**kwargs)
    monkeypatch.setattr(worker,'public',public)
    instances=worker.test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,'controlnet',True,'priority',return_instances=True,
        extra_options=dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16',gradient_checkpointing=True,
            latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit'))
    assert len(instances)==1
    owner=instances[0]
    assert owner.moss_convrot_report['mode']==mode
    assert owner.controlnet._moss_convrot_record==owner.moss_convrot_report['record']
    assert owner._optimizer_update_step==2
    assert not any(p.requires_grad for p in owner.transformer.latent_detail_refiner.parameters())
    assert getattr(owner.transformer,'_moss_convrot_cache',None) is None
    assert not torch.cuda.is_initialized()
