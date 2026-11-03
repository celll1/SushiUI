"""Public MOSS dispatcher transport preserves schema-owned execution controls."""
from types import SimpleNamespace
import pytest
import torch
from core.training.base_trainer import BaseTrainer


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('transfer',['sync','async'])
def test_public_create_edit_yaml_dispatch_controls(tmp_path,monkeypatch,method,transfer):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=dict(
        activation_dispatch_enable=True,activation_dispatch_allow_batch_reduction=False,
        activation_dispatch_margin_gb=0.,activation_dispatch_seed_coef=.125,activation_dispatch_residual_frac=.5,
        activation_dispatch_threshold_mb=0,activation_offload_transfer_mode=transfer,
        async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=64))


def test_cpu_tensor_fallback_never_queries_cuda(monkeypatch):
    def forbidden():raise AssertionError('CPU fallback queried CUDA')
    monkeypatch.setattr(torch.cuda,'is_available',forbidden)
    assert BaseTrainer._activation_dispatch_begin(SimpleNamespace(device='cpu',activation_dispatch_enable=True),torch.zeros(1,128,4,4))==(None,None)
    assert not torch.cuda.is_initialized()
