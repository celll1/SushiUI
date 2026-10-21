"""Explicit FP32 DoRA/DoHa/DoKr across MOSS execution and continuation policies."""
import pytest
import moss_image_materialized_lora_execution_test as execution
from moss_image_additive_execution_test import install_family


@pytest.mark.parametrize('family', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('role,kind,optimizer', execution.CASES)
def test_decomposed_execution_update_and_pending_resume(tmp_path, monkeypatch, family, role, kind, optimizer):
    install_family(monkeypatch, family, decompose=True)
    execution.test_execution_policies_match_resident_updates_and_resume_without_seed(tmp_path, monkeypatch, role, kind, optimizer)


@pytest.mark.parametrize('family', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('change', [dict(cpu_offload_checkpointing=False), dict(dit_partition_training_enabled=False)])
def test_decomposed_changed_execution_recipe_refuses_before_updates(tmp_path, monkeypatch, family, change):
    install_family(monkeypatch, family, decompose=True)
    execution.test_changed_execution_recipe_refuses_resume_before_updates(tmp_path, monkeypatch, change)
