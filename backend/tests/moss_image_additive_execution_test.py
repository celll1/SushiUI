"""Materialized LoHa/LoKr preserve updates across CPU execution policies."""
import pytest
from safetensors import safe_open
import moss_image_materialized_lora_execution_test as execution
from moss_image_additive_materialization_test import owner
from moss_image_relora_materialization_test import source
from moss_image_control_training_test import dataset, train


def install_family(monkeypatch, family, *, decompose=False):
    original = execution.owner
    def seed(root, role, parent=False):
        source(root, parent=parent)
        trainer = owner(root, root/'seed', role, family, decompose=decompose)
        train(trainer, dataset(root), total_steps=1, text_encoding_mode='onthefly_gpu' if execution.ROLES[role][2] else 'swap_onthefly')
        path = trainer.output_dir/f'{trainer.run_name}_step_000001.safetensors'
        with safe_open(str(path), framework='pt', device='cpu') as handle: metadata = handle.metadata()
        return trainer, path, metadata
    def configured(*args, **kwargs):
        return original(*args, **kwargs, adapter_algorithm=family, alpha=3, decompose=decompose)
    monkeypatch.setattr(execution, 'seed', seed)
    monkeypatch.setattr(execution, 'owner', configured)


@pytest.mark.parametrize('family', ['loha', 'lokr'])
@pytest.mark.parametrize('role,kind,optimizer', execution.CASES)
def test_additive_execution_policies_update_and_resume(tmp_path, monkeypatch, family, role, kind, optimizer):
    install_family(monkeypatch, family)
    execution.test_execution_policies_match_resident_updates_and_resume_without_seed(tmp_path, monkeypatch, role, kind, optimizer)


@pytest.mark.parametrize('family', ['loha', 'lokr'])
@pytest.mark.parametrize('change', [dict(cpu_offload_checkpointing=False), dict(dit_partition_training_enabled=False)])
def test_additive_changed_execution_recipe_refuses_before_updates(tmp_path, monkeypatch, family, change):
    install_family(monkeypatch, family)
    execution.test_changed_execution_recipe_refuses_resume_before_updates(tmp_path, monkeypatch, change)
