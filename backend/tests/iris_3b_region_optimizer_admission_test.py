"""Resident regions retain GPU optimizer admission without mutable-swap gates."""
from types import SimpleNamespace
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
@pytest.mark.parametrize('optimizer',['adamw8bit','adamw8bit_ringbuffer'])
def test_resident_region_request_yaml_preserves_optimizer_and_inactive_swap_flags(tmp_path,monkeypatch,method,source,optimizer):
    from iris_3b_partition_training_test import test_public_api_yaml_runner_contract_and_restore as public
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.training_memory import validate_configuration
    public(tmp_path,monkeypatch,method,source,stochastic_options=dict(optimizer=optimizer,
        blocks_to_swap=0,num_optimizer_groups=0,gradient_checkpointing=False,block_swap_h2d_only=True))
    _,cfg,_=fixture()
    owner=SimpleNamespace(blocks_to_swap=0,num_optimizer_groups=0,device='cuda',
        gradient_checkpointing=False,config=dict(optimizer=optimizer,block_swap_h2d_only=True,
            dit_partition_training_enabled=True))
    validate_configuration(owner,cfg.model)
