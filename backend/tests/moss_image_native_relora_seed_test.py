"""Configured ReLoRA resumes with the default automatic run seed."""
import shutil
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS
from moss_image_native_relora_test import native
from moss_image_relora_accumulation_test import owner
from moss_image_control_training_test import dataset,train


@pytest.mark.parametrize('profile',['hybrid','gated_hybrid'])
def test_native_relora_automatic_seed_restores_exact_pending_run(tmp_path,profile):
    spec=native(tmp_path,profile)
    options=dict(seed=TRAINING_DEFAULTS['seed'],dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run','dit',gas=1,extra=options)
    assert baseline.run_seed_drawn
    items=dataset(tmp_path);train(baseline,items,total_steps=4,save_every_n_steps=3)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000003*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'dit',gas=1,resume='latest',extra=dict(seed=TRAINING_DEFAULTS['seed']))
    train(resumed,items,total_steps=4,resume='latest')
    assert resumed.run_seed==baseline.run_seed
    for key,value in baseline.transformer.state_dict().items():
        torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=0,rtol=0)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==actual.keys()
    for index,values in expected.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][name],atol=0,rtol=0)
            else:assert value==actual[index][name]
    assert not torch.cuda.is_initialized()


def test_native_source_identity_ignores_owned_initialization_but_binds_frozen_weights(tmp_path):
    from core.models.moss_image.relora import parent_source_digest
    spec=native(tmp_path,'hybrid')
    first=owner(tmp_path,tmp_path/'first','dit',extra=dict(seed=17,dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    second=owner(tmp_path,tmp_path/'second','dit',extra=dict(seed=99,dit_rewiring_mode='configure',dit_rewiring_spec=spec))
    assert first._moss_relora_base_digest==second._moss_relora_base_digest
    assert any(not torch.equal(value,second.transformer.rewiring_modules.state_dict()[key])
        for key,value in first.transformer.rewiring_modules.state_dict().items())
    excluded=('rewiring_modules.','rewiring_preservation.')
    before=parent_source_digest(first.transformer,exclude_prefixes=excluded)
    with torch.no_grad():first.transformer.video_embedder.weight.add_(.001)
    assert parent_source_digest(first.transformer,exclude_prefixes=excluded)!=before
    assert not torch.cuda.is_initialized()
