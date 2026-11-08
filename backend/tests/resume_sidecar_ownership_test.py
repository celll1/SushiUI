"""State and moments belong to the checkpoint actually loaded across run names."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None

from core.training.base_trainer import BaseTrainer,all_optimizers
from resume_epoch_bookkeeping_test import StateHarness
from fused_optimizer_group_resume_test import _single_probe,_fused_probe,_train,_moments,_moments_equal


@pytest.mark.parametrize('entry_name', ['donor_step_000040.safetensors',
    'donor_step_000040.safetensors.index.json','donor_step_000040'])
@pytest.mark.parametrize('suffix',['_state.json','_optimizer.pt','_ema_state.pt'])
def test_actual_loaded_entry_owns_each_sidecar(tmp_path,entry_name,suffix):
    source=tmp_path/'source'/entry_name
    source.parent.mkdir()
    if '.' in entry_name:source.write_text('synthetic entry')
    else:source.mkdir()
    owner=SimpleNamespace(_loaded_checkpoint_path=str(source),resume_from_checkpoint='latest',
        output_dir=tmp_path/'destination',run_name='other',is_anima=True)
    expected=source.parent/('donor_step_000040'+suffix)
    actual=BaseTrainer._resume_sidecar_path(owner,40,suffix)
    assert actual==expected
    assert not torch.cuda.is_initialized()


def test_source_state_wins_over_same_step_destination_decoy_and_is_not_overwritten(tmp_path):
    source=StateHarness(tmp_path/'source')
    source.output_dir.mkdir()
    source.save_training_state(40,2,17)
    checkpoint=source.output_dir/f'{source.run_name}_step_000040.safetensors'
    checkpoint.write_bytes(b'synthetic weights')
    state_path=checkpoint.with_name(checkpoint.stem+'_state.json')
    original=state_path.read_bytes()
    destination=StateHarness(tmp_path/'destination')
    destination.output_dir.mkdir()
    destination.run_name='other'
    destination.save_training_state(40,0,0)
    destination._loaded_checkpoint_path=str(checkpoint)
    destination.resume_from_checkpoint=str(checkpoint)
    state=destination.load_training_state(40)
    assert (state['epoch'],state['batch_idx'],state['global_step'])==(2,17,40)
    assert state_path.read_bytes()==original
    assert any(p.read_bytes()==original for p in (source.output_dir/'.resume_state_history').glob('*.json'))
    destination.save_training_state(41,2,18)
    assert (destination.output_dir/'other_step_000041_state.json').exists()
    assert state_path.read_bytes()==original


@pytest.mark.parametrize('groups',[0,3])
def test_real_optimizer_moments_come_from_loaded_source_not_destination(tmp_path,groups):
    factory=_fused_probe if groups else _single_probe
    source=factory(tmp_path/'source');source.output_dir.mkdir()
    _train(source,steps=3)
    source.save_optimizer_state(40)
    checkpoint=source.output_dir/f'{source.run_name}_step_000040.safetensors'
    checkpoint.write_bytes(b'synthetic weights')
    decoy=factory(tmp_path/'destination');decoy.output_dir.mkdir()
    decoy.run_name='other';_train(decoy,steps=7);decoy.save_optimizer_state(40)
    target=factory(decoy.output_dir)
    target.run_name='other'
    target._loaded_checkpoint_path=str(checkpoint)
    target.resume_from_checkpoint='latest'
    assert target.load_optimizer_state(40)
    assert _moments_equal(_moments(source),_moments(target))
    assert {float(v['step']) for o in all_optimizers(target) for v in o.state.values()}=={3.}
    assert not torch.cuda.is_initialized()


def test_missing_source_sidecar_does_not_select_destination_decoy(tmp_path):
    source=tmp_path/'donor_step_000040.safetensors';source.write_bytes(b'synthetic weights')
    decoy=tmp_path/'other_step_000040_state.json';decoy.write_text('{}')
    owner=SimpleNamespace(_loaded_checkpoint_path=str(source),output_dir=tmp_path,run_name='other')
    result=BaseTrainer._resume_sidecar_path(owner,40,'_state.json')
    assert result!=decoy and not result.exists()


def test_future_step_after_resume_still_uses_destination(tmp_path):
    owner=SimpleNamespace(_loaded_checkpoint_path=str(tmp_path/'donor_step_000040.safetensors'),
        output_dir=tmp_path/'destination',run_name='other')
    assert BaseTrainer._resume_sidecar_path(owner,41,'_state.json')==owner.output_dir/'other_step_000041_state.json'
