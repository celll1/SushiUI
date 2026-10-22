"""The production worker launches the runner as a file without a package."""
from copy import deepcopy
from pathlib import Path
import runpy

import pytest
import torch

from api.param_defaults import TRAINING_DEFAULTS
from core.model_loader import ModelLoader


@pytest.fixture(scope='module')
def script():
    path=Path(__file__).resolve().parents[1]/'core/training/train_runner.py'
    values=runpy.run_path(str(path),run_name='training_worker_probe')
    assert not values['__package__']
    return values


def test_script_preflights_process_before_dataset_work(script,monkeypatch):
    monkeypatch.setattr(ModelLoader,'detect_model_type',staticmethod(lambda *args,**kwargs:'sdxl'))
    train=deepcopy(TRAINING_DEFAULTS)
    document={'config':{'name':'entry-probe','process':[{'train':train,'network':{'type':'full_finetune'}}]}}
    _,actual,_,method=script['_prepare_training_process_config'](document,'entry-probe')
    assert method=='full_finetune' and actual is train
    assert not torch.cuda.is_initialized()


def test_script_runs_sensenova_sampling_diagnostic(script):
    tail,weight=script['_sensenova_timestep_probe'](deepcopy(TRAINING_DEFAULTS['timestep_sampling']),0.01)
    assert 0<=tail<=1 and weight>0
    assert not torch.cuda.is_initialized()
