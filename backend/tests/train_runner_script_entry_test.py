"""The production worker launches the runner as a file without a package."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from textwrap import dedent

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


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows worker shutdown')
@pytest.mark.parametrize('fail_close', [False, True])
def test_stopped_script_finishes_exit_hooks_before_releasing_process(fail_close, tmp_path):
    backend = Path(__file__).resolve().parents[1]
    runner = backend / 'core/training/train_runner.py'
    config = tmp_path / 'config.yaml'
    config.write_text(json.dumps({'job': 'exit-probe', 'config': {'process': [
        {'training_folder': str(tmp_path)}]}}), encoding='utf-8')
    child = dedent('''
        import atexit, gc, runpy, sys
        from pathlib import Path
        from types import SimpleNamespace
        import torch

        torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
        torch.cuda.is_available = lambda: False
        torch.cuda.device_count = lambda: 0
        torch.cuda._lazy_init = lambda: None
        torch._C._cuda_init = lambda: None

        runner, config, fail_close = sys.argv[1:]
        sys.path.insert(0, str(Path(runner).parents[2]))
        import database

        root = Path(config).parent
        def record(event):
            with (root / 'exit-events.txt').open('a', encoding='utf-8') as out:
                out.write(event + '\\n')

        def library_exit_hook():
            assert not torch.cuda.is_initialized()
            record('library-exit')
            print('buffered library output', end='')
            gc.enable()
            gc.callbacks.append(lambda phase, info: record('gc-start') if phase == 'start' else None)

        class StopSession:
            interrupted = False
            def query(self, *args):
                if not self.interrupted:
                    self.interrupted = True
                    raise KeyboardInterrupt
                return self
            def filter(self, *args):
                return self
            def first(self):
                return SimpleNamespace()
            def commit(self):
                record('stop-committed')
                atexit.register(library_exit_hook)
            def close(self):
                record('training-db-closed')
                if fail_close == 'True':
                    raise RuntimeError('synthetic close failure')

        database.ensure_training_schema = lambda: None
        database.get_training_db = lambda: iter([StopSession()])
        database.get_datasets_db = lambda: iter([SimpleNamespace(close=lambda: record('datasets-db-closed'))])
        sys.argv = [runner, config, '1']
        runpy.run_path(runner, run_name='__main__')
    ''')
    result = subprocess.run(
        [str(backend.parent / 'venv/Scripts/python.exe'), '-c', child, str(runner), str(config), str(fail_close)],
        capture_output=True, encoding='utf-8', errors='replace', timeout=120,
    )
    expected = 1 if fail_close else 2
    assert result.returncode == expected, result.stderr
    events = (tmp_path / 'exit-events.txt').read_text(encoding='utf-8').splitlines()
    assert 'buffered library output' in result.stdout
    if fail_close:
        assert events[:4] == ['stop-committed', 'training-db-closed', 'library-exit', 'gc-start']
        assert 'synthetic close failure' in result.stderr
    else:
        assert events == ['stop-committed', 'training-db-closed', 'datasets-db-closed', 'library-exit']
        assert 'Closing training log file...' in next((tmp_path / 'logs').glob('training_*.log')).read_text(encoding='utf-8')
