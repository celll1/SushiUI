"""Abrupt child-process exit during Iris ReLoRA publication and recovery."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from iris_3b_relora_bundle_test import owner, current
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.relora_artifacts import file_digest
from core.models.iris_3b.relora_bundle import recover_transactions, validate_bundle, read_manifest, bundle_path


WORKER = r"""
import os,sys,json,shutil
from pathlib import Path
import torch
torch.cuda.is_available=lambda:False
torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None
sys.path[:0]=['backend','backend/tests']
import api.routes
import core.models.iris_3b.relora_bundle as module
from core.models.iris_3b.relora_artifacts import file_digest
from safetensors import safe_open
from safetensors.torch import load_file,save_file
assert not torch.cuda.is_initialized()
directory=Path(sys.argv[1]);point=sys.argv[2]
source=Path(sys.argv[3]) if len(sys.argv)>3 else directory
transaction=directory/f'.iris-relora-save-{os.getpid()}-crash-probe'
new,old=transaction/'new',transaction/'old'
new.mkdir(parents=True);old.mkdir()
if point=='prejournal':os._exit(91)
adapter=source/'run_step_000002.safetensors'
module._write_journal(transaction,adapter.name)
record=module.read_manifest(adapter)
for name in record['files']:shutil.copyfile(source/name,new/name)
staged=new/adapter.name
with safe_open(str(staged),framework='pt',device='cpu') as handle:metadata=handle.metadata()
tensors=load_file(str(staged));key=next(k for k,v in tensors.items() if v.is_floating_point())
tensors[key]=tensors[key]+.01
save_file(tensors,str(staged),metadata=metadata)
record['files'][adapter.name]=file_digest(staged)
module.bundle_path(staged).write_text(json.dumps(record),encoding='utf-8')
if point=='staging':os._exit(91)
replace=module.os.replace
manifest=module.bundle_path(adapter).name
base=adapter.stem+'_relora_base.safetensors'
def crash(source,target):
    source,target=Path(source),Path(target)
    replace(source,target)
    hit=(point=='backup_marker' and target.parent==old and target.name==manifest
      or point=='backup_base' and target.parent==old and target.name==base
      or point=='install_adapter' and target.parent==directory and source.parent==new and target.name==adapter.name
      or point=='install_base' and target.parent==directory and source.parent==new and target.name==base
      or point=='commit' and target.parent==directory and source.parent==new and target.name==manifest)
    if hit:os._exit(91)
module.os.replace=crash
module._publish(staged,directory,old)
raise RuntimeError('crash point was not reached')
"""


@pytest.mark.parametrize("point", ["prejournal", "staging", "backup_marker", "backup_base", "install_adapter", "install_base", "commit"])
def test_abrupt_process_exit_recovers_exact_old_or_committed_new_bundle(owner, point):
    adapter, original = current(owner)
    process = subprocess.run([sys.executable, "-c", WORKER, str(owner.output_dir), point],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 91, process.stdout+process.stderr
    assert list(owner.output_dir.glob(".iris-relora-save-*"))
    result = recover_transactions(owner.output_dir)
    assert len(result) == 1
    validate_bundle(adapter)
    if point == "commit":
        assert result[0]["outcome"] == "kept_new"
        assert file_digest(adapter) != original[adapter.name]
    else:
        assert {name:file_digest(owner.output_dir/name) for name in original} == original
    assert not list(owner.output_dir.glob(".iris-relora-save-*"))
    assert recover_transactions(owner.output_dir) == []
    assert not torch.cuda.is_initialized()


def transaction_for(owner):
    import core.models.iris_3b.relora_bundle as module
    adapter, _ = current(owner)
    transaction = owner.output_dir/f".iris-relora-save-{os.getpid()}-recover-test"
    (transaction/"new").mkdir(parents=True);(transaction/"old").mkdir()
    module._write_journal(transaction,adapter.name)
    return transaction


def test_live_writer_is_not_recovered(owner):
    transaction = transaction_for(owner)
    assert recover_transactions(owner.output_dir) == []
    assert transaction.is_dir()
    with pytest.raises(ValueError, match="active save"):
        recover_transactions(owner.output_dir, require_quiescent=True)


@pytest.mark.parametrize("fault", ["path", "pid", "schema", "unknown_file"])
def test_invalid_journal_preserves_transaction(owner, fault):
    transaction = transaction_for(owner)
    path = transaction/"transaction.json"
    journal = json.loads(path.read_text(encoding="utf-8"));journal["phase"]="failed"
    if fault == "path":journal["adapter"]="../outside.safetensors"
    elif fault == "pid":journal["pid"]=True
    elif fault == "schema":journal["schema_version"]=True
    else:(transaction/"new"/"foreign.txt").write_text("keep")
    path.write_text(json.dumps(journal),encoding="utf-8")
    with pytest.raises(ValueError):recover_transactions(owner.output_dir)
    assert transaction.is_dir()


def test_resume_constructor_recovers_before_latest_selection(owner):
    from core.training.relora_trainer import ReLoRATrainer
    adapter, original = current(owner)
    process = subprocess.run([sys.executable, "-c", WORKER, str(owner.output_dir), "install_base"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 91, process.stdout+process.stderr
    resumed = ReLoRATrainer(model_path=owner.model_path, output_dir=str(owner.output_dir), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", lora_rank=4, lora_alpha=6, resume_from_checkpoint="latest")
    try:
        assert Path(resumed._loaded_checkpoint_path) == adapter
        assert {name:file_digest(owner.output_dir/name) for name in original} == original
        assert not list(owner.output_dir.glob(".iris-relora-save-*"))
    finally:
        resumed.cleanup()


def test_changed_backup_is_preserved_and_refused(owner):
    adapter, _ = current(owner)
    process = subprocess.run([sys.executable, "-c", WORKER, str(owner.output_dir), "install_base"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 91, process.stdout+process.stderr
    transaction = next(owner.output_dir.glob(".iris-relora-save-*"))
    backup = transaction/"old"/(adapter.stem+"_relora_base.safetensors")
    with backup.open("ab") as stream:
        stream.write(b"changed")
    before = {path.relative_to(transaction).as_posix():file_digest(path) for path in transaction.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="backup SHA-256 mismatch"):
        recover_transactions(owner.output_dir)
    after = {path.relative_to(transaction).as_posix():file_digest(path) for path in transaction.rglob("*") if path.is_file()}
    assert before == after


@pytest.mark.parametrize("point", ["install_adapter", "install_base", "commit"])
def test_crashed_first_publication_is_absent_or_complete(owner, point):
    directory = owner.output_dir.parent/"fresh_run"
    process = subprocess.run([sys.executable, "-c", WORKER, str(directory), point, str(owner.output_dir)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 91, process.stdout+process.stderr
    result = recover_transactions(directory)
    assert len(result) == 1
    if point == "commit":
        assert result[0]["outcome"] == "kept_new"
        validate_bundle(directory/"run_step_000002.safetensors")
    else:
        assert result[0]["outcome"] == "discarded_staging"
        assert list(directory.iterdir()) == []
    assert not list(directory.glob(".iris-relora-save-*"))


def test_recovery_can_restart_after_its_own_abrupt_exit(owner):
    adapter, original = current(owner)
    process = subprocess.run([sys.executable, "-c", WORKER, str(owner.output_dir), "install_base"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 91, process.stdout+process.stderr
    recovery_worker = r"""
import os,sys
from pathlib import Path
import torch
torch.cuda.is_available=lambda:False
torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None
sys.path[:0]=['backend','backend/tests']
import api.routes
import core.models.iris_3b.relora_bundle as module
assert not torch.cuda.is_initialized()
directory=Path(sys.argv[1]);replace=module.os.replace
def crash(source,target):
    source,target=Path(source),Path(target)
    replace(source,target)
    if source.parent.name=='old' and target.parent==directory and target.name.endswith('_relora_base.safetensors'):
        os._exit(92)
module.os.replace=crash
module.recover_transactions(directory)
raise RuntimeError('recovery crash point was not reached')
"""
    process = subprocess.run([sys.executable, "-c", recovery_worker, str(owner.output_dir)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120)
    assert process.returncode == 92, process.stdout+process.stderr
    assert recover_transactions(owner.output_dir)[0]["outcome"] == "restored_old"
    validate_bundle(adapter)
    assert {name:file_digest(owner.output_dir/name) for name in original} == original
    assert not list(owner.output_dir.glob(".iris-relora-save-*"))
