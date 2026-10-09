"""Real HTTP downloads preserve Iris ReLoRA resume bundles and clean archives."""
import io
import asyncio
import httpx
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest
import torch
from fastapi import FastAPI

from iris_3b_relora_bundle_test import owner, current
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.relora_bundle import bundle_path, validate_bundle
from core.training.relora_trainer import ReLoRATrainer
from api import checkpoint_download, routes


@pytest.fixture
def client(tmp_path):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(output_dir=str(tmp_path/"run"))
    app.dependency_overrides[routes.get_training_db] = lambda: db
    class ASGIClient:
        def get(self, path):
            async def request():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as connection:
                    return await connection.get(path)
            return asyncio.run(request())
    yield ASGIClient(), db
    assert not torch.cuda.is_initialized()


def url(name):
    return "/api/v1/training/runs/1/checkpoints/" + name


@pytest.mark.parametrize("owner", [False, True], indirect=True)
@pytest.mark.parametrize("destination", ["same", "different"])
def test_http_bundle_can_be_extracted_and_resumed(owner, client, tmp_path, monkeypatch, destination):
    adapter, identities = current(owner)
    response = client[0].get(url(adapter.name))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert adapter.stem + ".zip" in response.headers["content-disposition"]
    extracted = tmp_path/"extracted"
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == set(identities)
        archive.extractall(extracted)
    assert validate_bundle(extracted/adapter.name) == validate_bundle(adapter)
    output = extracted if destination == "same" else tmp_path/"continuation"
    resumed = ReLoRATrainer(model_path=owner.model_path, output_dir=str(output), device="cpu",
        weight_dtype="fp32", training_dtype="fp32", vae_dtype="fp32", mixed_precision=False,
        attention_backend="native", lora_rank=4, lora_alpha=6, relora_merge_every=1,
        restart_warmup_steps=0, resume_from_checkpoint=str(extracted/adapter.name),
        train_config={"seed":17, "use_ema":owner.use_ema, "ema_device":"cpu"})
    loaded=[]
    original = resumed.load_optimizer_state
    def load(*args, **kwargs):
        result=original(*args, **kwargs); loaded.append(result); return result
    monkeypatch.setattr(resumed,"load_optimizer_state",load)
    ema_loaded=[]; original_ema=resumed.load_ema_state
    def load_ema(*args, **kwargs):
        result=original_ema(*args, **kwargs); ema_loaded.append(result); return result
    monkeypatch.setattr(resumed,"load_ema_state",load_ema)
    try:
        resumed.train([owner._test_dataset], num_epochs=3, total_steps=3, batch_size=1,
            resume_from_checkpoint=resumed.resume_from_checkpoint, save_every_n_steps=1,
            sample_every_n_steps=0, enable_bucketing=False, base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache", latent_encoding_mode="onthefly_gpu")
        assert loaded == [True]
        assert ema_loaded == [owner.use_ema]
        if owner.use_ema:
            assert resumed._ema_step_counter == owner._ema_step_counter + 1
        assert resumed.output_dir == output and resumed.run_name == output.name
        assert resumed.merge_count == owner.merge_count + 1
        state=json.loads((output/f"{output.name}_step_000003_state.json").read_text(encoding="utf-8"))
        assert state["global_step"] == 3
        validate_bundle(output/f"{output.name}_step_000003.safetensors")
    finally:
        resumed.cleanup()


@pytest.mark.parametrize("fault", ["missing_manifest", "missing_base", "optimizer_bytes", "escape"])
def test_invalid_bundle_is_409_and_temp_archive_is_removed(owner, client, monkeypatch, fault):
    adapter, _ = current(owner)
    if fault == "missing_manifest":
        bundle_path(adapter).unlink()
    elif fault == "missing_base":
        adapter.with_name(adapter.stem+"_relora_base.safetensors").unlink()
    elif fault == "optimizer_bytes":
        with adapter.with_name(adapter.stem+"_optimizer.pt").open("ab") as handle: handle.write(b"changed")
    else:
        record=json.loads(bundle_path(adapter).read_text(encoding="utf-8"))
        record["files"]["../outside"]="a"*64
        bundle_path(adapter).write_text(json.dumps(record),encoding="utf-8")
    created=[]; original=checkpoint_download.tempfile.mkdtemp
    def temporary(**kwargs):
        path=original(**kwargs); created.append(Path(path)); return path
    monkeypatch.setattr(checkpoint_download.tempfile,"mkdtemp",temporary)
    response=client[0].get(url(adapter.name))
    assert response.status_code == 409
    assert created and all(not path.exists() for path in created)


@pytest.mark.parametrize("changed", ["member", "manifest"])
def test_change_while_exporting_never_serves_mixed_bundle(owner, client, monkeypatch, changed):
    adapter, _ = current(owner)
    original=ZipFile.open
    applied=[]
    def open_zip(archive,name,mode="r",*args,**kwargs):
        if mode == "w" and not applied:
            target=adapter.parent/name if changed == "member" else bundle_path(adapter)
            with target.open("ab") as handle: handle.write(b" ")
            applied.append(True)
        return original(archive,name,mode,*args,**kwargs)
    monkeypatch.setattr(ZipFile,"open",open_zip)
    response=client[0].get(url(adapter.name))
    assert applied and response.status_code == 409


@pytest.mark.parametrize("owner", [True], indirect=True)
def test_ema_selection_downloads_the_complete_primary_bundle(owner, client):
    if not owner.use_ema:
        pytest.skip("EMA selected by parametrized fixture")
    adapter, identities = current(owner)
    response=client[0].get(url("run_ema_step_000002.safetensors"))
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == set(identities)


def test_file_directory_nested_checkpoint_and_cleanup(client, tmp_path, monkeypatch):
    root=tmp_path/"run"; root.mkdir()
    (root/"ordinary.pt").write_bytes(b"ordinary")
    response=client[0].get(url("ordinary.pt"))
    assert response.status_code == 200 and response.content == b"ordinary"
    directory=root/"checkpoints"/"vae_step_2"; directory.mkdir(parents=True)
    (directory/"train_state.json").write_text('{"step":2}',encoding="utf-8")
    created=[]; original=checkpoint_download.tempfile.mkdtemp
    def temporary(**kwargs):
        path=original(**kwargs); created.append(Path(path)); return path
    monkeypatch.setattr(checkpoint_download.tempfile,"mkdtemp",temporary)
    response=client[0].get(url(directory.name))
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.read("train_state.json") == b'{"step":2}'
    assert created and all(not path.exists() for path in created)
    assert client[0].get(url("missing.pt")).status_code == 404
    client[1].query.return_value.filter.return_value.first.return_value=None
    assert client[0].get(url("ordinary.pt")).status_code == 404


@pytest.mark.parametrize("name", ["../run_other/secret.pt", "..\\secret.pt", "C:secret.pt", "..", "."])
def test_download_path_rejects_traversal_and_sibling_prefix(tmp_path,name):
    from fastapi import HTTPException
    root=tmp_path/"run"; root.mkdir()
    sibling=tmp_path/"run_other"; sibling.mkdir(); (sibling/"secret.pt").write_bytes(b"secret")
    with pytest.raises(HTTPException) as error:
        checkpoint_download.checkpoint_response(root,name)
    assert error.value.status_code == 403


def test_completed_overwrite_between_validation_and_copy_is_409(owner, client, monkeypatch):
    from iris_3b_relora_bundle_test import save
    adapter, _ = current(owner)
    original=ZipFile.__enter__
    applied=[]
    def enter(archive):
        if archive.mode == "w" and not applied:
            applied.append(True)
            with torch.no_grad():
                next(iter(owner.lora_layers.values())).lora_up.weight.add_(.01)
            save(owner)
        return original(archive)
    monkeypatch.setattr(ZipFile,"__enter__",enter)
    response=client[0].get(url(adapter.name))
    assert applied and response.status_code == 409
    validate_bundle(adapter)


def test_archive_io_failure_is_500_and_cleans_temporary_files(client, tmp_path, monkeypatch):
    root=tmp_path/"run"; root.mkdir()
    directory=root/"checkpoint"; directory.mkdir(); (directory/"model.bin").write_bytes(b"weights")
    created=[]; original=checkpoint_download.tempfile.mkdtemp
    def temporary(**kwargs):
        path=original(**kwargs); created.append(Path(path)); return path
    def fail(*args,**kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(checkpoint_download.tempfile,"mkdtemp",temporary)
    monkeypatch.setattr(ZipFile,"write",fail)
    response=client[0].get(url(directory.name))
    assert response.status_code == 500
    assert created and all(not path.exists() for path in created)
    assert (directory/"model.bin").read_bytes() == b"weights"


@pytest.mark.parametrize("location", ["checkpoint", "member"])
def test_symlink_to_sibling_prefix_is_refused(client, tmp_path, location):
    root=tmp_path/"run"; root.mkdir()
    outside=tmp_path/"run_extra"; outside.mkdir(); (outside/"secret.pt").write_bytes(b"secret")
    directory=root/"checkpoint"; directory.mkdir()
    link=root/"link.pt" if location == "checkpoint" else directory/"link.pt"
    try:
        link.symlink_to(outside/"secret.pt")
    except OSError:
        pytest.skip("Windows symlink creation is not available")
    response=client[0].get(url(link.name if location == "checkpoint" else directory.name))
    assert response.status_code == 403
