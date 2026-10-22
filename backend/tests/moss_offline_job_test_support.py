"""Keep offline-job journals and worker ownership inside each CPU test."""
import threading
import pytest


@pytest.fixture
def isolated_moss_jobs(tmp_path,monkeypatch):
    from core.utils import cpu_job_journal as journal
    from api import moss_decoder_rebind_job,moss_decoder_adapter_rebind_job
    monkeypatch.setattr(journal,'store_root',lambda:tmp_path/'job_journals')
    modules=(moss_decoder_rebind_job,moss_decoder_adapter_rebind_job)
    for module in modules:
        assert module._thread is None or not module._thread.is_alive()
        monkeypatch.setattr(module,'_thread',None)
        monkeypatch.setattr(module,'_job',{'state':'idle'})
        monkeypatch.setattr(module,'_cancel',threading.Event())
    yield
    for module in modules:
        if module._thread is not None and module._thread.is_alive():
            module._cancel.set();module._thread.join(10)
            assert not module._thread.is_alive()
