"""Compiled block math inside eager U-Net partition/summary/REPA orchestration."""
import pytest
import torch
from moss_image_compile_test import backend,owner as compile_owner
from core.models.moss_image.training_compile import configure


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('summary',[False,True])
def test_partition_replay_all_gradients_and_repa(monkeypatch,profile,summary):
    import moss_image_unet_partition_test as existing
    graphs,calls=backend(monkeypatch);original=existing.owner;models=[]
    def owner(model,config):
        configure(compile_owner(model));models.append(model)
        return original(model,config)
    monkeypatch.setattr(existing,'owner',owner)
    existing.test_replay_and_all_gradients_match_independent_tile_graph(profile,summary,2,shape=(4,6))
    assert graphs and models
    assert all(entry['status']=='executed' for value in models for entry in value._moss_compile_report['blocks'].values())
    assert not torch.cuda.is_initialized()
