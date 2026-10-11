"""Merged hybrid boundaries compose with Iris region alignment and saved state."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_feature_fusion_test import with_fusion
from core.models.iris_3b.residual_unet import restore_topology


def fused_factory(original,observed):
    def make(profile,*args,**kwargs):
        model=original(profile,*args,**kwargs)
        assert profile=='hybrid'
        spec=with_fusion(model._residual_unet_spec)
        restore_topology(model,None);restore_topology(model,spec)
        with torch.no_grad():
            for module in model.rewiring_modules.features.values():module.weight.normal_(std=.001)
        observed.append(model)
        return model
    return make


@pytest.mark.parametrize('depth',[0,3])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('scaled',[False,True])
def test_full_rank_core_alignment_all_gradients(monkeypatch,depth,auxiliary,scaled):
    import iris_3b_partition_repa_test as cases
    observed=[]
    monkeypatch.setattr(cases,'models',fused_factory(cases.models,observed))
    cases.test_full_teacher_core_loss_and_all_gradients('hybrid',4,depth,auxiliary,scaled)
    assert observed and observed[0].rewiring_modules.features
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in observed[0].rewiring_modules.features.parameters())


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('auxiliary',[False,True])
@pytest.mark.parametrize('scaled',[False,True])
def test_full_rank_control_core_and_condition_gradients(monkeypatch,kind,auxiliary,scaled):
    import iris_3b_partition_repa_test as cases
    monkeypatch.setattr(cases,'models',fused_factory(cases.models,[]))
    cases.test_control_teacher_core_and_branch_gradients(kind,'hybrid',auxiliary,scaled)


@pytest.mark.parametrize('method',['full','lora'])
def test_full_rank_region_projector_save_latest_optimizer(tmp_path,monkeypatch,method):
    import iris_3b_repa_test as source
    from iris_3b_partition_repa_test import test_actual_region_projector_owned_group_sidecar_and_resume
    make=source.default_hybrid_spec
    monkeypatch.setattr(source,'default_hybrid_spec',lambda *a,**kw:with_fusion(make(*a,**kw)))
    test_actual_region_projector_owned_group_sidecar_and_resume(tmp_path,monkeypatch,method,'hybrid',3)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_full_rank_public_control_projector_optimizer_continuation(tmp_path,monkeypatch,kind):
    import iris_3b_control_network_test as source
    from iris_3b_partition_repa_test import test_actual_public_control_region_projector_resume
    monkeypatch.setattr(source,'models',fused_factory(source.models,[]))
    test_actual_public_control_region_projector_resume(tmp_path,monkeypatch,kind,'hybrid')


def test_iris_header_inspection_keeps_its_native_geometry(tmp_path):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.loader import save_model
    from core.rewiring.inspect import inspect_model
    from core.models.iris_3b.residual_unet import stream_widths
    model,cfg,base=fixture()
    source=save_model(model,cfg,tmp_path/'native.safetensors')
    info=inspect_model(source)
    assert info['architecture']=='iris_3b' and not info.get('hybrid_candidates')
    spec=info['hybrid_default_spec']
    assert spec['architecture']=='iris_3b' and spec['stream_widths']==stream_widths(cfg.model)
    assert spec['streams']==[dict(name='main',block_count=len(model.blocks)),
                            dict(name='pixel',block_count=len(model.pixel_blocks))]
