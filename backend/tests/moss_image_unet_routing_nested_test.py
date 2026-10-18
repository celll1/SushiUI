"""Routing plans remain fixed through nested gated-teacher resolution replay."""
from copy import deepcopy
import pytest
import torch
import moss_image_unet_routing_test as unit


@pytest.mark.parametrize('kind',['tread','combined'])
@pytest.mark.parametrize('span',['down','up'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_nested_gated_routes_all_teacher_grids(monkeypatch,kind,span,partitioned):
    from core.models.moss_image.residual_unet import restore_topology
    original=unit.body
    def make(profile,summary,dtype):
        value=original('nested',summary,dtype);spec=deepcopy(value._residual_unet_spec)
        spec['preserve_output']='gated_teacher_v1';restore_topology(value,None);restore_topology(value,spec)
        with torch.no_grad():
            for parameter in value.rewiring_preservation.parameters():parameter.fill_(.25)
        return value
    monkeypatch.setattr(unit,'body',make)
    unit.test_cross_resolution_routing_all_gradients_rotary_text_and_rng(monkeypatch,'nested',kind,span,
        torch.float32,True,partitioned)
