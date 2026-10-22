"""Strict Parent input declarations, receipts, precision and destructive-conversion gates."""
import json
import pytest
import torch
from core.models.moss_image.clean_io_legacy import target_input
from core.models.moss_image.clean_io_conversion import convert,restore,KEY
from core.models.moss_image.parent_spatial_input import validate
from moss_image_clean_io_legacy_test import model
from moss_image_native_io_parent_test import parent
from moss_image_native_io_structure_test import cases


def folded():
    value=parent(model(3,5,True),2,hybrid=True).eval()
    with target_input(value) as receipt:pass
    return value,receipt


def test_parent_receipt_requires_the_saved_port_and_topology():
    value,receipt=folded();report=convert(value,torch.zeros(20,value.config.dim*2))
    report.update(source='source.safetensors',source_input_conversion=receipt,
        calibration=dict(ridge=.01,training_cases=1,validation_cases=1,rows=1,clean_mse=0.,clean_relative_mse=0.,data=dict(manifest_sha256='a'*64)))
    metadata={KEY:json.dumps(report)};restore(value,metadata)
    pair=value.vae_latent_bridge;pair.declaration=dict(pair.declaration);pair.declaration.pop('moss_parent_input')
    with pytest.raises(ValueError,match='Parent input port'):restore(value,metadata)
    pair.declaration['moss_parent_input']='spatial_v1'
    value.__dict__.pop('_residual_unet_spec')
    with pytest.raises(ValueError,match='saved fine-input topology'):validate(value)


def test_plain_conversion_cannot_silently_drop_spatial_parent_corrections():
    from core.models.moss_image.native_io_conversion import convert as plain
    value,_=folded();before={name:parameter.clone() for name,parameter in value.state_dict().items()}
    plain(value,validate_only=True)
    with pytest.raises(ValueError,match='spatial Parent corrections'):plain(value)
    for name,parameter in before.items():torch.testing.assert_close(value.state_dict()[name],parameter,rtol=0,atol=0)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_parent_noise_stays_fp32_and_clean_forward_is_finite(dtype):
    value,_=folded();convert(value,torch.randn(20,value.config.dim*2)*.01);value.to(dtype=dtype)
    assert value.vae_latent_bridge.parent_input_noise.dtype==torch.float32
    item=cases(value,241)[0]
    result=value(item['state'],item['timestep'],item['text'].to(dtype),return_clean_prediction=True).sample
    assert torch.isfinite(result).all()
