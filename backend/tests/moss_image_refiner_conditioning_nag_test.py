"""Paired NAG keeps refined LoRA/Control and protected image columns aligned."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.runtime import sample_latents
from moss_image_refiner_conditioning_test import equipped,lora_file,session,control_model
from moss_image_runtime_test import arguments
from moss_image_cache_test import MODES


@pytest.mark.parametrize('kind',['native','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_refined_adapter_control_nag_masks_and_heun(tmp_path,kind,dtype):
    model=equipped(kind,dtype);path=lora_file(tmp_path,model)
    before=deepcopy(model.state_dict());owner,part=session(model,path)
    control=control_model(model)
    positive=torch.randn(2,5,16,dtype=dtype);negative=torch.randn(2,7,16,dtype=dtype)
    pmask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    nmask=torch.tensor([[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],dtype=torch.bool)
    source=torch.randn(2,8,4,6);mask=torch.ones(2,1,4,6);mask[:,:,:,:2]=0
    values=arguments(model,positive,negative)
    values.update(height=64,width=96,steps=8,sampler='heun',positive_mask=pmask,negative_mask=nmask,
        slg_layers=[2],slg_scale=.5,nag=dict(nag_enable=True,nag_scale=2.,nag_sigma_end=0.),
        nag_negative=negative,nag_negative_mask=nmask,control=control,control_images=torch.rand(2,3,64,96))
    receipt={}
    try:
        result=sample_latents(**values,source=source,mask=mask,strength=1.,cache_params=MODES['fbcache'],receipt=receipt)
        assert torch.isfinite(result).all() and torch.equal(result[:,:,:,:2],source[:,:,:,:2])
        assert receipt['nag']['paired_evaluations']>0
        assert receipt['acceleration']['local_refiner_policy']=='fresh_from_reused_joint_features'
        assert receipt['acceleration']['joint_cache_hits']>0
    finally:owner.unload([part])
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
