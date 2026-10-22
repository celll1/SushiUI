"""Compact Full structure transitions retain shared parameters and named state."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.rewiring.spec import validate_spec
from moss_image_structure_transition_test import tiny,spec_for,config


def compact(spec,width=8):
    return validate_spec(dict(spec,multiscale_regions=[dict(region=r['id'],width=width) for r in spec['regions']]))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('target',['flat','pooled','width','interval'])
def test_compact_conversion_preserves_native_parameters_and_compatible_weights(dtype,target):
    from core.rewiring.transition import convert,branch_name
    model=tiny(dtype=dtype);base=spec_for(model);source=compact(base)
    restore_topology(model,source)
    with torch.no_grad():
        for p in model.rewiring_multiscale.parameters():p.normal_(std=.03)
    before={name:p for name,p in model.named_parameters()};weights=deepcopy(model.state_dict())
    if target=='flat':desired=None
    elif target=='pooled':desired=base
    elif target=='width':desired=compact(base,4)
    else:
        desired=deepcopy(source);desired['regions'][0]['end_block']=2;desired=validate_spec(desired)
    convert(model,config(spec=desired),'moss_image',desired)
    after=dict(model.named_parameters());receipt=model._dit_structure_transition
    for name,parameter in before.items():
        if not branch_name(name):assert after[name] is parameter and torch.equal(parameter,weights[name])
    assert getattr(model,'rewiring_multiscale',None) is None if target in ('flat','pooled') else hasattr(model,'rewiring_multiscale')
    for name in receipt['kept_branches']:assert torch.equal(model.state_dict()[name],weights[name])
    assert any(name.startswith('rewiring_multiscale.') for name in receipt['removed_parameters']+receipt['fresh_parameters']+receipt['kept_branches'])


@pytest.mark.parametrize('source_profile',['residual','hybrid'])
@pytest.mark.parametrize('destination',['flat','compact','width'])
def test_actual_compact_full_transition_named_moments_ema_and_normal_resume(tmp_path,monkeypatch,source_profile,destination,*,depth_history=False):
    import moss_image_structure_transition_test as helper
    import moss_image_frozen_caption_relora_test as fixture
    original=fixture.source;original_spec=helper.spec_for
    def source(root,profile):
        original(root,profile);model=load_transformer(root/'base',dtype=torch.float32)
        if depth_history:
            from core.depth.conversion import construct
            model,_=construct(model,'moss_image',dict(remove=[],insert=[],multiscale_regions=[
                dict(region=r['id'],width=8) for r in model._residual_unet_spec['regions']]))
        else:restore_topology(model,compact(model._residual_unet_spec))
        with torch.no_grad():
            for stage in model.rewiring_multiscale.regions.values():
                for step in stage.steps.values():step.conv2.weight.normal_(std=.02);step.feedback.weight.normal_(std=.02)
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as h:metadata=h.metadata() or {}
        metadata.update(model_topology_metadata(model));save_file(model.state_dict(),str(path),metadata=metadata)
    def target(model,**kwargs):
        spec=compact(original_spec(model,hybrid=source_profile=='hybrid',parent=False),4 if destination=='width' else 8)
        if destination=='interval':
            spec['regions'][0]['end_block']=2
            if spec['method']=='hybrid_unet_ssdit':raise AssertionError('Use residual source for interval contraction')
        return validate_spec(spec)
    monkeypatch.setattr(fixture,'source',source);monkeypatch.setattr(helper,'spec_for',target)
    helper.test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,source_profile,'flat' if destination=='flat' else 'parent_hybrid',ema=True,text=True)


@pytest.mark.parametrize('destination',['flat','width'])
def test_published_compact_depth_history_survives_explicit_transition(tmp_path,monkeypatch,destination):
    test_actual_compact_full_transition_named_moments_ema_and_normal_resume(tmp_path,monkeypatch,'residual',destination,depth_history=True)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_full_export_keeps_compact_master_precision(tmp_path,dtype):
    from moss_image_multiscale_test import setup
    from moss_image_unet_partition_test import training_owner
    model=setup(tmp_path,'residual',torch.float32);restore_topology(model,compact(model._residual_unet_spec))
    with torch.no_grad():
        for p in model.rewiring_multiscale.parameters():p.normal_(std=.013)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=training_owner(tmp_path,tmp_path/'run','full',summary=False,extra=dict(dit_rewiring_mode='inherit',bundle_vae=True))
    before=deepcopy(trainer.transformer.state_dict());trainer.output_dtype=dtype
    output=trainer.adapter.write_checkpoint(0,0,tmp_path/'export.safetensors')
    with safe_open(str(output),framework='pt',device='cpu') as handle:
        assert handle.get_tensor('video_embedder.weight').dtype==dtype
        for key,value in before.items():
            if key.startswith('rewiring_multiscale.'):
                assert handle.get_tensor(key).dtype==torch.float32 and torch.equal(handle.get_tensor(key),value)
    restored=load_transformer(output,dtype=dtype)
    assert all(p.dtype==torch.float32 for p in restored.rewiring_multiscale.parameters())
    for key,value in before.items():assert torch.equal(trainer.transformer.state_dict()[key],value)
    with torch.no_grad():assert torch.isfinite(restored(torch.randn(1,8,4,4),torch.tensor([400.]),torch.randn(1,5,256,dtype=dtype)).sample).all()


def test_actual_interval_contraction_keeps_named_state_and_ordinary_resume(tmp_path,monkeypatch):
    test_actual_compact_full_transition_named_moments_ema_and_normal_resume(tmp_path,monkeypatch,'residual','interval',depth_history=True)


def history_source(root):
    from moss_image_multiscale_test import setup,convert as compact_convert
    from core.rewiring.transition import convert
    model=setup(root,'residual',torch.float32);model,plan=compact_convert(model)
    original=deepcopy(plan)
    convert(model,config(),'moss_image',None)
    return model,original


def test_depth_after_compact_flatten_keeps_original_conversion_evidence(tmp_path):
    from core.depth.conversion import construct
    from core.models.moss_image.depth_conversion import validate_history
    model,original=history_source(tmp_path)
    record=model._depth_conversion
    for key,value in original.items():assert record[key]==value
    assert record['moss_topology_transitions']==[dict(source=original['target_topology'],target=None)]
    deeper,_=construct(model,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    validate_history(deeper,check_topology=True)
    path=tmp_path/'deeper.safetensors'
    save_file(deeper.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(deeper)),**model_topology_metadata(deeper)))
    loaded=load_transformer(path,dtype=torch.float32)
    assert loaded._depth_conversion['moss_prior_depth']==record
    assert len(loaded.layers)==5 and getattr(loaded,'_residual_unet_spec',None) is None
    for key,value in deeper.state_dict().items():assert torch.equal(value,loaded.state_dict()[key])


@pytest.mark.parametrize('damage',['source','target','extra','overflow'])
def test_invalid_topology_history_chain_refuses(tmp_path,damage):
    from core.models.moss_image.depth_conversion import validate_history
    model,_=history_source(tmp_path);events=model._depth_conversion['moss_topology_transitions']
    if damage=='source':events[0]['source']=None
    elif damage=='target':events[0]['target']=deepcopy(events[0]['source'])
    elif damage=='extra':events[0]['unverified']=True
    else:model._depth_conversion['moss_topology_transitions']=events*33
    with pytest.raises(ValueError,match='topology'):validate_history(model,check_topology=True)
