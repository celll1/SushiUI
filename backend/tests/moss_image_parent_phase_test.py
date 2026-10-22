"""MOSS Parent phase regions retain coarse caption mass and learned IO."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors.torch import save_file
from moss_image_parent_multiscale_test import parent_model,arguments
from core.depth.conversion import construct
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import native_config,model_topology_metadata


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('stride',[8,12,24,32,48])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_parent_phase_identity_gradients_caption_grids_and_reload(tmp_path,profile,stride,dtype,checkpoint):
    source=parent_model(profile,stride,dtype);args=arguments(source,dtype)
    before=deepcopy(source.state_dict());rng=torch.get_rng_state().clone()
    student,plan=construct(source,'moss_image',dict(remove=[],insert=[],phase_regions=['middle']))
    assert torch.equal(rng,torch.get_rng_state())
    source_ropes=[]
    hook=source.layers[1].register_forward_pre_hook(lambda m,a:source_ropes.append(a[1].detach().clone()))
    try:
        with torch.no_grad():expected=source(*args).sample
    finally:hook.remove()
    student.train();student.gradient_checkpointing=checkpoint;seen=[];phase_ropes=[]
    def observe(module,args):
        seen.append(args[0].shape[1]);phase_ropes.append(args[1].detach().clone())
    handle=student.layers[1].register_forward_pre_hook(observe)
    try:actual=student(*args).sample
    finally:handle.remove()
    tolerance={torch.float32:3e-6,torch.bfloat16:.012,torch.float16:.002}[dtype]
    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    high=8*stride//16
    assert len(source_ropes)==len(phase_ropes)==len(seen)==2
    assert seen==[high*high+4*(rope.shape[1]-(high//2)**2) for rope in source_ropes]
    for native,lifted in zip(source_ropes,phase_ropes):
        low=high//2
        image=native[:,:low*low].reshape(1,low,low,-1).repeat_interleave(2,1).repeat_interleave(2,2).flatten(1,2)
        expected_rope=torch.cat((image,native[:,low*low:].repeat_interleave(4,1)),1)
        torch.testing.assert_close(lifted,expected_rope,rtol=0,atol=0)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 and torch.isfinite(p.grad).all() for p in student.rewiring_phase_lift.parameters())
    assert all(torch.equal(value,source.state_dict()[key]) for key,value in before.items())
    with torch.no_grad():
        for parameter in student.rewiring_phase_lift.parameters():parameter.fill_(.3)
    path=tmp_path/'parent-phase.safetensors'
    save_file({key:value.contiguous() for key,value in student.state_dict().items()},str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(student)),**model_topology_metadata(student)))
    restored=load_transformer(path,dtype=dtype).eval();student.eval()
    assert restored._residual_unet_spec==plan['target_topology']
    assert all(torch.equal(value,restored.state_dict()[key]) for key,value in student.state_dict().items())
    with torch.no_grad():torch.testing.assert_close(restored(*args).sample,student(*args).sample,rtol=0,atol=0)


def phase(model):
    return construct(model,'moss_image',dict(remove=[],insert=[],phase_regions=['middle']))


@pytest.mark.parametrize('kind',['api','fit_residual','fit_hybrid','full_residual','full_hybrid','packed_fp32','packed_bf16','packed_fp16','lora','relora','controlnet'])
def test_parent_phase_native_integration(tmp_path,monkeypatch,kind):
    import moss_image_phase_region_test as helper
    source=helper.native_source
    monkeypatch.setattr(helper,'native_source',lambda root,profile,packed=False:source(root,'parent' if profile=='residual' else 'parent_hybrid',packed))
    if kind=='api':helper.test_public_cpu_phase_job_and_preview_restore_owner(tmp_path,monkeypatch)
    elif kind.startswith('fit_'):helper.test_phase_depth_conversion_fitting_publish_and_gate_remap(tmp_path,kind.removeprefix('fit_'))
    elif kind.startswith('full_'):
        from core.models.moss_image.residual_unet import restore_topology
        from safetensors import safe_open
        source_spec=helper.source
        def equipped(root,profile='residual'):
            old,spec=source_spec(root,profile);model=load_transformer(root/'base',dtype=torch.float32);restore_topology(model,spec)
            path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
            with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
            metadata.update(model_topology_metadata(model))
            save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)
            return old,spec
        monkeypatch.setattr(helper,'source',equipped)
        helper.test_full_training_pending_boundary_resume_with_phase_and_ema(tmp_path,kind.removeprefix('full_'))
    elif kind.startswith('packed_'):helper.test_convrot_source_phase_preserves_packed_weights_and_reload(tmp_path,{'packed_fp32':torch.float32,'packed_bf16':torch.bfloat16,'packed_fp16':torch.float16}[kind])
    else:helper.test_equipped_phase_inherits_frozen_gates_for_adapter_training(tmp_path,kind)


@pytest.mark.parametrize('operation',['txt','mask','out'])
def test_parent_phase_streaming_lora_control_nag_and_corrections(tmp_path,monkeypatch,operation):
    import moss_image_generation_offload_test as generation
    import moss_image_phase_region_test as helper
    install=generation.install
    monkeypatch.setattr(generation,'install',lambda root,profile:install(root,'parent_hybrid'))
    helper.test_streamed_phase_with_control_nag_lora_and_edit_corrections(tmp_path,monkeypatch,operation)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('text',[False,True])
def test_parent_phase_exact_reference_continuation(tmp_path,monkeypatch,method,text):
    import moss_image_parent_multiscale_test as helper
    monkeypatch.setattr(helper,'compact',phase)
    helper.test_parent_compact_exact_reference_continuation(tmp_path,monkeypatch,method,text)


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('stride',[24,32])
def test_parent_phase_partition_repa_all_gradient_oracle(monkeypatch,profile,stride):
    import moss_image_unet_partition_test as helper
    from moss_image_parent_grid_test import parent_spec
    from core.models.components.parent_grid import ParentGrid
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.rewiring.spec import validate_spec
    from core.models.moss_image.residual_unet import restore_topology
    original=helper.model
    def make(*args,**kwargs):
        model=original('residual',False);restore_topology(model,None)
        spec=validate_spec(dict(parent_spec(model),parent_grid=ParentGrid(16,stride).declaration()))
        if profile=='hybrid':spec=default_hybrid_spec(spec,{'main':model.config.dim})
        restore_topology(model,spec)
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
        result,_=phase(model)
        with torch.no_grad():
            for parameter in result.rewiring_phase_lift.parameters():parameter.fill_(.3)
        return result
    monkeypatch.setattr(helper,'model',make)
    helper.test_replay_and_all_gradients_match_independent_tile_graph('parent',False,2,shape=(32,48))


def test_parent_phase_aot_output_and_all_gradients(tmp_path,monkeypatch):
    import moss_image_parent_multiscale_test as helper
    monkeypatch.setattr(helper,'compact',phase)
    helper.test_parent_compact_native_operations(tmp_path,monkeypatch,'aot')


def test_parent_phase_rejects_temporal_grid():
    from core.rewiring.spec import validate_spec
    from core.models.components.parent_grid import ParentGrid
    model=parent_model()
    with pytest.raises(ValueError,match='MOSS two-dimensional'):
        validate_spec(dict(model._residual_unet_spec,parent_grid=ParentGrid(16,32,1).declaration(),phase_regions=['middle']))


def test_parent_phase_keeps_other_architecture_parent_port_refused():
    from multiscale_test_models import source
    from core.models.components.parent_grid import ParentGrid
    from core.rewiring.spec import validate_spec
    model,_=source()
    with pytest.raises(ValueError,match='MOSS two-dimensional'):
        validate_spec(dict(model._residual_unet_spec,parent_grid=ParentGrid(16,32).declaration(),phase_regions=['middle']))
