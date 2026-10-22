"""Compact MOSS image states retain native joint captions and timestep conditioning."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.depth.conversion import construct
from moss_image_native_structural_adapter_test import native_source


def setup(root,profile,dtype):
    spec=native_source(root,profile)
    model=load_transformer(root/'base',dtype=dtype);restore_topology(model,spec)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    return model


def inputs(model,dtype):
    g=torch.Generator().manual_seed(77)
    return (torch.randn(2,8,8,8,generator=g,dtype=dtype),torch.tensor([400.,600.]),
        torch.randn(2,5,model.config.text_dim,generator=g,dtype=dtype),
        torch.tensor([[True,False,True,True,False],[True,True,True,True,True]]))


def convert(model):
    return construct(model,'moss_image',dict(remove=[],insert=[],multiscale_regions=[
        dict(region=r['id'],width=8) for r in model._residual_unet_spec['regions']]))


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_initial_identity_joint_grids_gradients_and_native_reload(tmp_path,profile,dtype):
    model=setup(tmp_path,profile,dtype);args=inputs(model,dtype)
    before=torch.get_rng_state().clone();student,plan=convert(model)
    assert torch.equal(before,torch.get_rng_state())
    with torch.no_grad():torch.testing.assert_close(model(*args).sample,student(*args).sample,atol=0,rtol=0)
    observed=[];handles=[]
    for block in student.layers:
        handles.append(block.register_forward_pre_hook(lambda m,a:observed.append(a[0].shape[1])))
    student(*args).sample.float().square().mean().backward()
    for handle in handles:handle.remove()
    for stage in student.rewiring_multiscale.regions.values():
        assert all(step.conv2.weight.grad is not None and step.conv2.weight.grad.abs().sum()>0 for step in stage.steps.values())
        assert all(step.feedback.weight.grad is not None and step.feedback.weight.grad.abs().sum()>0 for step in stage.steps.values())
        with torch.no_grad():
            for step in stage.steps.values():step.conv2.weight.normal_(std=.01);step.feedback.weight.normal_(std=.01)
    assert 16+3 in observed and 16+5 in observed
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file({k:v.contiguous() for k,v in student.state_dict().items()},str(path),metadata=dict(
        model_type='moss_image',moss_image_config=json.dumps(native_config(student)),**model_topology_metadata(student)))
    restored=load_transformer(tmp_path/'base',dtype=dtype)
    for key,value in student.state_dict().items():assert torch.equal(value,restored.state_dict()[key])
    with torch.no_grad():torch.testing.assert_close(student(*args).sample,restored(*args).sample,atol=0,rtol=0)


@pytest.mark.parametrize('checkpointing',[False,True])
def test_multiple_updates_grow_fine_and_condition_gradients(tmp_path,checkpointing):
    model=setup(tmp_path,'residual',torch.float32);student,_=convert(model);args=inputs(model,torch.float32)
    student.gradient_checkpointing=checkpointing;optimizer=torch.optim.AdamW(student.parameters(),lr=.001)
    target=torch.randn_like(args[0]);losses=[]
    for _ in range(3):
        optimizer.zero_grad();loss=(student(*args).sample-target).square().mean();loss.backward();optimizer.step();losses.append(float(loss))
    for stage in student.rewiring_multiscale.regions.values():
        for step in stage.steps.values():
            assert step.condition.weight.grad.abs().sum()>0 and step.conv1.weight.grad.abs().sum()>0
    assert all(torch.isfinite(torch.tensor(losses))) and losses[-1]<losses[0]


def test_native_conversion_history_and_identity_depth_insertion(tmp_path):
    model=setup(tmp_path,'residual',torch.float32);compact,plan=convert(model);args=inputs(model,torch.float32)
    with torch.no_grad():
        for stage in compact.rewiring_multiscale.regions.values():
            for step in stage.steps.values():step.conv2.weight.normal_(std=.01)
    region=compact._residual_unet_spec['regions'][0];index=region['start_block']
    student,edited=construct(compact,'moss_image',dict(remove=[],insert=[dict(before=index+1,donor=index,count=1)]))
    with torch.no_grad():torch.testing.assert_close(compact(*args).sample,student(*args).sample,atol=2e-5,rtol=2e-5)
    assert edited['target_count']==plan['target_count']+1


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_actual_training_equipped_compact_state(tmp_path,method):
    from moss_image_reference_training_test import owner
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    model=setup(tmp_path,'residual',torch.float32);model,_=convert(model)
    with torch.no_grad():
        for stage in model.rewiring_multiscale.regions.values():
            for step in stage.steps.values():step.conv2.weight.normal_(std=.01)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,use_reference_images=False,dit_rewiring_mode='inherit')
    before=deepcopy(trainer.transformer.rewiring_multiscale.state_dict())
    train(trainer,data(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    module=trainer.transformer.rewiring_multiscale
    if method=='full_finetune':assert any(not torch.equal(v,module.state_dict()[k]) for k,v in before.items())
    else:
        assert all(not p.requires_grad for p in module.parameters())
        assert all(torch.equal(v,module.state_dict()[k]) for k,v in before.items())


@pytest.mark.parametrize('operation',['txt','mask','out'])
def test_streaming_compact_control_lora_nag_and_outpaint_reference(tmp_path,monkeypatch,operation):
    import moss_image_generation_offload_test as helper
    install=helper.install;seen=[]
    def compact_install(root,profile):
        manager=install(root,'hybrid');model=manager.moss_image_components['transformer']
        from core.rewiring.spec import validate_spec
        spec=validate_spec(dict(model._residual_unet_spec,multiscale_regions=[
            dict(region=r['id'],width=8) for r in model._residual_unet_spec['regions']]))
        restore_topology(model,spec)
        with torch.no_grad():
            for stage in model.rewiring_multiscale.regions.values():
                for step in stage.steps.values():step.conv2.weight.normal_(std=.01)
        seen.append(manager);return manager
    monkeypatch.setattr(helper,'install',compact_install)
    helper.test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'hybrid',operation,False,
        guidance_override=dict(nag_enable=True,nag_negative_prompt='bad',region_prompt='a cat cat',region_prompt_method='attention',
            ancestral_seed=71,outpaint_reference_strength=.4,outpaint_resample_count=2,outpaint_jump_length=1,steps=6))
    assert seen


def test_public_compact_conversion_fit_save_and_reload(tmp_path,monkeypatch):
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from api import depth_job,routes
    from depth_api_test import request
    old=native_source(tmp_path,'residual');model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,old)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(load_components(tmp_path/'base',torch_dtype=torch.float32),model_id='compact',source_type='directory',source=str(tmp_path/'base'))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager);monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    declarations=[dict(region=r['id'],width=8) for r in old['regions']]
    body=dict(model_path=str(tmp_path/'base'),output_name='compact.safetensors',output_directory=str(tmp_path),remove=[],insert=[],
        multiscale_regions=declarations,prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,
        local_updates=1,global_updates=1,precision='fp32',max_relative_rms=.1,student_rollouts=False)
    preview=request('POST','/models/depth/preview',json={k:body[k] for k in ('model_path','remove','insert','multiscale_regions')})
    assert preview.status_code==200,preview.text
    original=manager.moss_image_components['transformer'];weights=deepcopy(original.state_dict())
    started=request('POST','/models/depth/convert',json=body);assert started.status_code==202,started.text
    depth_job._thread.join(30);assert not depth_job._thread.is_alive()
    result=request('GET','/models/depth/convert').json();assert result['state']=='completed',result
    loaded=load_transformer(result['result']['model_path'],dtype=torch.float32)
    assert loaded._residual_unet_spec['multiscale_regions']==declarations
    assert result['result']['record']['fit_selection']['source']=='fitting_prompts_only'
    assert manager.moss_image_components['transformer'] is original
    assert all(torch.equal(v,original.state_dict()[k]) for k,v in weights.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('text',[False,True])
def test_compact_reference_training_exact_checkpoint_continuation(tmp_path,monkeypatch,method,text):
    import moss_image_reference_training_test as helper
    from safetensors import safe_open
    equipped=helper.equipped;owner=helper.owner
    def compact(root):
        equipped(root);model=load_transformer(root/'base',dtype=torch.float32)
        model.layers.extend(deepcopy(model.layers));model.register_to_config(num_layers=len(model.layers))
        model,_=construct(model,'moss_image',dict(remove=[],insert=[],multiscale_regions=[
            dict(region='compact',width=8,start_block=1,end_block=3)]))
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        metadata.update(model_topology_metadata(model),model_type='moss_image',moss_image_config=json.dumps(native_config(model)))
        (root/'base'/'transformer'/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(path),metadata=metadata)
    def inherited(*args,**kwargs):
        kwargs['dit_rewiring_mode']='inherit';return owner(*args,**kwargs)
    monkeypatch.setattr(helper,'equipped',compact);monkeypatch.setattr(helper,'owner',inherited)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_packed_compact_state_reload_and_forward(tmp_path,dtype):
    from safetensors import safe_open
    from core.rewiring.spec import validate_spec
    old=native_source(tmp_path,'residual',True);model=load_transformer(tmp_path/'base',dtype=dtype)
    spec=validate_spec(dict(old,multiscale_regions=[dict(region=r['id'],width=8) for r in old['regions']]))
    restore_topology(model,spec)
    with torch.no_grad():
        for stage in model.rewiring_multiscale.regions.values():
            for step in stage.steps.values():step.conv2.weight.normal_(std=.01)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    metadata.update(model_topology_metadata(model));save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(path),metadata=metadata)
    restored=load_transformer(tmp_path/'base',dtype=dtype)
    for name,value in model.state_dict().items():assert torch.equal(value,restored.state_dict()[name])
    args=inputs(model,dtype)
    with torch.no_grad():torch.testing.assert_close(model(*args).sample,restored(*args).sample,atol=0,rtol=0)


def test_real_aot_compact_native_blocks_and_gradients(tmp_path,monkeypatch):
    from moss_image_compile_test import backend,owner
    from core.models.moss_image import training_compile as policy
    model=setup(tmp_path,'residual',torch.float32);model,_=convert(model);reference=deepcopy(model);args=inputs(model,torch.float32)
    graphs,calls=backend(monkeypatch);policy.configure(owner(model))
    expected=reference(*args).sample;actual=model(*args).sample
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    expected.square().mean().backward();actual.square().mean().backward()
    for (name,a),(other,b) in zip(reference.named_parameters(),model.named_parameters()):
        assert name==other
        if a.grad is None:assert b.grad is None
        else:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5,msg=name)
    assert graphs and calls


@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_compact_partition_halo_covers_fine_convolutions(tmp_path,profile):
    from core.models.moss_image.partition import effective_halo
    model=setup(tmp_path,profile,torch.float32)
    before=effective_halo(dict(dit_partition_halo_tokens=0),model)
    model,_=convert(model)
    after=effective_halo(dict(dit_partition_halo_tokens=0),model)
    assert after>=before+4


@pytest.mark.parametrize('damage',['missing','shape','nan'])
def test_compact_structural_damage_refuses_reload(tmp_path,damage):
    model=setup(tmp_path,'residual',torch.float32);model,_=convert(model)
    state=deepcopy(model.state_dict());key=next(k for k in state if k.startswith('rewiring_multiscale.') and k.endswith('encoder.weight'))
    if damage=='missing':del state[key]
    elif damage=='shape':state[key]=state[key][:-1]
    else:state[key].fill_(float('nan'))
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(state,str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    with pytest.raises((ValueError,RuntimeError)):load_transformer(tmp_path/'base',dtype=torch.float32)
