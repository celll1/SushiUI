"""MOSS Parent compact states retain joint captions, native clocks and artifacts."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.models.components.parent_grid import ParentGrid
from core.rewiring.spec import validate_spec
from core.rewiring.hybrid_spec import default_hybrid_spec,build_hybrid_spec
from core.rewiring.multiscale import DetailStage
from core.depth.conversion import construct
from moss_image_native_test import CONFIG


def parent_model(profile='residual',stride=32,dtype=torch.float32):
    from moss_image_parent_grid_test import parent_spec
    torch.manual_seed(613)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype).eval()
    base=validate_spec(dict(parent_spec(model),parent_grid=ParentGrid(16,stride).declaration()))
    if profile=='hybrid':
        preset=default_hybrid_spec(base,{'main':model.config.dim})
        base=build_hybrid_spec(base,stream_widths=preset['stream_widths'],boundaries=preset['boundaries'],refiners=preset['refiners'],skips=preset['skips'])
    restore_topology(model,base)
    with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
    return model


def compact(model):
    return construct(model,'moss_image',dict(remove=[],insert=[],multiscale_regions=[dict(region='middle',width=8)]))


def arguments(model,dtype=torch.float32):
    generator=torch.Generator().manual_seed(719)
    return (torch.randn(2,8,8,8,generator=generator,dtype=dtype),torch.tensor([250.,730.]),
        torch.randn(2,5,model.config.text_dim,generator=generator,dtype=dtype),
        torch.tensor([[1,0,1,1,0],[1,1,1,1,1]],dtype=torch.bool))


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('stride',[24,32])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_parent_compact_identity_physical_grids_condition_checkpoint_and_reload(tmp_path,monkeypatch,profile,stride,dtype,checkpoint):
    source=parent_model(profile,stride,dtype);args=arguments(source,dtype);before=deepcopy(source.state_dict())
    rng=torch.get_rng_state().clone();student,plan=compact(source);assert torch.equal(rng,torch.get_rng_state())
    with torch.no_grad():torch.testing.assert_close(student(*args).sample,source(*args).sample,rtol=0,atol=0)
    stage=student.rewiring_multiscale.regions['middle'];conditions=[];clocks=[];grids=[];flags=[]
    call=DetailStage.call
    def observed(function,*values,checkpoint=False):
        flags.append(checkpoint);return call(function,*values,checkpoint=checkpoint)
    monkeypatch.setattr(DetailStage,'call',staticmethod(observed))
    student.train();student.gradient_checkpointing=checkpoint
    handles=[student.time_embedding.register_forward_hook(lambda m,a,o:clocks.append(o.detach().clone())),
        student.layers[1].register_forward_pre_hook(lambda m,a:grids.append(tuple(a[0].shape))),
        stage.steps['1'].register_forward_pre_hook(lambda m,a:conditions.append((tuple(a[0].shape),a[2].detach().clone())))]
    try:
        output=student(*args).sample;seen_conditions=list(conditions)
        assert len(clocks)==1 and len(seen_conditions)==2
        high=8*stride//16
        assert [shape for shape,_ in seen_conditions]==[(1,8,high,high)]*2
        for index,(_,condition) in enumerate(seen_conditions):torch.testing.assert_close(condition,clocks[0][index:index+1].to(condition),rtol=0,atol=0)
        assert all(flag==checkpoint for flag in flags) and flags
        assert sorted(shape[1] for shape in grids)==sorted([(high//2)**2+3,(high//2)**2+5])
        output.float().square().mean().backward()
    finally:
        for handle in handles:handle.remove()
    assert all(step.conv2.weight.grad is not None and step.conv2.weight.grad.abs().sum()>0 for step in stage.steps.values())
    assert all(step.feedback.weight.grad is not None and step.feedback.weight.grad.abs().sum()>0 for step in stage.steps.values())
    assert all(torch.equal(value,source.state_dict()[key]) for key,value in before.items())
    with torch.no_grad():
        for step in stage.steps.values():step.conv2.weight.normal_(std=.01);step.feedback.weight.normal_(std=.01)
    path=tmp_path/'parent-compact.safetensors'
    save_file({key:value.contiguous() for key,value in student.state_dict().items()},str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(student)),**model_topology_metadata(student)))
    restored=load_transformer(path,dtype=dtype).eval();student.eval()
    assert restored._residual_unet_spec==plan['target_topology']
    assert all(torch.equal(value,restored.state_dict()[key]) for key,value in student.state_dict().items())
    with torch.no_grad():torch.testing.assert_close(restored(*args).sample,student(*args).sample,rtol=0,atol=0)


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_parent_compact_multiple_updates_learn_time_and_feedback(profile,checkpoint):
    source=parent_model(profile);student,_=compact(source);args=arguments(student)
    student.train();student.gradient_checkpointing=checkpoint;optimizer=torch.optim.AdamW(student.parameters(),lr=.001)
    target=torch.randn_like(args[0]);losses=[]
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True);loss=(student(*args).sample-target).square().mean();loss.backward();optimizer.step();losses.append(float(loss.detach()))
    for step in student.rewiring_multiscale.regions['middle'].steps.values():
        assert step.condition.weight.grad.abs().sum()>0 and step.conv1.weight.grad.abs().sum()>0
        assert step.feedback.weight.grad.abs().sum()>0
    assert losses[-1]<losses[0]

@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_parent_compact_real_training(tmp_path,monkeypatch,method):
    import moss_image_multiscale_test as helper
    original=helper.setup
    def setup(root,profile,dtype):
        model=original(root,'parent' if profile=='residual' else 'parent_hybrid',dtype)
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
        return model
    monkeypatch.setattr(helper,'setup',setup)
    helper.test_actual_training_equipped_compact_state(tmp_path,method)


@pytest.mark.parametrize('operation',['txt','mask','out'])
def test_parent_compact_streaming_control_lora_nag(tmp_path,monkeypatch,operation):
    import moss_image_generation_offload_test as generation
    import moss_image_multiscale_test as helper
    install=generation.install
    monkeypatch.setattr(generation,'install',lambda root,profile:install(root,'parent_hybrid'))
    helper.test_streaming_compact_control_lora_nag_and_outpaint_reference(tmp_path,monkeypatch,operation)


@pytest.mark.parametrize('kind',['api','packed_fp32','packed_bf16','aot','halo_residual','halo_hybrid'])
def test_parent_compact_native_operations(tmp_path,monkeypatch,kind):
    import moss_image_multiscale_test as helper
    source=helper.native_source
    monkeypatch.setattr(helper,'native_source',lambda root,profile,packed=False:source(root,'parent' if profile=='residual' else 'parent_hybrid',packed))
    if kind=='api':helper.test_public_compact_conversion_fit_save_and_reload(tmp_path,monkeypatch)
    elif kind.startswith('packed_'):helper.test_packed_compact_state_reload_and_forward(tmp_path,torch.float32 if kind.endswith('fp32') else torch.bfloat16)
    elif kind=='aot':
        from core.depth.conversion import clone_native
        from core.depth.ports import port_for
        from moss_image_compile_test import backend,owner
        from core.models.moss_image import training_compile as policy
        model,_=compact(parent_model());reference=clone_native(model,port_for('moss_image'));args=arguments(model)
        graphs,calls=backend(monkeypatch);policy.configure(owner(model))
        expected=reference(*args).sample;actual=model(*args).sample
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        expected.square().mean().backward();actual.square().mean().backward()
        for (name,a),(other,b) in zip(reference.named_parameters(),model.named_parameters()):
            assert name==other
            if a.grad is None:assert b.grad is None
            else:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5,msg=name)
        assert graphs and calls
    else:helper.test_compact_partition_halo_covers_fine_convolutions(tmp_path,kind.removeprefix('halo_'))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('text',[False,True])
def test_parent_compact_exact_reference_continuation(tmp_path,monkeypatch,method,text):
    import moss_image_reference_training_test as helper
    from moss_image_parent_grid_test import parent_spec
    from safetensors import safe_open
    equipped=helper.equipped;owner=helper.owner
    def install(root):
        equipped(root);model=load_transformer(root/'base',dtype=torch.float32)
        model.layers.extend(deepcopy(model.layers));model.register_to_config(num_layers=len(model.layers))
        restore_topology(model,parent_spec(model))
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
        model,_=compact(model)
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        metadata.update(model_topology_metadata(model),model_type='moss_image',moss_image_config=json.dumps(native_config(model)))
        (path.parent/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)
    def inherit(*args,**kwargs):
        kwargs['dit_rewiring_mode']='inherit';return owner(*args,**kwargs)
    monkeypatch.setattr(helper,'equipped',install);monkeypatch.setattr(helper,'owner',inherit)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text)


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('stride',[24,32])
def test_parent_compact_partition_repa_all_gradient_oracle(monkeypatch,profile,stride):
    import moss_image_unet_partition_test as helper
    from moss_image_parent_grid_test import parent_spec
    original=helper.model
    def make(*args,**kwargs):
        model=original('residual',False);restore_topology(model,None)
        spec=validate_spec(dict(parent_spec(model),parent_grid=ParentGrid(16,stride).declaration()))
        if profile=='hybrid':spec=default_hybrid_spec(spec,{'main':model.config.dim})
        restore_topology(model,spec)
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
        model,_=compact(model)
        with torch.no_grad():
            for step in model.rewiring_multiscale.regions['middle'].steps.values():
                step.conv2.weight.normal_(std=.01);step.feedback.weight.normal_(std=.01)
        return model
    monkeypatch.setattr(helper,'model',make)
    helper.test_replay_and_all_gradients_match_independent_tile_graph('parent',False,2,shape=(32,48))
