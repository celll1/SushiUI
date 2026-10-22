"""External-codec hidden-grid refiner rebinding, independent features/gradients and replay."""
from copy import deepcopy
from dataclasses import replace
import math
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.structure_transition import retained_refiner,source_view
from core.models.moss_image.residual_unet import configure_training_topology
from core.models.moss_image.local_refiner import validate_execution
from core.models.components.local_refiner import read_manifest,metadata_for
from moss_image_structure_transition_test import spec_for,config
from moss_image_structure_transition_test import test_actual_native_transition_keeps_moments_and_resumes_normally as run_transition
from moss_image_local_refiner_grid_test import equip
from moss_image_local_refiner_test import pack,unpack


@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('target',['flat','parent_hybrid'])
def test_external_codec_grid_transition_keeps_refiner_moments_ema_and_replay(tmp_path,mode,profile,target):
    run_transition(tmp_path,profile,target,aligned=True,ema=True,
        extra=dict(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode=mode))


@pytest.fixture(scope='module',params=[(2,1),(16,3)],ids=['c1s2','c3s16'])
def equipped_source(tmp_path_factory,request):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.model import load_transformer
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration
    torch.manual_seed(607)
    scale,channels=request.param
    path=aligned_source(tmp_path_factory.mktemp('refiner-grid-source'),existing=True,layout='hybrid',scale=scale,channels=channels)
    model=load_transformer(path,dtype=torch.float32)
    branch=equip(model,read_vae_declaration(read_metadata(str(path))))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model._test_source_file=path
    return model


def transition(model,target,*,install=True):
    topology=spec_for(model,hybrid=True,parent=False) if target=='parent' else None
    options=config('preserve_nd' if target=='parent' else 'target_native',topology,latent_refiner='inherit')
    return configure_training_topology(model,options,resuming=True,install=install)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('target',['flat','parent'])
def test_grid_rebind_preserves_physical_contract_and_independent_output_gradients(tmp_path,equipped_source,dtype,checkpointing,target):
    torch.manual_seed(610)
    model=deepcopy(equipped_source).to(dtype=dtype);model.latent_detail_refiner.float()
    if target=='parent':transition(model,'flat')
    model.zero_grad(set_to_none=True)
    branch=model.latent_detail_refiner;spec=branch.spec;parameters=dict(branch.named_parameters())
    weights=deepcopy(branch.state_dict());alignment=deepcopy(model.vae_latent_bridge.declaration)
    coefficients={key:value.clone() for key,value in model.vae_latent_bridge.state_dict().items() if not key.endswith('identity')}
    transition(model,target);validate_execution(model)
    assert model.latent_detail_refiner is branch
    assert replace(branch.spec.grid,alignment_digest=spec.grid.alignment_digest)==spec.grid
    assert branch.spec.grid.alignment_digest!=spec.grid.alignment_digest
    assert branch.spec.prediction==spec.prediction
    assert ('hidden_grid' in model.vae_latent_bridge.declaration)==(target=='parent')
    for name,p in branch.named_parameters():assert p is parameters[name] and torch.equal(p,weights[name])
    for name,value in coefficients.items():assert torch.equal(value,model.vae_latent_bridge.state_dict()[name])
    view=source_view(SimpleNamespace(transformer=model,config={}))
    assert view.transformer.vae_latent_bridge.declaration==alignment
    assert view.transformer.latent_detail_refiner.spec==spec
    read_manifest(metadata_for(model),model.state_dict())
    model.train();model.gradient_checkpointing=checkpointing
    from core.models.moss_image.residual_unet import spatial_alignment
    ah,aw=spatial_alignment(model);height=math.lcm(4,ah);width=2*math.lcm(4,aw)
    image=torch.randn(2,model.vae_latent_bridge.declaration['new_channels']*4,height,width,dtype=dtype);text=torch.randn(2,5,model.config.text_dim,dtype=dtype)
    times=torch.tensor([200.,700.]);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    features=[];hook=model.final_norm_video.register_forward_pre_hook(lambda module,args:features.append(args[0]))
    delattr(model,'latent_detail_refiner')
    try:base=model(image,times,text,mask).sample
    finally:model.add_module('latent_detail_refiner',branch);hook.remove()
    hidden=torch.cat([value.reshape(1,height,width,model.config.dim) for value in features])
    expected=pack(branch.predict(unpack(image),unpack(base),hidden,(times/1000).reshape(2,1),checkpoint_blocks=checkpointing))
    actual=model(image,times,text,mask).sample
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    owned=[p for p in model.parameters() if p.requires_grad]
    a=torch.autograd.grad(expected.float().square().mean(),owned,allow_unused=True)
    b=torch.autograd.grad(actual.float().square().mean(),owned,allow_unused=True)
    import json
    named={id(p):name for name,p in model.named_parameters()};errors=[]
    for p,first,second in zip(owned,a,b):
        if first is not None and second is not None:
            delta=(first.float()-second.float());scale=max(first.float().norm().item(),second.float().norm().item(),1e-30)
            errors.append(dict(parameter=named[id(p)],dtype=str(first.dtype),relative_l2=delta.norm().item()/scale,
                max_abs=delta.abs().max().item(),peak=max(first.float().abs().max().item(),second.float().abs().max().item())))
    (tmp_path/'gradient-errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
    for p,first,second in zip(owned,a,b):
        if first is None:assert second is None;continue
        assert second is not None and torch.isfinite(first).all() and torch.isfinite(second).all()
        name=named[id(p)]
        if name.startswith('latent_detail_refiner.'):
            torch.testing.assert_close(first,second,rtol=0,atol=0,msg=name)
        elif dtype==torch.bfloat16:
            # Base/feature adjoints can add in a different order at BF16 boundaries.
            budget=4*torch.finfo(torch.bfloat16).eps
            delta=(first.float()-second.float())
            scale=max(first.float().norm().item(),second.float().norm().item(),1e-30)
            peak=max(first.float().abs().max().item(),second.float().abs().max().item(),1e-30)
            assert delta.norm().item()<=budget*scale,name
            assert delta.abs().max().item()<=budget*peak,name
        else:torch.testing.assert_close(first,second,rtol=2e-4,atol=2e-6,msg=name)
    assert not torch.equal(actual,base)
    for parameter in (branch.context_proj.weight,branch.out.weight):
        gradient=b[next(index for index,value in enumerate(owned) if value is parameter)]
        assert gradient is not None and gradient.abs().sum()>0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('field,value',[('new_channels',7),('new_scale',8),('norm','batchnorm'),('norm_pack',2),
    ('source_identity','different-source'),('target_identity','different-target'),('output_prediction','sample_v1'),('source_token_stride',8)])
def test_refiner_rebind_refuses_changed_codec_or_prediction_before_mutation(equipped_source,field,value):
    model=deepcopy(equipped_source);before=deepcopy(model.state_dict());manifest=deepcopy(model.local_refiner_manifest)
    declaration=deepcopy(model.vae_latent_bridge.declaration)
    declaration[field]=value if declaration.get(field)!=value else 'different'
    with pytest.raises(ValueError,match='codec|prediction'):
        retained_refiner(model,None,dict(latent_refiner='inherit'),alignment=declaration)
    assert model.local_refiner_manifest==manifest
    for name,tensor in before.items():assert torch.equal(tensor,model.state_dict()[name])


def equipped_bundle(source,destination):
    from core.models.moss_image.model import load_transformer
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration
    from safetensors.torch import load_file,save_file
    metadata=read_metadata(str(source));model=load_transformer(source,dtype=torch.float32)
    branch=equip(model,read_vae_declaration(metadata))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    state=load_file(str(source));prefix=next(value for value in ('transformer.','') if value+'video_embedder.weight' in state)
    state.update({prefix+'latent_detail_refiner.'+name:value for name,value in branch.state_dict().items()})
    destination.parent.mkdir(parents=True,exist_ok=True)
    save_file(state,str(destination),metadata=dict(metadata,**metadata_for(model)))
    from core.models.moss_image.component_locators import component_paths
    import json
    paths=component_paths(source,require_native_vae=False)
    locators=dict(format='moss-components-v2',**{key:str(paths[key].resolve()) for key in ('text_encoder','vae','tokenizer')})
    destination.with_name(destination.name+'.components.json').write_text(json.dumps(locators),encoding='utf-8')
    return destination


@pytest.mark.parametrize('target',['flat','parent_hybrid'])
def test_external_codec_base_only_retains_parked_refiner_and_replay(tmp_path,monkeypatch,target):
    import moss_image_codec_partition_test as sources
    original=sources.aligned_source
    def source(root,**options):return equipped_bundle(original(root,**options),root/'equipped.safetensors')
    monkeypatch.setattr(sources,'aligned_source',source)
    run_transition(tmp_path,'hybrid',target,aligned=True,ema=True,
        extra=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only'))


@pytest.mark.parametrize('target',['flat','parent'])
def test_public_api_retained_codec_grid_create_edit_and_yaml(tmp_path,monkeypatch,equipped_source,target):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public_api
    from moss_image_partition_global_test import OPTIONS
    path=equipped_bundle(equipped_source._test_source_file,tmp_path/'equipped.safetensors')
    options=config('target_native' if target=='flat' else 'preserve_nd',
        None if target=='flat' else spec_for(equipped_source,hybrid=True,parent=False),latent_refiner='inherit',bundle_vae=True)
    public_api(tmp_path,monkeypatch,'full_finetune',model_path_override=str(path),
        extra_training_options=dict(OPTIONS,**{key:value for key,value in options.items() if key!='training_method'}))


@pytest.mark.parametrize('target',['flat','parent'])
def test_external_grid_header_only_keeps_codec_refiner_tensors_and_rng(equipped_source,target):
    model=deepcopy(equipped_source);before=deepcopy(model.state_dict());manifest=deepcopy(model.local_refiner_manifest)
    alignment=deepcopy(model.vae_latent_bridge.declaration);spec=model.latent_detail_refiner.spec;rng=torch.get_rng_state().clone()
    transition(model,target,install=False)
    assert not hasattr(model,'_dit_structure_transition')
    assert model.local_refiner_manifest==manifest and model.latent_detail_refiner.spec==spec
    assert model.vae_latent_bridge.declaration==alignment and torch.equal(rng,torch.get_rng_state())
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])


@pytest.mark.parametrize('equipped_source',[(2,1)],indirect=True,ids=['c1s2'])
@pytest.mark.parametrize('shape,pattern',[((4,6),'Canvas does not align'),((4,8),'Region middle grid')])
def test_parent_grid_still_refuses_unaligned_external_canvas(equipped_source,shape,pattern):
    from core.rewiring.parent_grid import _calls
    model=deepcopy(equipped_source);transition(model,'flat');transition(model,'parent')
    before=deepcopy(model.state_dict())
    with pytest.raises(ValueError,match=pattern):
        model(torch.randn(1,4,*shape),torch.tensor([300.]),torch.randn(1,5,model.config.text_dim))
    assert not _calls.get()
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])


def test_other_architecture_hidden_grid_refiner_policy_is_unchanged(monkeypatch):
    from core.rewiring import transition as module
    model=torch.nn.Linear(2,2);model.latent_detail_refiner=torch.nn.Linear(1,1)
    model.vae_latent_bridge=SimpleNamespace(declaration=dict(hidden_grid='source'))
    before=deepcopy(model.state_dict())
    monkeypatch.setattr(module,'target',lambda *args:(None,dict(hidden_grid='target')))
    with pytest.raises(ValueError,match='requires explicit latent_refiner=off'):
        module.convert(model,config(latent_refiner='inherit'),'anima',None,install=False,native={})
    assert not hasattr(model,'_dit_structure_transition')
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])
