"""Retain refiner parameters and state through explicit MOSS topology changes."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
import torch
from moss_image_structure_transition_test import tiny,spec_for,config as structural_config
from moss_image_structure_transition_test import test_actual_native_transition_keeps_moments_and_resumes_normally as run_transition
from moss_image_local_refiner_test import codec,attach
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from core.models.moss_image.residual_unet import configure_training_topology
from core.models.moss_image.local_refiner import validate_execution,feature_tap


def config(**options):return structural_config(**dict(latent_refiner='inherit',**options))


@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('target',['flat','parent_hybrid'])
@pytest.mark.parametrize('profile',['native','hybrid'])
def test_full_transition_retains_refiner_moments_ema_and_normal_replay(tmp_path,profile,target,mode):
    run_transition(tmp_path,profile,target,ema=True,extra=dict(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode=mode))


@pytest.mark.parametrize('target',['flat','hybrid','parent'])
def test_nonzero_refiner_keeps_tensor_identity_and_source_contract(target):
    from core.models.moss_image.structure_transition import source_view
    from core.models.components.local_refiner import RefinerSpec
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));branch=attach(model,decl)
    model._moss_refiner_codec=decl
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    original=deepcopy(model.local_refiner_manifest);parameters=dict(branch.named_parameters());weights=deepcopy(branch.state_dict())
    topology=spec_for(model,hybrid=True,parent=target=='parent') if target!='flat' else None
    configure_training_topology(model,config(spec=topology),resuming=True)
    assert model.latent_detail_refiner is branch and branch.spec.feature_tap==feature_tap(getattr(model,'_residual_unet_spec',None))
    for name,p in branch.named_parameters():assert p is parameters[name] and torch.equal(p,weights[name])
    validate_execution(model)
    from moss_image_local_refiner_test import pack,unpack
    model.eval();image=torch.randn(1,8,4,6);time=torch.tensor([400.]);text=torch.randn(1,5,16)
    hidden=[];hook=model.final_norm_video.register_forward_pre_hook(lambda module,args:hidden.append(args[0]))
    with torch.no_grad():base=model._forward_base(image,time,text).sample
    hook.remove();features=torch.cat([value.reshape(1,4,6,model.config.dim) for value in hidden])
    with torch.no_grad():
        expected=pack(branch.predict(unpack(image),unpack(base),features,(time/1000).reshape(1,1)))
        torch.testing.assert_close(model(image,time,text).sample,expected,atol=0,rtol=0)
    owner=SimpleNamespace(transformer=model,config={})
    view=source_view(owner)
    assert json.loads(json.dumps(view.transformer.local_refiner_manifest))==json.loads(json.dumps(original))
    assert view.transformer.latent_detail_refiner.spec==RefinerSpec.from_dict(original['entries'][0]['spec'])
    assert model.local_refiner_manifest==model._dit_structure_transition['moss_refiner']['target_manifest']


@pytest.mark.parametrize('damage',['missing','manifest','gradient','width'])
def test_retained_refiner_refuses_unverifiable_boundary_or_width(damage):
    from core.training.local_refiner import guard_resume_state
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));attach(model,decl);model._moss_refiner_codec=decl
    original=deepcopy(model.local_refiner_manifest)
    options=config(spec=spec_for(model,hybrid=True),**({'latent_refiner_width':8} if damage=='width' else {}))
    if damage=='width':
        before=deepcopy(model.state_dict())
        with pytest.raises(ValueError,match='unchanged width'):configure_training_topology(model,options,resuming=True)
        for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
        return
    configure_training_topology(model,options,resuming=True);model.local_refiner_training_mode='joint'
    state=dict(global_step=2,gradient_accumulation_steps=2,local_refiner_state=dict(manifest=json.loads(json.dumps(original)),mode='joint'))
    if damage=='missing':state.pop('local_refiner_state')
    elif damage=='manifest':state['local_refiner_state']['manifest']['entries'][0]['seed']+=1
    else:state['occurrence_gradients']={'x':True}
    with pytest.raises(ValueError,match='boundary' if damage=='gradient' else 'refiner'):guard_resume_state(SimpleNamespace(transformer=model),state)


@pytest.mark.parametrize('damage',['manifest','spec'])
def test_retained_source_view_refuses_changed_target(damage):
    from dataclasses import replace
    from core.models.moss_image.structure_transition import source_view
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));attach(model,decl);model._moss_refiner_codec=decl
    configure_training_topology(model,config(spec=spec_for(model,hybrid=True)),resuming=True)
    if damage=='manifest':model.local_refiner_manifest['entries'][0]['seed']+=1
    else:model.latent_detail_refiner.spec=replace(model.latent_detail_refiner.spec,feature_tap='wrong')
    with pytest.raises(ValueError,match='target changed'):source_view(SimpleNamespace(transformer=model,config={}))


@pytest.mark.parametrize('target',['flat','parent_hybrid'])
def test_existing_base_only_refiner_keeps_parked_branch_and_normal_replay(tmp_path,monkeypatch,target):
    import moss_image_frozen_caption_relora_test as sources
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.local_refiner import make_spec,PREFIX
    from core.models.components.local_refiner import create_refiner,make_manifest,manifest_entry,metadata_for
    from safetensors import safe_open
    from safetensors.torch import save_file
    original=sources.source
    def equipped(root,profile):
        original(root,profile);components=load_components(root/'base',torch_dtype=torch.float32);model=components['transformer']
        decl=read_vae_declaration(native_metadata(components['vae']))
        spec=make_spec(model.config,decl,'image_p2_l4',width=6,topology=getattr(model,'_residual_unet_spec',None))
        model.add_module('latent_detail_refiner',create_refiner(spec,seed=23))
        model.local_refiner_manifest=make_manifest([manifest_entry(spec,prefix=PREFIX,seed=23)])
        with torch.no_grad():model.latent_detail_refiner.out.weight.normal_(std=.03)
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        state=dict(model.state_dict());state.update({'vae.'+name:value for name,value in components['vae'].state_dict().items()})
        save_file(state,str(path),metadata=dict(metadata,**metadata_for(model),**native_metadata(components['vae'])))
    monkeypatch.setattr(sources,'source',equipped)
    run_transition(tmp_path,'hybrid',target,ema=True,extra=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only'))


@pytest.mark.parametrize('damage',['clean','shape','moments'])
def test_parked_removed_structural_record_is_validated_before_retirement(damage):
    from core.training.local_refiner import prepare_optimizer_states
    from core.training.base_trainer import BaseTrainer
    model=torch.nn.Linear(2,2);model.latent_detail_refiner=torch.nn.Linear(1,1)
    removed='transformer.rewiring_modules.retired.weight'
    model._dit_structure_transition=dict(architecture='moss_image',source_structural_shapes={'rewiring_modules.retired.weight':[3,5]},fresh_parameters=[])
    optimizer=torch.optim.AdamW(model.latent_detail_refiner.parameters())
    names={id(p):'transformer.'+n for n,p in model.named_parameters()}
    trainer=SimpleNamespace(transformer=model,optimizer=optimizer,_build_ema_param_name_map=lambda:names,
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    payload=optimizer.state_dict();payload['_sushi_opt_class']='AdamW';payload['_sushi_param_names']=[[names[id(p)] for p in optimizer.param_groups[0]['params']]]
    record=dict(shape=[3,5],optimizer_class='AdamW',group={},state=dict(exp_avg=torch.ones(3,5),exp_avg_sq=torch.ones(3,5),step=torch.tensor(1.)))
    if damage=='shape':record['shape']=[15]
    elif damage=='moments':record['state']['exp_avg']=record['state']['exp_avg_sq']=torch.ones(7)
    parked=dict(version=1,entries={removed:record})
    if damage!='clean':
        with pytest.raises(ValueError,match='Parked MOSS structural source'):prepare_optimizer_states(trainer,[optimizer],[payload],parked)
    else:
        prepare_optimizer_states(trainer,[optimizer],[payload],parked)
        assert removed not in trainer._local_refiner_parked['entries']
        assert model._dit_structure_transition['retired_parked_structural_owners']==[removed]
        assert removed in parked['entries']


def test_retained_refiner_preserves_prior_resize_lineage():
    from dataclasses import asdict
    from core.models.components.local_refiner_resize import resize_refiner
    from core.models.components.local_refiner import make_manifest,manifest_entry,canonical_digest,read_manifest,metadata_for
    from core.models.moss_image.local_refiner import PREFIX
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));old=attach(model,decl);model._moss_refiner_codec=decl
    resized=resize_refiner(old,8,seed=31);model.latent_detail_refiner=resized
    event=dict(stream='image',from_width=6,to_width=8,policy='preserve',seed=31,step=4,parent='resize-fixture',
        source_spec=canonical_digest(asdict(old.spec)),target_spec=canonical_digest(asdict(resized.spec)))
    model.local_refiner_manifest=make_manifest([manifest_entry(resized.spec,prefix=PREFIX,seed=23)],resizes=[event])
    configure_training_topology(model,config(spec=spec_for(model,hybrid=True)),resuming=True)
    saved=read_manifest(metadata_for(model),model.state_dict())
    assert saved['resizes'][0]==event and len(saved['resizes'])==2
    assert saved['resizes'][1]['source_spec']==event['target_spec']


@pytest.mark.parametrize('refiner_request',[None,'off','detach'])
def test_retention_respects_ssot_default_and_explicit_removal(refiner_request):
    from core.models.moss_image.structure_transition import retained_refiner
    from api.param_defaults import TRAINING_DEFAULTS
    assert TRAINING_DEFAULTS['latent_refiner']=='off'
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));branch=attach(model,decl);model._moss_refiner_codec=decl
    manifest=deepcopy(model.local_refiner_manifest);spec=branch.spec
    options={} if refiner_request is None else dict(latent_refiner=refiner_request)
    assert retained_refiner(model,spec_for(model,hybrid=True),options) is None
    assert model.local_refiner_manifest==manifest and branch.spec==spec


def test_retained_refiner_header_only_keeps_parameters_manifest_and_rng():
    model=tiny();decl=read_vae_declaration(native_metadata(codec()));branch=attach(model,decl);model._moss_refiner_codec=decl
    before=deepcopy(model.state_dict());manifest=deepcopy(model.local_refiner_manifest);spec=branch.spec;rng=torch.get_rng_state().clone()
    options=config(spec=spec_for(model,hybrid=True));configure_training_topology(model,options,resuming=True,install=False)
    assert model.local_refiner_manifest==manifest and branch.spec==spec and torch.equal(rng,torch.get_rng_state())
    assert not hasattr(model,'_dit_structure_transition')
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])
