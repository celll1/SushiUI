"""Full-parameter token/topology conversion and named optimizer continuity."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from anima_token_lift_training_test import tiny, topology
from anima_local_refiner_test import call
from core.models.anima.residual_unet import configure_training_topology
from core.rewiring.transition import convert, guard_resume, prepare_optimizer, restore_ema


def config(policy='target_native', spec=None):
    return dict(training_method='full_finetune', dit_structure_transition=True,
                vae_swap_token_policy=policy, dit_rewiring_mode='configure', dit_rewiring_spec=spec)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('hybrid', [False, True])
def test_lift_unet_flat_roundtrip_keeps_body_codec_and_output(dtype, hybrid):
    torch.manual_seed(41)
    model = tiny(dtype=dtype)
    x, t, text = torch.randn(1,4,1,8,12).to(dtype), torch.tensor([.4]).to(dtype), torch.randn(1,3,12).to(dtype)
    with torch.no_grad():
        expected = call(model,x,t,text)
    body = dict(model.named_parameters())
    original = deepcopy(model.state_dict())
    spec = topology(model)
    if hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec = default_hybrid_spec(spec, {'main':24})
    configure_training_topology(model, config('preserve_nd',spec), resuming=True)
    with torch.no_grad():
        lifted = call(model,x,t,text)
    torch.testing.assert_close(lifted, expected, atol=.07 if dtype==torch.bfloat16 else 2e-5, rtol=.07 if dtype==torch.bfloat16 else 2e-5)
    assert all(dict(model.named_parameters())[n] is p for n,p in body.items())
    assert model.vae_latent_bridge.declaration['new_scale'] == 16
    configure_training_topology(model, config(), resuming=True)
    assert not hasattr(model,'token_lift_io') and not hasattr(model,'rewiring_modules')
    assert 'hidden_grid' not in model.vae_latent_bridge.declaration
    with torch.no_grad():
        torch.testing.assert_close(call(model,x,t,text),expected,atol=0,rtol=0)
    for name,value in original.items():
        if name=='vae_latent_bridge.noise_alignment.identity':continue
        torch.testing.assert_close(model.state_dict()[name],value,atol=0,rtol=0)
    # The converted declaration and frozen noise identity must also reload strictly.
    clone=tiny(dtype=dtype)
    from core.models.components.latent_adapter import SpatialAlignmentPair
    clone.vae_latent_bridge=SpatialAlignmentPair(model.vae_latent_bridge.declaration).to(dtype=dtype)
    clone.load_state_dict(model.state_dict(),strict=True)


def test_named_moments_keep_steps_and_next_shared_update_after_flatten():
    from core.training.base_trainer import BaseTrainer
    torch.manual_seed(2)
    model=tiny().requires_grad_(True)
    configure_training_topology(model,config('preserve_nd',topology(model)),resuming=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    for p in model.parameters():
        p.grad=torch.ones_like(p)*.02
    opt.step();opt.zero_grad(set_to_none=True)
    saved=deepcopy(opt.state_dict())
    names={id(p):'transformer.'+n for n,p in model.named_parameters()}
    saved['_sushi_param_names']=[[names[id(p)] for p in g['params']] for g in opt.param_groups]
    saved['_sushi_opt_class']='AdamW'
    configure_training_topology(model,config(),resuming=True)
    resumed=torch.optim.AdamW(list(reversed(list(model.parameters()))),lr=1e-4)
    trainer=SimpleNamespace(transformer=model,device='cpu',log_prefix='[test]')
    trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
    states=prepare_optimizer(trainer,[resumed],[saved])
    current=[[trainer._build_ema_param_name_map()[id(p)] for p in g['params']] for g in resumed.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,resumed,states[0],states[0]['_sushi_param_names'],current,'test')
    assert model._dit_structure_transition['optimizer']['removed_records']==3
    old_by_name={n:saved['state'][i] for ns,g in zip(saved['_sushi_param_names'],saved['param_groups']) for n,i in zip(ns,g['params'])}
    for name,p in model.named_parameters():
        for key in ('exp_avg','exp_avg_sq','step'):
            assert torch.equal(resumed.state[p][key],old_by_name['transformer.'+name][key])
        p.grad=torch.ones_like(p)*.03
    expected=[p.detach().clone() for p in resumed.param_groups[0]['params']]
    reference=torch.optim.AdamW(expected,lr=1e-4)
    reference.load_state_dict(deepcopy(resumed.state_dict()))
    for p in expected:p.grad=torch.ones_like(p)*.03
    resumed.step();reference.step()
    for p,e in zip(resumed.param_groups[0]['params'],expected):assert torch.equal(p,e)
    broken=deepcopy(saved);broken.pop('_sushi_param_names')
    with pytest.raises(ValueError,match='named optimizer'):prepare_optimizer(trainer,[resumed],[broken])
    broken=deepcopy(saved);broken['_sushi_param_names'][0][0]='wrong.shared.weight'
    with pytest.raises(ValueError,match='non-structural'):prepare_optimizer(trainer,[resumed],[broken])


def test_guard_and_ema_and_dry_run():
    model=tiny()
    before=deepcopy(model.state_dict())
    spec=topology(model)
    convert(model,config('preserve_nd',spec),'anima',spec,install=False)
    assert not hasattr(model,'token_lift_io')
    for n,v in before.items():assert torch.equal(model.state_dict()[n],v)
    convert(model,config('preserve_nd',spec),'anima',spec)
    trainer=SimpleNamespace(transformer=model,ema_shadow={'transformer.blocks.0.weight':torch.ones(2),'transformer.token_lift_io.phase':torch.ones(4,24)})
    for state in (None,dict(global_step=1,gradient_accumulation_steps=2),dict(global_step=2,occurrence_gradients={'x':1})):
        with pytest.raises(ValueError,match='optimizer boundary'):guard_resume(trainer,state)
    guard_resume(trainer,dict(global_step=2,gradient_accumulation_steps=2))
    shadow={'transformer.blocks.0.weight':torch.ones(2)*3,'transformer.rewiring_modules.removed':torch.ones(1)}
    restore_ema(trainer,shadow)
    assert torch.equal(shadow['transformer.blocks.0.weight'],torch.ones(2)*3)
    assert 'transformer.rewiring_modules.removed' not in shadow
    assert torch.equal(shadow['transformer.token_lift_io.phase'],torch.ones(4,24))


def test_explicit_optin_is_required_and_lora_refused():
    model=tiny()
    configure_training_topology(model,config('preserve_nd',topology(model)),resuming=True)
    with pytest.raises(ValueError,match='without edits'):
        configure_training_topology(model,dict(dit_rewiring_mode='configure',dit_rewiring_spec=topology(model,legacy=True)),resuming=True)
    with pytest.raises(ValueError,match='full-parameter'):
        configure_training_topology(model,dict(config(),training_method='lora'),resuming=True)


@pytest.mark.parametrize('name,classname', [
    ('anima','AnimaRuntimeContracts'),('flux2','Flux2RuntimeContracts'),('krea','KreaRuntimeContracts'),
    ('lens','LensRuntimeContracts'),('zimage','ZImageRuntimeContracts'),('ideogram4','Ideogram4RuntimeContracts'),
    ('minit2i','MiniT2IRuntimeContracts'),('sensenova','SenseNovaRuntimeContracts'),
    ('acestep','AceStepRuntimeContracts'),('ltx2','Ltx2RuntimeContracts'),
    ('minimax_h3_layout','MiniMaxH3WrapperResidualContracts'),
])
def test_native_ports_can_resume_unet_and_flat_without_replacing_shared_parameters(name,classname):
    from importlib import import_module
    import inspect
    from rewiring_preservation_ports_test import tensors
    case=getattr(import_module('backend.tests.dit_rewiring_'+name+'_test'),classname)()
    case.setUp()
    try:
        arch=case.spec['architecture']
        port=import_module('core.models.zimage_residual_unet' if arch=='zimage' else f'core.models.{arch}.residual_unet')
        model=case.wrapper if name=='minimax_h3_layout' else case.model
        if name=='sensenova':
            _,model=case.generation_backend()
        port.restore_topology(model,None)
        model.eval()
        before=dict(model.named_parameters())
        forward=(lambda:model(**case.args)) if name=='minimax_h3_layout' else case.forward
        with torch.no_grad():expected=tensors(forward())
        kwargs=dict(resuming=True)
        if 'trainer' in inspect.signature(port.configure_training_topology).parameters:
            kwargs['trainer']=SimpleNamespace(transformer=model)
        port.configure_training_topology(model,config('target_native',case.spec),**kwargs)
        assert all(dict(model.named_parameters())[n] is p for n,p in before.items())
        port.configure_training_topology(model,config(),**kwargs)
        with torch.no_grad():actual=tensors(forward())
        for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:
        case.tearDown()


@pytest.mark.parametrize('architecture',['qwen_image_21','ming_image_01'])
def test_qwen_and_ming_native_hybrid_flat_roundtrip(architecture):
    from importlib import import_module
    if architecture=='qwen_image_21':
        from hybrid_qwen_test import model_and_spec,_forward
        model,spec,_=model_and_spec()
        x=torch.randn(1,8,12,8)
        forward=lambda:_forward(model,x)
    else:
        from hybrid_ming_test import create_transformer,config as ming_config,hybrid_for
        model=create_transformer(ming_config('zero_masked'),device='cpu',dtype=torch.float32)
        spec=hybrid_for(model)
        x=[torch.randn(16,1,16,16)];text=[torch.randn(5,8)]
        forward=lambda:model(x,torch.tensor([.5]),text).sample[0]
    model.eval()
    port=import_module(f'core.models.{architecture}.residual_unet')
    with torch.no_grad():expected=forward()
    port.configure_training_topology(model,config('target_native',spec),resuming=True)
    port.configure_training_topology(model,config(),resuming=True)
    with torch.no_grad():torch.testing.assert_close(forward(),expected,rtol=0,atol=0)


@pytest.mark.parametrize('policy',['preserve_nd','target_native'])
def test_converted_checkpoint_strict_reload(tmp_path,policy):
    from unittest.mock import patch
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.models.anima.anima_loader import load_anima_dit
    model=tiny()
    configure_training_topology(model,config('preserve_nd',topology(model)),resuming=True)
    configure_training_topology(model,config(policy),resuming=True)
    trainer=SimpleNamespace(transformer=model,config=config(policy),learning_rate=1e-4,unet_lr=None,vae=None)
    adapter=AnimaFullParameterAdapter(trainer)
    adapter.arch_param_groups()
    path=tmp_path/'converted.safetensors'
    codec=SimpleNamespace(provenance='synthetic',locator='synthetic')
    with patch('api.param_defaults.resolve_bundle_vae',return_value=False),patch('core.training.vae_swap.swap_metadata',return_value=(codec,False,{})):
        adapter.write_checkpoint(1,0,path)
    reloaded=load_anima_dit(str(path),dtype=torch.float32)
    assert reloaded.vae_latent_bridge.ready
    assert ('hidden_grid' in reloaded.vae_latent_bridge.declaration)==(policy=='preserve_nd')
    x,t,text=torch.randn(1,4,1,8,12),torch.tensor([.4]),torch.randn(1,3,12)
    with torch.no_grad():torch.testing.assert_close(call(reloaded,x,t,text),call(model,x,t,text),atol=1e-5,rtol=1e-5)


def test_transition_api_and_yaml_contract():
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    assert TrainingRunCreateRequest.model_fields['dit_structure_transition'].default is TRAINING_DEFAULTS['dit_structure_transition']
    section=_build_train_section(config(),total_steps=10,epochs=None,train_unet=True,train_text_encoder=False,arch='anima')
    assert section['dit_structure_transition'] is True
    assert section['dit_rewiring_mode']=='configure' and section['dit_rewiring_spec'] is None
    from core.rewiring.training import validate_training_rewiring
    with pytest.raises(ValueError,match='boolean'):
        validate_training_rewiring(dict(dit_structure_transition='false'),'anima')


def test_nonstandard_source_stride_survives_flatten_and_relift():
    from core.models.components.latent_adapter import SpatialAlignmentPair
    model=tiny()
    model.vae_latent_bridge=SpatialAlignmentPair(dict(model.vae_latent_bridge.declaration,source_token_stride=8))
    configure_training_topology(model,config('preserve_nd'),resuming=True)
    first=deepcopy(model.vae_latent_bridge.declaration['hidden_grid'])
    assert model._residual_unet_spec['parent_grid']==first
    configure_training_topology(model,config(),resuming=True)
    assert model.vae_latent_bridge.declaration['source_token_stride']==8
    configure_training_topology(model,config('preserve_nd'),resuming=True)
    assert model.vae_latent_bridge.declaration['hidden_grid']==first


def test_ming_pending_native_gradients_refuse_transition():
    from core.models.ming_image_01.training_resume import queue_runtime,RUNTIME_KEY
    model=tiny()
    configure_training_topology(model,config(),resuming=True)
    trainer=SimpleNamespace(transformer=model)
    with pytest.raises(ValueError,match='optimizer boundary'):
        queue_runtime(trainer,{RUNTIME_KEY:dict(schema_version=1,gradients={'old':torch.ones(1)})})


def test_flux_external_pack_is_not_its_unit_transformer_patch():
    from dit_rewiring_flux2_test import Flux2RuntimeContracts
    from vae_swap_noise_leak_test import _estimated_pair
    from core.models.flux2.residual_unet import configure_training_topology
    case=Flux2RuntimeContracts();case.setUp()
    try:
        case.model.vae_latent_bridge=_estimated_pair(2,4)
        spec=configure_training_topology(case.model,config('preserve_nd'),resuming=True,install=False)
        assert spec['parent_grid']['source_stride']==16
        assert spec['parent_grid']['target_stride']==32
    finally:
        case.tearDown()


def test_video_wrapper_parameter_aliases_keep_moments_and_ema():
    from core.training.base_trainer import BaseTrainer
    model=torch.nn.Linear(2,2)
    model._dit_structure_transition=dict(architecture='ltx2')
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    for p in model.parameters():p.grad=torch.ones_like(p)
    opt.step();opt.zero_grad(set_to_none=True)
    state=deepcopy(opt.state_dict());state['_sushi_opt_class']='AdamW'
    state['_sushi_param_names']=[['transformer.weight','transformer.bias']]
    live={id(p):'transformer.transformer.'+n for n,p in model.named_parameters()}
    trainer=SimpleNamespace(transformer=model,_build_ema_param_name_map=lambda:live,
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param,
        ema_shadow={'transformer.transformer.weight':torch.zeros_like(model.weight),'transformer.transformer.bias':torch.zeros_like(model.bias)})
    prepared=prepare_optimizer(trainer,[opt],[state])[0]
    assert prepared['_sushi_param_names']==[['transformer.transformer.weight','transformer.transformer.bias']]
    for key,value in state['state'].items():
        for name,tensor in value.items():assert torch.equal(prepared['state'][key][name],tensor)
    shadow={'transformer.weight':torch.ones_like(model.weight),'transformer.bias':torch.ones_like(model.bias)}
    restore_ema(trainer,shadow)
    assert shadow.keys()==trainer.ema_shadow.keys()
    assert torch.equal(shadow['transformer.transformer.weight'],torch.ones_like(model.weight))


def test_aligned_h3_nd_and_flat_keep_native_video_state_and_prediction():
    from minimax_h3_video_alignment_test import setup
    from core.models.minimax_h3.residual_unet import configure_training_topology
    model,pair,args,_=setup(3,False,torch.float32)
    owner=SimpleNamespace(transformer=model)
    with torch.no_grad():expected=model(**args)
    configure_training_topology(model,dict(config('preserve_nd'),dit_rewiring_mode='inherit'),resuming=True,trainer=owner)
    assert pair.declaration['hidden_grid']['source_stride']==32
    assert pair.declaration['hidden_grid']['target_stride']==64
    assert pair.declaration['new_channels']==3 and pair.declaration['new_scale']==32
    with torch.no_grad():lifted=owner.transformer(**args)
    assert all(a.shape==b.shape for a,b in zip(expected,lifted))
    configure_training_topology(owner.transformer,config(),resuming=True,trainer=owner)
    with torch.no_grad():actual=owner.transformer(**args)
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_aligned_audio_nd_flat_uses_decoder_and_keeps_codec_clock():
    from acestep_vae_boundary_test import small_decoder,alignment
    from core.models.acestep.vae_boundary import install_decoder_alignment
    from core.models.acestep.residual_unet import configure_training_topology
    model=small_decoder();pair=alignment(4)
    install_decoder_alignment(model,pair)
    configure_training_topology(model,dict(config('preserve_nd'),dit_rewiring_mode='inherit'),resuming=True)
    assert model._residual_unet_spec['parent_grid']['dimensions']==1
    assert model._residual_unet_spec['parent_grid']['source_stride']==8
    assert model._residual_unet_spec['parent_grid']['target_stride']==16
    assert model.parent_token_io.grid.dimensions==1
    configure_training_topology(model,config(),resuming=True)
    assert not hasattr(model,'parent_token_io')
    assert pair.source.hop_length==4 and pair.target.hop_length==8


def test_reinitialized_branch_resets_only_its_optimizer_moments():
    from core.training.base_trainer import BaseTrainer
    model=tiny()
    configure_training_topology(model,config('preserve_nd',topology(model)),resuming=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    for p in model.parameters():p.grad=torch.ones_like(p)
    opt.step();opt.zero_grad(set_to_none=True)
    names={id(p):'transformer.'+n for n,p in model.named_parameters()}
    state=deepcopy(opt.state_dict());state['_sushi_opt_class']='AdamW'
    state['_sushi_param_names']=[[names[id(p)] for p in g['params']] for g in opt.param_groups]
    model._dit_structure_transition['fresh_parameters']=['token_lift_io.phase']
    trainer=SimpleNamespace(transformer=model,_build_ema_param_name_map=lambda:names,
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    prepared=prepare_optimizer(trainer,[opt],[state])[0]
    assert len(prepared['state'])==len(state['state'])-1
    assert model._dit_structure_transition['optimizer']['reset_moments']==['transformer.token_lift_io.phase']
    for p in model.parameters():p.grad=torch.ones_like(p)
    with pytest.raises(ValueError,match='live gradients'):
        configure_training_topology(model,config(),resuming=True)


def test_legacy_pixel_swap_requires_its_original_source_stride():
    from dit_rewiring_minit2i_test import MiniT2IRuntimeContracts
    from core.models.components.latent_adapter import ImageCodecContract,SpatialAlignmentPair
    from core.models.components.parent_grid import ParentGrid
    from core.models.minit2i.residual_unet import configure_training_topology
    case=MiniT2IRuntimeContracts();case.setUp()
    try:
        declaration=ImageCodecContract(4,16,4,'identity',1,3).declaration(
            source='synthetic',source_identity='old',target_identity='new',old_channels=3,old_scale=1)
        case.model.vae_latent_bridge=SpatialAlignmentPair(declaration)
        with pytest.raises(ValueError,match='original source_stride'):
            configure_training_topology(case.model,config('preserve_nd'),resuming=True,install=False)
        spec=dict(case.spec,regions=[],parent_grid=ParentGrid(16,32).declaration())
        actual=configure_training_topology(case.model,config('preserve_nd',spec),resuming=True,install=False)
        assert actual['parent_grid']==spec['parent_grid']
    finally:
        case.tearDown()
