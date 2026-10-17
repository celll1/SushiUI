"""Arbitrary widths, predictive continuity and selective continuation state."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest
import torch

from core.models.components.local_refiner import (
    METADATA_KEY, create_refiner, expected_shapes, make_manifest, manifest_entry, metadata_for, read_manifest,
)
from core.models.components.local_refiner_resize import resize_refiner
from core.training.local_refiner import guard_resume_state, prepare_optimizer_states, restore_ema
from backend.tests.local_latent_refiner_test import spec
from backend.tests.local_refiner_resume_test import Trainer, named_state, step


def inputs(s):
    dims=len(s.patch)
    return (torch.randn(2,s.grid.channels,*((4,)*dims)),torch.randn(2,s.grid.channels,*((4,)*dims)),
            torch.randn(2,*((2,)*dims),s.feature_width),torch.tensor([[.2],[.8]]))


@pytest.mark.parametrize('dims',[1,2,3])
@pytest.mark.parametrize('width',[9,16,23])
def test_expansion_preserves_trained_prediction_and_rng(dims,width):
    source=create_refiner(spec(dims),seed=17)
    torch.nn.init.normal_(source.out.weight,std=.1)
    args=inputs(source.spec)
    before=source(*args)
    rng=torch.get_rng_state().clone()
    expanded=resize_refiner(source,width,seed=29)
    assert torch.equal(torch.get_rng_state(),rng)
    assert expanded.spec.normalization_channels==8
    assert expanded.spec.step_embedding_width==8
    assert expanded.time_mlp[0].in_features==source.time_mlp[0].in_features
    torch.testing.assert_close(before,expanded(*args),rtol=3e-6,atol=3e-6)
    tiled=expanded.forward_tiled(*args,tile_shape=(2,)*dims)
    torch.testing.assert_close(tiled,expanded(*args),rtol=3e-6,atol=3e-6)


def test_new_channels_receive_gradients_without_changing_initial_output():
    source=create_refiner(spec(),seed=17)
    torch.nn.init.normal_(source.out.weight,std=.03)
    expanded=resize_refiner(source,13,seed=29)
    args=inputs(source.spec)
    optimizer=torch.optim.AdamW(expanded.parameters(),lr=1e-3)
    expanded(*args).square().mean().backward()
    assert expanded.stem.weight.grad[8:].abs().sum()>0
    assert expanded.blocks[-1].conv2.weight.grad[8:].abs().sum()>0
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    expanded(*args).square().mean().backward()
    assert expanded.context_proj.weight.grad[8*4:].abs().sum()>0


def test_odd_clock_width_repeated_expansion_and_explicit_reduction():
    s=replace(spec(width=9),normalization_channels=9,step_embedding_width=9)
    source=create_refiner(s,seed=17)
    torch.nn.init.normal_(source.out.weight,std=.03)
    args=inputs(s)
    first=resize_refiner(source,13,seed=29)
    second=resize_refiner(first,20,seed=31)
    torch.testing.assert_close(source(*args),second(*args),rtol=3e-6,atol=3e-6)
    with pytest.raises(ValueError,match='truncate'):
        resize_refiner(second,3,seed=31)
    reduced=resize_refiner(second,3,seed=31,allow_shrink=True)
    assert reduced.spec.width==3 and torch.isfinite(reduced(*args)).all()
    reduced(*args).square().mean().backward()
    assert reduced.out.weight.grad.abs().sum()>0


def test_custom_v2_round_trip_refuses_old_reader_and_corrupt_shapes():
    source=create_refiner(spec(),seed=17)
    expanded=resize_refiner(source,11,seed=29)
    manifest=make_manifest([manifest_entry(expanded.spec,prefix='latent_detail_refiner.',seed=17)])
    metadata={METADATA_KEY:json.dumps(manifest)}
    state={'latent_detail_refiner.'+k:v for k,v in expanded.state_dict().items()}
    assert manifest['version']==2 and read_manifest(metadata,state)==json.loads(json.dumps(manifest))
    old=deepcopy(manifest);old.update(version=1,minimum_reader='sushi_local_refiner_v1')
    with pytest.raises(ValueError,match='reader v2'):
        read_manifest({METADATA_KEY:json.dumps(old)},state)
    state['latent_detail_refiner.time_mlp.0.weight']=state['latent_detail_refiner.time_mlp.0.weight'][:,:-1]
    with pytest.raises(ValueError,match='shape/dtype'):
        read_manifest(metadata,state)


def resize_trainer(trainer,width=11,*,source_mode='joint'):
    source=trainer.transformer.latent_detail_refiner
    manifest=trainer.transformer.local_refiner_manifest
    resized=resize_refiner(source,width,seed=29)
    trainer.local_refiner_newly_attached=False
    trainer.local_refiner_resize=dict(source_manifest=deepcopy(manifest),source_spec=source.spec,
        source_shapes=expected_shapes(source.spec),seed=29,source_mode=source_mode)
    trainer.transformer.latent_detail_refiner=resized
    trainer.transformer.local_refiner_manifest=make_manifest([
        manifest_entry(resized.spec,prefix='latent_detail_refiner.',seed=17)])
    return resized


def small_trainer():
    trainer=Trainer()
    trainer.local_refiner_newly_attached=False
    module=create_refiner(spec(),seed=17)
    trainer.transformer.latent_detail_refiner=module
    trainer.transformer.local_refiner_manifest=make_manifest([
        manifest_entry(module.spec,prefix='latent_detail_refiner.',seed=17)])
    trainer.transformer.local_refiner_training_mode='joint'
    return trainer


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_resize_resets_only_branch_moments_and_keeps_inactive_base(mode):
    trainer=small_trainer()
    base=list(trainer.transformer.base.parameters())
    old_branch=list(trainer.transformer.latent_detail_refiner.parameters())
    original=torch.optim.AdamW([{'params':base},{'params':old_branch}],lr=1e-3)
    step(original)
    expected=[deepcopy(original.state[p]) for p in base]
    saved=named_state(trainer,original)
    branch=list(resize_trainer(trainer).parameters())
    trainer.transformer.local_refiner_training_mode=mode
    live_params=branch if mode=='refiner_only' else base if mode=='base_only' else base+branch
    live=torch.optim.AdamW(live_params,lr=1e-3)
    prepared=prepare_optimizer_states(trainer,[live],[saved])
    assert trainer._load_optimizer_state_by_parameter_name(
        live,prepared[0],prepared[0]['_sushi_param_names'],prepared[0]['_sushi_param_names'],'width test')
    for p in branch:
        assert not live.state.get(p)
    fresh=trainer._optimizer_fresh_param_ids[id(live)]
    assert fresh==({id(p) for p in branch} if mode!='base_only' else set())
    if mode!='refiner_only':
        for p,old in zip(base,expected):
            for key,value in old.items():
                torch.testing.assert_close(live.state[p][key],value,rtol=0,atol=0)
    parked=trainer._local_refiner_parked['entries']
    assert len(parked)==(len(base) if mode=='refiner_only' else len(branch) if mode=='base_only' else 0)
    step(live)


def test_resize_checks_old_moments_before_reset_and_requires_named_source():
    trainer=small_trainer()
    original=torch.optim.AdamW(trainer.transformer.parameters(),lr=1e-3)
    step(original)
    saved=named_state(trainer,original)
    resize_trainer(trainer)
    live=torch.optim.AdamW(trainer.transformer.parameters(),lr=1e-3)
    bad=deepcopy(saved)
    index=next(i for names,g in zip(bad['_sushi_param_names'],bad['param_groups'])
               for name,i in zip(names,g['params']) if '.latent_detail_refiner.stem.weight' in name)
    bad['state'][index]['exp_avg']=torch.zeros(1)
    bad['state'][index]['exp_avg_sq']=torch.zeros(1)
    with pytest.raises(ValueError,match='moments do not fit'):
        prepare_optimizer_states(trainer,[live],[bad])
    bad=deepcopy(saved)
    bad.pop('_sushi_param_names')
    with pytest.raises(ValueError,match='named optimizer'):
        prepare_optimizer_states(trainer,[live],[bad])


def test_resize_migrates_ema_prediction_and_keeps_base_shadow():
    trainer=small_trainer()
    source=deepcopy(trainer.transformer.latent_detail_refiner)
    torch.nn.init.normal_(source.out.weight,std=.03)
    shadows={'transformer.base.'+name:p.detach().clone()+.1 for name,p in trainer.transformer.base.named_parameters()}
    shadows.update({'transformer.latent_detail_refiner.'+name:p.detach().clone() for name,p in source.named_parameters()})
    base={name:value.clone() for name,value in shadows.items() if '.base.' in name}
    resized=resize_trainer(trainer)
    trainer.ema_shadow={};trainer._ema_param_order=[]
    restore_ema(trainer,shadows)
    for name,value in base.items():
        assert torch.equal(shadows[name],value)
    model=create_refiner(resized.spec,seed=0)
    model.load_state_dict({name:shadows['transformer.latent_detail_refiner.'+name] for name in model.state_dict()})
    args=inputs(source.spec)
    torch.testing.assert_close(source(*args),model(*args),rtol=3e-6,atol=3e-6)


def test_width_change_rejects_pending_gradients_and_wrong_source_manifest():
    trainer=small_trainer()
    source=deepcopy(trainer.transformer.local_refiner_manifest)
    resize_trainer(trainer)
    state=dict(global_step=4,gradient_accumulation_steps=2,
        local_refiner_state=dict(manifest=source,mode='joint'))
    guard_resume_state(trainer,state)
    with pytest.raises(ValueError,match='pending gradients'):
        guard_resume_state(trainer,dict(state,occurrence_gradients={'parameter_count':1}))
    with pytest.raises(ValueError,match='structure changed'):
        guard_resume_state(trainer,dict(state,local_refiner_state=dict(manifest={},mode='joint')))


@pytest.mark.parametrize('width',[1,7,65,192])
def test_anima_custom_width_save_load_including_low_rank_and_odd(tmp_path,width):
    from core.models.anima.local_refiner import configure_training
    from core.models.anima.residual_unet import native_config
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.components.spatial_swap import artifact_metadata
    from safetensors.torch import save_file
    from backend.tests.anima_local_refiner_test import tiny,call
    model=tiny()
    trainer=SimpleNamespace(transformer=model,config=dict(latent_refiner='attach',latent_refiner_width=width),
        trains_base_weights=True,train_unet=True,model_path=str(tmp_path/'source'),seed=17)
    configure_training(trainer)
    assert model.latent_detail_refiner.spec.width==width
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight,std=.01)
    model.eval().requires_grad_(False)
    metadata=dict(artifact_metadata(model),**metadata_for(model),transformer_config=json.dumps(native_config(model)))
    path=tmp_path/'custom.safetensors'
    save_file({'net.'+k:v.contiguous() for k,v in model.state_dict().items()},str(path),metadata=metadata)
    restored=load_anima_dit(str(path),dtype=torch.float32,device='cpu')
    assert restored.latent_detail_refiner.spec==model.latent_detail_refiner.spec
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,restored.state_dict()[name],rtol=0,atol=0)
    args=(torch.randn(1,4,1,8,8),torch.tensor([.4]),torch.randn(1,3,12))
    torch.testing.assert_close(call(model,*args),call(restored,*args),rtol=3e-6,atol=3e-6)


def test_anima_resize_history_loader_and_normal_resume(tmp_path):
    from core.models.anima.local_refiner import configure_training
    from core.models.anima.residual_unet import native_config
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.components.spatial_swap import artifact_metadata
    from safetensors.torch import save_file
    from backend.tests.anima_local_refiner_test import tiny,equip,call
    model=equip(tiny()).eval().requires_grad_(False)
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight,std=.01)
    model.local_refiner_manifest=json.loads(json.dumps(model.local_refiner_manifest))
    source_manifest=deepcopy(model.local_refiner_manifest)
    source_path=tmp_path/'source.safetensors'
    source_path.with_name('source_state.json').write_text(json.dumps(dict(global_step=400,
        gradient_accumulation_steps=1,local_refiner_state=dict(mode='joint',manifest=source_manifest))))
    trainer=SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',latent_refiner_width=193),
        trains_base_weights=True,train_unet=True,model_path=str(source_path),seed=17)
    args=(torch.randn(1,4,1,8,8),torch.tensor([.4]),torch.randn(1,3,12))
    before=call(model,*args)
    rng=torch.get_rng_state().clone()
    configure_training(trainer)
    assert torch.equal(torch.get_rng_state(),rng)
    torch.testing.assert_close(before,call(model,*args),rtol=3e-6,atol=3e-6)
    assert model.local_refiner_manifest['resizes'][0]['step']==400
    state={'net.'+name:value.contiguous() for name,value in model.state_dict().items()}
    metadata=dict(artifact_metadata(model),**metadata_for(model),transformer_config=json.dumps(native_config(model)))
    path=tmp_path/'resized.safetensors'
    save_file(state,str(path),metadata=metadata)
    restored=load_anima_dit(str(path),dtype=torch.float32,device='cpu')
    torch.testing.assert_close(call(model,*args),call(restored,*args),rtol=3e-6,atol=3e-6)
    normal=SimpleNamespace(transformer=restored,config=dict(latent_refiner='inherit',latent_refiner_width=193),
        trains_base_weights=True,train_unet=True,model_path=str(path),seed=17)
    configure_training(normal)
    assert not hasattr(normal,'local_refiner_resize')
    normal.config.update(latent_refiner_width=0,latent_refiner_profile='image_p2_k128_l4')
    configure_training(normal)
    assert restored.latent_detail_refiner.spec.width==193 and not hasattr(normal,'local_refiner_resize')
    normal.config.update(latent_refiner_width=65)
    with pytest.raises(ValueError,match='truncate'):
        configure_training(normal)
    normal.config['latent_refiner_resize_policy']='truncate'
    configure_training(normal)
    assert len(restored.local_refiner_manifest['resizes'])==2
    saved=metadata_for(restored)
    read_manifest(saved,restored.state_dict())


def test_resize_of_never_optimized_frozen_branch_keeps_future_moments_fresh():
    trainer=small_trainer()
    base=list(trainer.transformer.base.parameters())
    original=torch.optim.AdamW(base,lr=1e-3)
    step(original)
    saved=named_state(trainer,original)
    resize_trainer(trainer,source_mode='base_only')
    trainer.transformer.local_refiner_training_mode='joint'
    live=torch.optim.AdamW(trainer.transformer.parameters(),lr=1e-3)
    prepared=prepare_optimizer_states(trainer,[live],[saved])
    assert len(prepared[0]['state'])==len(base)
