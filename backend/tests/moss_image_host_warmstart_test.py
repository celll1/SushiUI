"""Shared moment seeds compose with conventional host-gradient MOSS Full runs."""
from copy import deepcopy
from types import SimpleNamespace
import shutil
import pytest
import torch
from core.models.moss_image.optimizer_warmstart import validate_config,apply,name,ATTR
from moss_image_native_io_training_test import compare_state


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('trigger',[{'gradient_accumulation_steps':3},{'use_ema':True},{'dit_partition_training_enabled':True}])
def test_host_gradient_policy_accepts_seed(algorithm,trigger):
    validate_config(dict(moss_optimizer_warmstart_path='seed.pt',optimizer=algorithm,
        blocks_to_swap=1,gradient_checkpointing=True,**trigger),'full_finetune')


@pytest.mark.parametrize('extra',[{'block_swap_h2d_only':True},{'num_optimizer_groups':2},
    {'optimizer':'adamw8bit'},{'optimizer_schedule_free':True}])
def test_other_streaming_shapes_still_refuse(extra):
    with pytest.raises(ValueError):
        validate_config(dict(dict(moss_optimizer_warmstart_path='seed.pt',optimizer='adamw',
            blocks_to_swap=1,gradient_checkpointing=True,gradient_accumulation_steps=3),**extra),'full_finetune')


@pytest.fixture(scope='module',params=[(algorithm,kind) for algorithm in ('adamw','adafactor') for kind in ('plain','hybrid','clean')])
def seed_source(request,tmp_path_factory):
    algorithm,kind=request.param;root=tmp_path_factory.mktemp('seed-'+algorithm+'-'+kind)
    if kind=='clean':
        from moss_image_clean_optimizer_warmstart_test import make_clean_seed
        result=make_clean_seed(root,'native',algorithm);path,seed=result['path'],result['seed']
    else:
        from moss_image_optimizer_warmstart_test import source
        path,seed=source(root,algorithm,kind=='hybrid')
    return dict(path=path,seed=seed,algorithm=algorithm,kind=kind)


def owner(source,folder,seed,*,streamed,resume=None,partitioned=False,extra=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.model import _package_files
    blocks=min(3,_package_files(source['path'])[1]['num_layers']-1) if streamed else 0
    config=dict(seed=29,bundle_vae=True,optimizer=source['algorithm'],gradient_checkpointing=True,
        moss_optimizer_warmstart_path=str(seed),blocks_to_swap=blocks,block_swap_h2d_only=False,
        block_swap_ring_size=1,latent_refiner='inherit',train_text_encoder=True,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=1,
        dit_partition_training_enabled=partitioned,dit_partition_mode='fixed',dit_partition_fixed_count=2)
    config.update(extra or {})
    return FullParameterTrainer(model_path=str(source['path']),output_dir=str(folder),device='cpu',
        blocks_to_swap=blocks,weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_text_encoder=True,resume_from_checkpoint=resume,train_config=config)


def train(target,items,resume=None):
    from moss_image_control_training_test import train as shared
    shared(target,items,resume,num_epochs=12,total_steps=6,save_every_n_steps=2,base_resolutions=[64],
        multi_noise_timesteps=2,gradient_accumulation_steps=3,text_encoding_mode='onthefly_gpu',optimizer_type=target.config['optimizer'])


def test_host_seed_maps_exact_states_without_changing_weights_rng_or_scheduler(monkeypatch,tmp_path,seed_source):
    from moss_image_frozen_swap_integration_test import cpu_setup
    cpu_setup(monkeypatch)
    target=owner(seed_source,tmp_path/'run',seed_source['seed'],streamed=True)
    conductor=target.layer_offload_conductor
    assert conductor.conventional_backward and conductor.cpu_gradient_masters
    target.setup_optimizer(seed_source['algorithm'],'constant',6)
    rng=torch.get_rng_state().clone();weights=deepcopy(target.transformer.state_dict())
    scheduler=deepcopy(target.lr_scheduler.state_dict());rates=[g['lr'] for g in target.optimizer.param_groups]
    apply(target)
    assert torch.equal(rng,torch.get_rng_state()) and target.lr_scheduler.state_dict()==scheduler
    assert rates==[g['lr'] for g in target.optimizer.param_groups]
    compare_state(weights,target.transformer.state_dict())
    seed=torch.load(seed_source['seed'],map_location='cpu',weights_only=True);mapping=target._build_ema_param_name_map();kept=0
    for group in target.optimizer.param_groups:
        for parameter in group['params']:
            entry=seed['entries'].get(name(mapping[id(parameter)]));actual=target.optimizer.state.get(parameter)
            if entry is None:assert not actual
            else:compare_state(actual,entry['state']);kept+=1
    assert kept==getattr(target.transformer,ATTR)['kept_records']>0
    assert conductor._host_ids and all(p.device.type=='cpu' for p in target.transformer.parameters() if id(p) in conductor._host_ids)
    assert not conductor.engine.active and not torch.cuda.is_initialized()


@pytest.mark.parametrize('partitioned',[False,True])
def test_real_host_warmstart_matches_resident_and_pending_resume_without_seed(monkeypatch,tmp_path,seed_source,partitioned):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_codec_partition_test import dataset
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);items=dataset(tmp_path/'data')
    seed=tmp_path/'seed.pt';shutil.copy2(seed_source['seed'],seed)
    resident=owner(seed_source,tmp_path/'resident'/'run',seed,streamed=False,partitioned=partitioned);train(resident,items)
    actual=owner(seed_source,tmp_path/'streamed'/'run',seed,streamed=True,partitioned=partitioned)
    actual_conductor=actual.layer_offload_conductor;assert actual_conductor.cpu_gradient_masters
    train(actual,items)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(actual,key).state_dict(),getattr(resident,key).state_dict())
    compare_state(actual.optimizer.state_dict()['state'],resident.optimizer.state_dict()['state']);compare_state(actual.ema_shadow,resident.ema_shadow)
    payload=torch.load(actual.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients'] and payload[RUNTIME_KEY]['recipe']['optimizer_warmstart']['kept_records']>0
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in actual.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink();restored=owner(seed_source,folder,seed,streamed=True,resume='latest',partitioned=partitioned)
    restored_conductor=restored.layer_offload_conductor;assert restored_conductor.cpu_gradient_masters
    train(restored,items,'latest')
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(actual,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(actual.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state']);compare_state(actual.ema_shadow,restored.ema_shadow)
    assert not actual_conductor.engine.active and not restored_conductor.engine.active
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['missing','fake','closed'])
def test_live_execution_guard_refuses_before_mutation_even_with_stale_config(monkeypatch,tmp_path,seed_source,damage):
    from moss_image_frozen_swap_integration_test import cpu_setup
    cpu_setup(monkeypatch);target=owner(seed_source,tmp_path/'run',seed_source['seed'],streamed=True)
    target.setup_optimizer(seed_source['algorithm'],'constant',6);conductor=target.layer_offload_conductor
    target.config['blocks_to_swap']=0
    if damage=='missing':target.layer_offload_conductor=None
    elif damage=='fake':target.layer_offload_conductor=SimpleNamespace(cpu_gradient_masters=True,conventional_backward=True)
    else:conductor.cleanup()
    before=deepcopy(target.optimizer.state_dict());weights=deepcopy(target.transformer.state_dict())
    with pytest.raises(ValueError,match='installed host-gradient conductor'):apply(target)
    compare_state(before,target.optimizer.state_dict());compare_state(weights,target.transformer.state_dict())
    conductor.cleanup();assert not torch.cuda.is_initialized()


def test_public_host_seed_create_edit_yaml(monkeypatch,tmp_path,seed_source):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        model_path_override=str(seed_source['path']),extra_training_options=dict(
            moss_optimizer_warmstart_path=str(seed_source['seed']),optimizer=seed_source['algorithm'],bundle_vae=True,
            blocks_to_swap=1,block_swap_h2d_only=False,block_swap_ring_size=1,gradient_checkpointing=True,
            gradient_accumulation_steps=3,use_ema=True,dit_partition_training_enabled=True,
            dit_partition_mode='fixed',dit_partition_fixed_count=2))
