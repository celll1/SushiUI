"""Fresh refiners preserve seeded inactive policy through host-gradient training."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.models.moss_image.optimizer_warmstart import apply,name,ATTR
from moss_image_native_io_training_test import compare_state


@pytest.fixture(scope='module',params=[(algorithm,kind) for algorithm in ('adamw','adafactor') for kind in ('plain','clean')])
def seed_source(request,tmp_path_factory):
    algorithm,kind=request.param;root=tmp_path_factory.mktemp('fresh-source-'+algorithm+'-'+kind)
    if kind=='plain':
        from moss_image_optimizer_warmstart_test import source
        path,seed=source(root,algorithm)
    else:
        from moss_image_clean_optimizer_warmstart_test import make_clean_seed
        source=make_clean_seed(root,'native',algorithm);path,seed=source['path'],source['seed']
    return dict(path=path,seed=seed,algorithm=algorithm,kind=kind)


def owner(source,folder,seed,mode,*,streamed=True,dtype='fp32',resume=None,partitioned=False,gas=3):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.model import _package_files
    blocks=min(3,_package_files(source['path'])[1]['num_layers']-1) if streamed else 0
    config=dict(seed=619,bundle_vae=True,optimizer=source['algorithm'],gradient_checkpointing=True,
        blocks_to_swap=blocks,block_swap_h2d_only=False,block_swap_ring_size=1,
        moss_optimizer_warmstart_path=str(seed),latent_refiner='attach',latent_refiner_width=6,
        latent_refiner_training_mode=mode,optimizer_weight_decay=.031,train_text_encoder=True,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',use_ema=True,ema_decay=.7,ema_update_every=1,
        multi_noise_timesteps=2,gradient_accumulation_steps=gas,dit_partition_training_enabled=partitioned,
        dit_partition_mode='fixed',dit_partition_fixed_count=2)
    return FullParameterTrainer(model_path=str(source['path']),output_dir=str(folder),device='cpu',
        blocks_to_swap=blocks,optimizer_weight_decay=.031,weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',
        mixed_precision=False,train_text_encoder=True,train_config=config,resume_from_checkpoint=resume)


def train(target,items,resume=None,total=6,gas=3):
    from moss_image_control_training_test import train as shared
    shared(target,items,resume,num_epochs=12,total_steps=total,save_every_n_steps=2,base_resolutions=[64],
        multi_noise_timesteps=2,gradient_accumulation_steps=gas,text_encoding_mode='onthefly_gpu',optimizer_type=target.config['optimizer'])


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_initial_active_parked_policy_and_fresh_branch(monkeypatch,tmp_path,seed_source,mode,dtype):
    from moss_image_frozen_swap_integration_test import cpu_setup
    cpu_setup(monkeypatch);target=owner(seed_source,tmp_path/'run',seed_source['seed'],mode,dtype=dtype)
    conductor=target.layer_offload_conductor;assert conductor.cpu_gradient_masters
    target.setup_optimizer(seed_source['algorithm'],'constant',6)
    weights=deepcopy(target.transformer.state_dict());rng=torch.get_rng_state().clone();scheduler=deepcopy(target.lr_scheduler.state_dict())
    apply(target);compare_state(weights,target.transformer.state_dict())
    assert torch.equal(rng,torch.get_rng_state()) and scheduler==target.lr_scheduler.state_dict()
    seed=torch.load(seed_source['seed'],map_location='cpu',weights_only=True);mapping=target._build_ema_param_name_map()
    for group in target.optimizer.param_groups:
        for p in group['params']:
            entry=seed['entries'].get(name(mapping[id(p)]));state=target.optimizer.state.get(p)
            if entry is None:assert not state
            else:
                for key,value in entry['state'].items():
                    if torch.is_tensor(value):assert torch.equal(state[key],value.to(state[key]))
                    else:assert state[key]==value
    parked=target._local_refiner_parked['entries']
    for label,record in parked.items():
        assert record['group']['weight_decay']==.031
        if record['state'] is not None:compare_state(record['state'],seed['entries'][name(label)]['state'])
    assert bool(parked)==(mode!='joint')
    assert getattr(target.transformer,ATTR)['new_refiner'] is True
    assert not target.transformer.latent_detail_refiner.out.weight.count_nonzero()
    conductor.cleanup();assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_fresh_host_training_resident_parity_and_seed_free_pending_resume(monkeypatch,tmp_path,seed_source,mode,partitioned):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_codec_partition_test import dataset
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);items=dataset(tmp_path/'data');seed=tmp_path/'seed.pt';shutil.copy2(seed_source['seed'],seed)
    resident=owner(seed_source,tmp_path/'resident'/'run',seed,mode,streamed=False,partitioned=partitioned);train(resident,items)
    actual=owner(seed_source,tmp_path/'streamed'/'run',seed,mode,partitioned=partitioned);conductor=actual.layer_offload_conductor
    initial=deepcopy(actual.transformer.state_dict());train(actual,items)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(actual,key).state_dict(),getattr(resident,key).state_dict())
    compare_state(actual.optimizer.state_dict()['state'],resident.optimizer.state_dict()['state']);compare_state(actual.ema_shadow,resident.ema_shadow)
    compare_state(actual._local_refiner_parked,resident._local_refiner_parked)
    for label,value in initial.items():
        branch=label.startswith('latent_detail_refiner.')
        if mode=='refiner_only' and not branch or mode=='base_only' and branch:
            assert torch.equal(value,actual.transformer.state_dict()[label]),label
    payload=torch.load(actual.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients']
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in actual.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink();restored=owner(seed_source,folder,seed,mode,resume='latest',partitioned=partitioned);restored_conductor=restored.layer_offload_conductor
    train(restored,items,'latest')
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(actual,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(actual.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state']);compare_state(actual.ema_shadow,restored.ema_shadow)
    compare_state(actual._local_refiner_parked,restored._local_refiner_parked)
    compare_state(actual.lr_scheduler.state_dict(),restored.lr_scheduler.state_dict())
    assert not conductor.engine.active and not restored_conductor.engine.active and not torch.cuda.is_initialized()


@pytest.mark.parametrize('previous',['refiner_only','base_only'])
def test_host_joint_reactivation_restores_parked_or_fresh_ages_and_policy(monkeypatch,tmp_path,seed_source,previous):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_codec_partition_test import dataset
    cpu_setup(monkeypatch);items=dataset(tmp_path/'data');seed=tmp_path/'seed.pt';shutil.copy2(seed_source['seed'],seed)
    initial=owner(seed_source,tmp_path/'initial'/'run',seed,previous,gas=1);train(initial,items,total=2,gas=1)
    parked=deepcopy(initial._local_refiner_parked['entries']);assert parked
    folder=tmp_path/'joint'/'run';folder.mkdir(parents=True)
    for file in initial.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink();target=owner(seed_source,folder,seed,'joint',resume='latest',gas=1)
    original=target.load_optimizer_state;seen=[];fresh=[]
    def inspect(step):
        result=original(step);mapping=target._build_ema_param_name_map()
        for group in target.optimizer.param_groups:
            for p in group['params']:
                record=parked.get(mapping[id(p)])
                if record:
                    assert group['weight_decay']==record['group']['weight_decay']
                    if record['state'] is None:
                        assert not target.optimizer.state.get(p);fresh.append(mapping[id(p)])
                    else:
                        compare_state(target.optimizer.state[p],record['state']);seen.append(mapping[id(p)])
        return result
    target.load_optimizer_state=inspect;train(target,items,'latest',total=3,gas=1)
    assert (seen or fresh) and not target._local_refiner_parked['entries']
    if previous=='base_only':
        ages=[int(target.optimizer.state[p]['step']) for p in target.transformer.latent_detail_refiner.parameters() if target.optimizer.state.get(p)]
        updates=target._optimizer_update_step-initial._optimizer_update_step
        assert updates==2 and fresh and ages and set(ages)=={updates}
    assert not torch.cuda.is_initialized()
