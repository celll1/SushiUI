"""Fresh refiner owners stay new while shared active/inactive moments survive."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.models.moss_image.optimizer_warmstart import apply,name,ATTR
from moss_image_clean_optimizer_warmstart_test import clean_seed
from moss_image_native_io_training_test import compare_state


def owner(source,folder,seed,algorithm,mode='joint',resume=None,dtype='fp32',extra=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(seed=479,bundle_vae=True,optimizer=algorithm,moss_optimizer_warmstart_path=str(seed),
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode=mode,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    config.update(extra or {})
    return FullParameterTrainer(model_path=str(source),output_dir=str(folder),device='cpu',weight_dtype=dtype,
        training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,train_config=config,resume_from_checkpoint=resume)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_fresh_refiner_initial_active_and_parked_moments(clean_seed,tmp_path,mode,dtype):
    target=owner(clean_seed['path'],tmp_path/'run',clean_seed['seed'],clean_seed['algorithm'],mode,dtype=dtype)
    target.setup_optimizer(clean_seed['algorithm'],'constant',6)
    before=deepcopy(target.transformer.state_dict());rng=torch.get_rng_state().clone()
    scheduler=deepcopy(target.lr_scheduler.state_dict());apply(target)
    assert torch.equal(rng,torch.get_rng_state()) and target.lr_scheduler.state_dict()==scheduler
    assert all(torch.equal(value,target.transformer.state_dict()[key]) for key,value in before.items())
    seed=torch.load(clean_seed['seed'],map_location='cpu',weights_only=True)
    receipt=getattr(target.transformer,ATTR);assert receipt['new_refiner'] is True
    mapping=target._build_ema_param_name_map();kept=0
    for group in target.optimizer.param_groups:
        for parameter in group['params']:
            label=name(mapping[id(parameter)]);entry=seed['entries'].get(label);actual=target.optimizer.state.get(parameter)
            if entry is None:assert not actual
            else:
                for key,value in entry['state'].items():
                    if torch.is_tensor(value):assert torch.equal(actual[key],value.to(actual[key]))
                    else:assert actual[key]==value
                kept+=1
    assert kept==receipt['kept_records']
    parked=getattr(target,'_local_refiner_parked',{}).get('entries',{})
    expected={key:value for key,value in seed['entries'].items() if key.startswith('transformer.')}
    if mode=='refiner_only':
        assert receipt['parked_records']==len(expected)>0 and receipt['kept_records']==0
        for label,entry in expected.items():compare_state(parked[label]['state'],entry['state'])
        for label,record in parked.items():
            if label not in expected:assert record['state'] is None
    else:assert receipt['parked_records']==0 and kept>0
    assert not target.transformer.latent_detail_refiner.out.weight.count_nonzero()


def train(target,data,resume=None,**extra):
    from moss_image_control_training_test import train as shared
    shared(target,data,resume,num_epochs=12,total_steps=6,save_every_n_steps=2,base_resolutions=[64],
        multi_noise_timesteps=2,gradient_accumulation_steps=3,optimizer_type=target.config['optimizer'],**extra)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
def test_fresh_refiner_ema_pending_resume_without_seed(clean_seed,tmp_path,mode):
    from moss_image_codec_partition_test import dataset
    from core.models.moss_image.loader import load_components
    copied=tmp_path/'seed.pt';shutil.copy2(clean_seed['seed'],copied)
    cfg=dict(use_ema=True,ema_decay=.7,ema_update_every=1)
    baseline=owner(clean_seed['path'],tmp_path/'baseline'/'run',copied,clean_seed['algorithm'],mode,extra=cfg)
    data=dataset(tmp_path/'data');train(baseline,data)
    folder=tmp_path/'resume'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    copied.unlink()
    restored=owner(clean_seed['path'],folder,copied,clean_seed['algorithm'],mode,resume='latest',extra=cfg)
    train(restored,data,'latest')
    compare_state(baseline.transformer.state_dict(),restored.transformer.state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    compare_state(baseline._local_refiner_parked,restored._local_refiner_parked)
    loaded=load_components(folder/'run_step_000006.safetensors',torch_dtype=torch.float32)
    assert loaded['provenance']['optimizer_warmstart']==getattr(restored.transformer,ATTR)
    assert loaded['transformer'].latent_detail_refiner.spec.prediction.kind=='x0'


def test_parked_base_moments_restore_on_joint_mode_change(clean_seed,tmp_path):
    from moss_image_codec_partition_test import dataset
    from moss_image_control_training_test import train as shared
    initial=owner(clean_seed['path'],tmp_path/'initial'/'run',clean_seed['seed'],clean_seed['algorithm'],'refiner_only')
    data=dataset(tmp_path/'data')
    args=dict(num_epochs=6,total_steps=2,save_every_n_steps=1,base_resolutions=[64],optimizer_type=clean_seed['algorithm'])
    shared(initial,data,**args)
    parked=deepcopy(initial._local_refiner_parked['entries'])
    folder=tmp_path/'joint'/'run';folder.mkdir(parents=True)
    for file in initial.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    target=owner(clean_seed['path'],folder,clean_seed['seed'],clean_seed['algorithm'],'joint',resume='latest')
    original=target.load_optimizer_state;seen=[]
    def load(step):
        result=original(step);mapping=target._build_ema_param_name_map()
        for group in target.optimizer.param_groups:
            for parameter in group['params']:
                label=mapping[id(parameter)];record=parked.get(label)
                if record and record['state'] is not None:
                    compare_state(target.optimizer.state[parameter],record['state']);seen.append(label)
        return result
    target.load_optimizer_state=load
    shared(target,data,'latest',**dict(args,total_steps=3))
    assert seen and not target._local_refiner_parked['entries']


@pytest.mark.parametrize('change',['output','grad','not_new','codec','inactive_weights'])
def test_fresh_exception_refuses_without_optimizer_or_parked_mutation(clean_seed,tmp_path,change):
    target=owner(clean_seed['path'],tmp_path/'run',clean_seed['seed'],clean_seed['algorithm'],'refiner_only')
    target.setup_optimizer(clean_seed['algorithm'],'constant',6)
    if change=='output':
        with torch.no_grad():target.transformer.latent_detail_refiner.out.bias.add_(1)
    elif change=='grad':next(target.transformer.latent_detail_refiner.parameters()).grad=torch.zeros_like(next(target.transformer.latent_detail_refiner.parameters()))
    elif change=='not_new':target.local_refiner_newly_attached=False
    elif change=='inactive_weights':
        with torch.no_grad():next(p for p in target.transformer.layers[0].parameters() if p.ndim==2).add_(.1)
    else:target.transformer.vae_latent_bridge.declaration['target_identity']='b'*64
    before=deepcopy(target.optimizer.state_dict());parked=deepcopy(getattr(target,'_local_refiner_parked',None))
    with pytest.raises(ValueError):apply(target)
    compare_state(before,target.optimizer.state_dict())
    assert getattr(target,'_local_refiner_parked',None)==parked


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('mode',['joint','refiner_only'])
def test_plain_seed_supports_fresh_refiner(tmp_path,algorithm,mode):
    from moss_image_optimizer_warmstart_test import source
    path,seed=source(tmp_path/'source',algorithm)
    test_fresh_refiner_initial_active_and_parked_moments(dict(path=path,seed=seed,algorithm=algorithm),tmp_path,mode,'fp32')


def test_equipped_refiner_is_not_a_new_attach(clean_seed,tmp_path):
    from moss_image_codec_partition_test import dataset
    from moss_image_control_training_test import train as shared
    initial=owner(clean_seed['path'],tmp_path/'initial',clean_seed['seed'],clean_seed['algorithm'],'refiner_only')
    shared(initial,dataset(tmp_path/'data'),total_steps=1,optimizer_type=clean_seed['algorithm'])
    path=initial.output_dir/'initial_step_000001.safetensors'
    inherited=owner(path,tmp_path/'inherited',clean_seed['seed'],clean_seed['algorithm'])
    assert not getattr(inherited,'local_refiner_newly_attached',False)
    inherited.setup_optimizer(clean_seed['algorithm'],'constant',6)
    with pytest.raises(ValueError,match='contract differs'):apply(inherited)


def test_failed_live_load_preserves_inactive_state(clean_seed,tmp_path,monkeypatch):
    target=owner(clean_seed['path'],tmp_path/'run',clean_seed['seed'],clean_seed['algorithm'],'refiner_only')
    target.setup_optimizer(clean_seed['algorithm'],'constant',6)
    before=deepcopy(target.optimizer.state_dict());parked=deepcopy(getattr(target,'_local_refiner_parked',None))
    original=target.optimizer.load_state_dict;calls=[]
    def load(value):
        calls.append(1);result=original(value)
        if len(calls)==1:raise RuntimeError('load-failure')
        return result
    monkeypatch.setattr(target.optimizer,'load_state_dict',load)
    with pytest.raises(RuntimeError,match='load-failure'):apply(target)
    compare_state(before,target.optimizer.state_dict())
    assert getattr(target,'_local_refiner_parked',None)==parked and not hasattr(target.transformer,ATTR)



def test_public_full_create_edit_keeps_fresh_refiner_and_seed(clean_seed,tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(clean_seed['path']),
        extra_training_options=dict(optimizer=clean_seed['algorithm'],moss_optimizer_warmstart_path=str(clean_seed['seed']),
            latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True))
