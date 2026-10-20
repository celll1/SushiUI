"""Topology/width plus refiner ownership transitions preserve trained parked moments."""
from copy import deepcopy
from functools import wraps
import shutil
import pytest
import torch
from moss_image_unet_partition_test import training_owner,data
from moss_image_structure_transition_test import spec_for,config
from core.training.local_refiner import PARKED_KEY

MODES=('joint','refiner_only','base_only')
COMMON=dict(optimizer='adamw',bundle_vae=True,use_ema=True,latent_refiner='attach',latent_refiner_width=6,latent_refiner_lr_factor=.37)


def train(owner,items,resume=None,total=6):
    from moss_image_control_training_test import train as run
    run(owner,items,resume,num_epochs=5,total_steps=total,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=2,text_encoding_mode=owner.config['text_encoding_mode'],base_resolutions=[64],optimizer_type=owner.config['optimizer'])


def copy_step(path,folder):
    folder.mkdir(parents=True)
    for file in path.parent.glob(path.stem+'*'):
        if file.is_file():shutil.copy2(file,folder/file.name)


@pytest.fixture(scope='module',params=[(False,'adamw'),(True,'adamw'),(False,'adafactor'),(True,'adafactor')],
    ids=['native-adamw','external-adamw','native-adafactor','external-adafactor'])
def sources(tmp_path_factory,request):
    from moss_image_frozen_caption_relora_test import source
    root=tmp_path_factory.mktemp('mode-sources');items=data(root)
    external,optimizer=request.param;recipe=dict(COMMON,optimizer=optimizer)
    if external:
        from moss_image_codec_partition_test import aligned_source
        base=aligned_source(root/'codec',existing=True,layout='hybrid')
    else:source(root,'hybrid');base=root/'base'
    original=training_owner(root,root/'joint'/'run','full',extra=recipe,model_path=base);train(original,items)
    paths={'joint':original.output_dir/'run_step_000002.safetensors'}
    for mode in MODES[1:]:
        folder=root/mode/'run';copy_step(paths['joint'],folder)
        owner=training_owner(root,folder,'full',resume='latest',extra=dict(recipe,latent_refiner_training_mode=mode),model_path=base)
        train(owner,items,'latest');paths[mode]=folder/'run_step_000004.safetensors'
    return root,base,items,paths,recipe


def source_records(file):
    from core.training.base_trainer import BaseTrainer
    payload=torch.load(file,map_location='cpu',weights_only=True);states,_=BaseTrainer._split_saved_optimizer_states(payload)
    rows={name:entry['state'] for name,entry in payload.get(PARKED_KEY,{}).get('entries',{}).items()}
    for state in states:
        for paths,group in zip(state['_sushi_param_names'],state['param_groups']):
            for name,number in zip(paths,group['params']):
                assert name not in rows;rows[name]=state['state'].get(number)
    return rows


@pytest.mark.parametrize('width',[4,8])
@pytest.mark.parametrize('previous,current',[(a,b) for a in MODES for b in MODES if a!=b])
def test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay(tmp_path,monkeypatch,sources,previous,current,width,*,damage=None):
    from core.models.moss_image.model import load_transformer
    root,base,items,paths,recipe=sources;path=paths[previous];step=int(path.stem[-6:]);end=step+4
    folder=tmp_path/'changed'/'run';copy_step(path,folder)
    if damage:
        file=folder/f'run_step_{step:06d}_optimizer.pt';payload=torch.load(file,map_location='cpu',weights_only=True)
        entries=payload[PARKED_KEY]['entries'];name='transformer.video_embedder.weight'
        if damage=='missing':entries.pop(name)
        elif damage=='shape':entries[name]['shape']=[1]
        elif damage=='moments':
            state=entries[name]['state'];key='exp_avg_sq_row' if 'exp_avg_sq_row' in state else 'exp_avg_sq';state[key]=torch.ones(7)
        elif damage=='class':entries[name]['optimizer_class']='Lion'
        elif damage.startswith('group:'):
            key=damage.split(':',1)[1]
            if key=='missing_decay':entries[name]['group'].pop('decay_rate')
            elif key=='foreign_implementation':entries[name]['group']['beta2_decay']=-.8
            else:
                value=entries[name]['group'][key]
                entries[name]['group'][key]=not value if isinstance(value,bool) else .5
        elif damage=='factor_missing_col':entries[name]['state'].pop('exp_avg_sq_col')
        elif damage=='refiner_missing_col':
            state=next(row for row in payload['state'].values() if 'exp_avg_sq_col' in row);state.pop('exp_avg_sq_col')
        else:entries[name]['group']['eps']=(.1,.9) if recipe['optimizer']=='adafactor' else .5
        torch.save(payload,file)
    old=load_transformer(path,dtype=torch.float32)
    external=getattr(old,'vae_latent_bridge',None) is not None
    target=spec_for(old,hybrid=True,parent=False) if external else None
    options={**recipe,**config('preserve_nd' if external else 'target_native',target),
        'latent_refiner_width':width,'latent_refiner_training_mode':current,
        'latent_refiner_resize_policy':'truncate' if width<6 else 'preserve'}
    owner=training_owner(root,folder,'full',resume='latest',extra=options,model_path=base)
    records=source_records(folder/f'run_step_{step:06d}_optimizer.pt');observed=[];rates=[];reset=[]
    load=owner.load_optimizer_state
    def inspect(position):
        expected=[g['lr'] for g in owner.optimizer.param_groups]
        result=load(position);assert result
        parked_count=owner.transformer._dit_structure_transition['optimizer']['parked_source_records']
        assert (parked_count>0)==(current!='joint')
        active={id(p) for g in owner.optimizer.param_groups for p in g['params']}
        fresh=owner.transformer._dit_structure_transition['fresh_parameters']
        for name,p in owner.transformer.named_parameters():
            full='transformer.'+name
            actual=owner.optimizer.state.get(p) if id(p) in active else owner._local_refiner_parked.get('entries',{}).get(full,{}).get('state')
            if name.startswith('latent_detail_refiner.'):
                assert not actual;reset.append(full);continue
            prior=records.get(full)
            if prior is None or any(name==key for key in fresh):continue
            assert actual is not None,full
            for key,value in prior.items():
                if torch.is_tensor(value):torch.testing.assert_close(actual[key],value,rtol=0,atol=0,msg=full)
                else:assert actual[key]==value
            observed.append(full)
        native=owner.optimizer.step
        @wraps(native)
        def update(*args,**kwargs):
            assert [g['lr'] for g in owner.optimizer.param_groups]==expected
            rates.append(True);return native(*args,**kwargs)
        owner.optimizer.step=update
        return result
    monkeypatch.setattr(owner,'load_optimizer_state',inspect)
    frozen={name:p.detach().clone() for name,p in owner.transformer.named_parameters() if not p.requires_grad}
    if damage:
        baseline=deepcopy(owner.transformer.state_dict())
        try:train(owner,items,'latest',end)
        finally:
            for name,value in baseline.items():assert torch.equal(value,owner.transformer.state_dict()[name]),name
            assert not owner.optimizer.state
    else:train(owner,items,'latest',end)
    assert observed and rates and reset
    for name,value in frozen.items():assert torch.equal(value,owner.transformer.get_parameter(name)),name
    out=tmp_path/'ordinary'/'run';copy_step(folder/f'run_step_{end-2:06d}.safetensors',out)
    ordinary=training_owner(root,out,'full',resume='latest',model_path=base,
        extra=dict(recipe,latent_refiner='inherit',latent_refiner_width=0,latent_refiner_training_mode=current,dit_rewiring_mode='inherit',
            latent_refiner_resize_policy='truncate' if width<6 else 'preserve'))
    train(ordinary,items,'latest',end)
    for name,value in owner.transformer.state_dict().items():torch.testing.assert_close(value,ordinary.transformer.state_dict()[name],rtol=1e-6,atol=1e-6,msg=name)
    for name,value in owner.ema_shadow.items():torch.testing.assert_close(value,ordinary.ema_shadow[name],rtol=1e-6,atol=1e-6,msg=name)
    assert owner._ema_step_counter==ordinary._ema_step_counter and not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['missing','shape','moments','class','policy'])
def test_mode_transition_refuses_incomplete_or_invalid_parked_source(tmp_path,monkeypatch,sources,damage):
    with pytest.raises((ValueError,RuntimeError)):
        test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay(tmp_path,monkeypatch,sources,'refiner_only','joint',4,damage=damage)


@pytest.mark.parametrize('previous,current',[('joint','refiner_only'),('refiner_only','joint')])
@pytest.mark.parametrize('width',[4,8])
def test_public_api_mode_width_topology_create_edit_yaml(tmp_path,monkeypatch,sources,previous,current,width):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public
    from moss_image_partition_global_test import OPTIONS
    source=sources[3][previous]
    settings=config('target_native',None,latent_refiner='inherit',latent_refiner_width=width,latent_refiner_resize_policy='truncate' if width<6 else 'preserve',optimizer=sources[4]['optimizer'],
        latent_refiner_training_mode=current,latent_refiner_lr_factor=.37,bundle_vae=True)
    public(tmp_path,monkeypatch,'full_finetune',model_path_override=str(source),
        extra_training_options=dict(OPTIONS,**{key:value for key,value in settings.items() if key!='training_method'}))


@pytest.mark.parametrize('previous,current',[('joint','refiner_only'),('refiner_only','joint')])
def test_sf_mode_change_stays_explicitly_refused(tmp_path,monkeypatch,previous,current):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_depth_schedule_free_test import cpu_factory
    cpu_factory(monkeypatch);source(tmp_path,'hybrid');items=data(tmp_path)
    common=dict(COMMON,use_ema=False,optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True,latent_refiner_training_mode=previous)
    owner=training_owner(tmp_path,tmp_path/'before'/'run','full',extra=common,optimizer_options=dict(optimizer_schedule_free=True))
    from moss_image_control_training_test import train as run
    args=dict(num_epochs=5,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=2,
        text_encoding_mode='swap_onthefly',base_resolutions=[64],optimizer_type='adamw8bit_ringbuffer')
    run(owner,items,**args)
    folder=tmp_path/'changed'/'run';copy_step(owner.output_dir/'run_step_000002.safetensors',folder)
    options={**common,**config('target_native',None), 'latent_refiner_width':8,'latent_refiner_training_mode':current}
    changed=training_owner(tmp_path,folder,'full',resume='latest',extra=options,optimizer_options=dict(optimizer_schedule_free=True))
    weights=deepcopy(changed.transformer.state_dict())
    with pytest.raises(ValueError,match='ownership mode'):run(changed,items,'latest',**args)
    for name,value in weights.items():assert torch.equal(value,changed.transformer.state_dict()[name])


@pytest.mark.parametrize('sources',[(False,'adafactor'),(True,'adafactor')],indirect=True,ids=['native','external'])
@pytest.mark.parametrize('field',['beta1','clip_threshold','decay_rate','scale_parameter','relative_step','warmup_init','missing_decay','foreign_implementation'])
def test_adafactor_dynamics_change_refuses_before_restore(tmp_path,monkeypatch,sources,field):
    with pytest.raises(ValueError,match='optimizer group setting'):
        test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay(tmp_path,monkeypatch,sources,
            'refiner_only','joint',4,damage='group:'+field)


@pytest.mark.parametrize('sources',[(False,'adafactor'),(True,'adafactor')],indirect=True,ids=['native','external'])
@pytest.mark.parametrize('damage',['factor_missing_col','refiner_missing_col'])
def test_incomplete_adafactor_moments_refuse_before_reset(tmp_path,monkeypatch,sources,damage):
    with pytest.raises(ValueError,match='moments'):
        test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay(tmp_path,monkeypatch,sources,
            'refiner_only','joint',4,damage=damage)
