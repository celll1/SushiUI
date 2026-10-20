"""Combined topology/refiner-width state migration and ordinary Full replay."""
import pytest
import torch
from moss_image_structure_transition_test import save_copy,saved_slots,spec_for,config
from moss_image_unet_partition_test import training_owner,train,data


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('target',['flat','parent'])
@pytest.mark.parametrize('width',[4,8])
def test_combined_refiner_width_topology_keeps_body_state_and_replays(tmp_path,monkeypatch,aligned,target,width,*,schedule_free=False,mode="joint",damage=None):
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image.model import load_transformer
    if aligned:
        from moss_image_codec_partition_test import aligned_source
        path=aligned_source(tmp_path/'codec',existing=True,layout='hybrid')
    else:source(tmp_path,'hybrid');path=tmp_path/'base'
    extra={};constructor={}
    if schedule_free:
        from moss_image_depth_schedule_free_test import cpu_factory
        cpu_factory(monkeypatch);extra=dict(optimizer_type='adamw8bit_ringbuffer');constructor=dict(optimizer_schedule_free=True)
    common=dict(bundle_vae=True,use_ema=not schedule_free,latent_refiner='attach',latent_refiner_width=6)
    if schedule_free:common.update(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True)
    if mode=='base_only':
        seed_owner=training_owner(tmp_path,tmp_path/'equipped'/'run','full',model_path=path,extra=common,optimizer_options=constructor)
        train(seed_owner,data(tmp_path),**extra);path=seed_owner.output_dir/'run_step_000002.safetensors'
    common['latent_refiner_training_mode']=mode
    items=data(tmp_path);before=training_owner(tmp_path,tmp_path/'source'/'run','full',model_path=path,extra=common,optimizer_options=constructor);train(before,items,**extra)
    folder=tmp_path/'changed'/'run';save_copy(before,folder,2)
    if damage=='moments':
        file=folder/'run_step_000002_optimizer.pt';payload=torch.load(file,map_location='cpu',weights_only=True)
        key=next(number for names,group in zip(payload['_sushi_param_names'],payload['param_groups']) for name,number in zip(names,group['params']) if name.endswith('latent_detail_refiner.context_norm.weight'))
        payload['state'][key]['exp_avg']=payload['state'][key]['exp_avg_sq']=torch.ones(7);torch.save(payload,file)
    elif damage=='ema':
        file=folder/'run_step_000002_ema_state.pt';payload=torch.load(file,map_location='cpu',weights_only=True)
        payload['shadow'].pop('transformer.latent_detail_refiner.out.weight');torch.save(payload,file)
    elif damage=='pending':
        import json
        file=folder/'run_step_000002_state.json';payload=json.loads(file.read_text());payload['occurrence_gradients']={'pending':True};file.write_text(json.dumps(payload))
    checkpoint=folder/'run_step_000002.safetensors';original=load_transformer(checkpoint,dtype=torch.float32)
    topology=None if target=='flat' else spec_for(original,hybrid=True,parent=not aligned)
    options={**common,**config('target_native' if target=='flat' else 'preserve_nd',topology),
        'latent_refiner_width':width,'latent_refiner_resize_policy':'truncate' if width<6 else 'preserve'}
    changed=training_owner(tmp_path,folder,'full',model_path=path,extra=options,resume='latest',optimizer_options=constructor)
    branch=changed.transformer.latent_detail_refiner;keep=min(width,6)
    assert branch.spec.width==width
    torch.testing.assert_close(branch.out.weight[:,:keep],original.latent_detail_refiner.out.weight[:,:keep],rtol=0,atol=0)
    retained=changed.transformer._dit_structure_transition['moss_refiner']
    assert retained['source_manifest']['entries'][0]['spec']['width']==6
    assert retained['topology_manifest']['entries'][0]['spec']['width']==6
    assert retained['target_manifest']==changed.transformer.local_refiner_manifest
    sf_oracles=[]
    slots=saved_slots(folder);load=changed.load_optimizer_state;observed=[];reset_checked=[]
    def inspect(step):
        result=load(step);assert result
        names=changed._build_ema_param_name_map();fresh=changed.transformer._dit_structure_transition['fresh_parameters']
        for p,row in changed.optimizer.state.items():
            name=names[id(p)]
            if 'latent_detail_refiner.' in name:assert not row;continue
            old=slots.get(name)
            if old is None or any(name.endswith('.'+n) for n in fresh):continue
            for key,value in old.items():
                if isinstance(value,torch.Tensor):torch.testing.assert_close(row[key],value,rtol=0,atol=0)
                else:assert row[key]==value
            observed.append(name)
        for name,p in changed.transformer.latent_detail_refiner.named_parameters():
            full='transformer.latent_detail_refiner.'+name
            if mode=='base_only':assert changed._local_refiner_parked['entries'][full]['state'] is None
            else:assert not changed.optimizer.state.get(p)
        reset_checked.append(True)
        if schedule_free:
            from moss_image_compact_sf_transition_test import update_oracle
            from core.models.moss_image.schedule_free import GROUP_STATE
            saved=torch.load(folder/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
            assert changed.optimizer.k==saved['k'] and changed.optimizer.step_count==saved['step_count']
            assert [g[GROUP_STATE] for g in changed.optimizer.param_groups]==[g[GROUP_STATE] for g in saved['param_groups']]
            sf_oracles.append(update_oracle(changed.optimizer))
        return result
    monkeypatch.setattr(changed,'load_optimizer_state',inspect)
    checked=[]
    if not schedule_free:
        shadow=torch.load(folder/'run_step_000002_ema_state.pt',map_location='cpu',weights_only=True)['shadow']
        ema=changed.load_ema_state;checked=[]
        def restore(step):
            result=ema(step);assert result
            for suffix in ('context_norm.weight','out.bias'):
                name='transformer.latent_detail_refiner.'+suffix
                torch.testing.assert_close(changed.ema_shadow[name],shadow[name],rtol=0,atol=0)
            name='transformer.latent_detail_refiner.out.weight'
            torch.testing.assert_close(changed.ema_shadow[name][:,:keep],shadow[name][:,:keep],rtol=0,atol=0)
            checked.append(True);return result
        monkeypatch.setattr(changed,'load_ema_state',restore)
    train(changed,items,'latest',**extra);assert (observed or mode=='refiner_only') and reset_checked and (sf_oracles if schedule_free else checked)
    restored=load_transformer(folder/'run_step_000006.safetensors',dtype=torch.float32)
    x=torch.randn(1,12 if aligned else 8,2,4);times=torch.tensor([400.]);text=torch.randn(1,5,256)
    with torch.no_grad():torch.testing.assert_close(restored(x,times,text).sample,changed.transformer(x,times,text).sample,rtol=2e-6,atol=2e-6)
    destination=tmp_path/'ordinary'/'run';save_copy(changed,destination,4)
    ordinary=training_owner(tmp_path,destination,'full',model_path=path,resume='latest',extra=dict(common,latent_refiner='inherit',latent_refiner_width=0),optimizer_options=constructor)
    train(ordinary,items,'latest',**extra)
    for name,value in changed.transformer.state_dict().items():torch.testing.assert_close(value,ordinary.transformer.state_dict()[name],rtol=1e-6,atol=1e-6)
    if schedule_free:
        from core.models.moss_image.schedule_free import GROUP_STATE
        assert changed.optimizer.k==ordinary.optimizer.k
        assert [g[GROUP_STATE] for g in changed.optimizer.param_groups]==[g[GROUP_STATE] for g in ordinary.optimizer.param_groups]
        assert sf_oracles and len(sf_oracles[0])==2
    else:
        for name,value in changed.ema_shadow.items():torch.testing.assert_close(value,ordinary.ema_shadow[name],rtol=1e-6,atol=1e-6)
        assert changed._ema_step_counter==ordinary._ema_step_counter
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('width',[4,8])
def test_schedule_free_combined_width_preserves_average_and_next_update(tmp_path,monkeypatch,aligned,width):
    test_combined_refiner_width_topology_keeps_body_state_and_replays(tmp_path,monkeypatch,aligned,'parent',width,schedule_free=True)


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['refiner_only','base_only'])
def test_combined_width_keeps_mode_ownership_and_parked_state(tmp_path,monkeypatch,aligned,mode):
    test_combined_refiner_width_topology_keeps_body_state_and_replays(tmp_path,monkeypatch,aligned,'parent',8,mode=mode)


@pytest.mark.parametrize('damage,pattern',[('moments','source moments'),('ema','EMA reset'),('pending','boundary')])
def test_combined_width_refuses_invalid_source_or_partial_boundary(tmp_path,monkeypatch,damage,pattern):
    with pytest.raises((ValueError,RuntimeError),match=pattern):
        test_combined_refiner_width_topology_keeps_body_state_and_replays(tmp_path,monkeypatch,False,'flat',8,damage=damage)


@pytest.fixture(scope='module',params=[False,True],ids=['native','external'])
def source_checkpoint(tmp_path_factory,request):
    from moss_image_frozen_caption_relora_test import source
    root=tmp_path_factory.mktemp('combined-api');path=root/'base'
    if request.param:
        from moss_image_codec_partition_test import aligned_source
        path=aligned_source(root/'codec',existing=True,layout='hybrid')
    else:source(root,'hybrid')
    owner=training_owner(root,root/'source'/'run','full',model_path=path,extra=dict(bundle_vae=True,use_ema=True,latent_refiner='attach',latent_refiner_width=6))
    train(owner,data(root));return owner.output_dir/'run_step_000002.safetensors'


@pytest.mark.parametrize('width',[4,8])
def test_public_api_combined_refiner_width_create_edit_yaml(tmp_path,monkeypatch,source_checkpoint,width):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public
    from moss_image_partition_global_test import OPTIONS
    settings=config('target_native',None,latent_refiner='inherit',latent_refiner_width=width,
        latent_refiner_resize_policy='truncate' if width<6 else 'preserve',bundle_vae=True)
    public(tmp_path,monkeypatch,'full_finetune',model_path_override=str(source_checkpoint),
        extra_training_options=dict(OPTIONS,**{key:value for key,value in settings.items() if key!='training_method'}))


@pytest.mark.parametrize('damage',[None,'owner','merge','count','duplicate','counter','policy'])
def test_ordinary_sf_reorders_only_bijective_same_owner_groups(monkeypatch,damage):
    from copy import deepcopy
    from types import SimpleNamespace
    from core.models.moss_image import schedule_free as sf
    from core.models.moss_image.depth_resume import prepare_runtime
    from moss_image_schedule_free_test import optimizer,same
    parameters=[torch.nn.Parameter(torch.arange(4,dtype=torch.float32)+index) for index in range(4)]
    opt=optimizer(monkeypatch,[dict(params=parameters[:2],lr=.01),dict(params=parameters[2:],lr=.02)])
    names={id(p):'transformer.body'+str(index) for index,p in enumerate(parameters)}
    trainer=SimpleNamespace(transformer=torch.nn.Module(),optimizer=opt,config=dict(optimizer_schedule_free=True),
        _resume_optimizer_update_step=1,_build_ema_param_name_map=lambda:names)
    sf.initialize(trainer)
    for p in parameters:p.grad=torch.ones_like(p)
    opt.step();payload=opt.state_dict();payload['_sushi_opt_class']=type(opt).__name__
    current=[[names[id(p)] for p in group['params']] for group in opt.param_groups]
    payload['_sushi_param_names']=deepcopy(current)
    expected={name:deepcopy(payload['state'][number]) for paths,group in zip(current,payload['param_groups']) for name,number in zip(paths,group['params'])}
    clocks=[deepcopy(group[sf.GROUP_STATE]) for group in payload['param_groups']]
    payload['param_groups'].reverse();payload['_sushi_param_names'].reverse()
    for paths,group in zip(payload['_sushi_param_names'],payload['param_groups']):paths.reverse();group['params'].reverse()
    if damage=='owner':payload['_sushi_param_names'][0][0]='unknown'
    elif damage=='merge':
        payload['_sushi_param_names'][1].append(payload['_sushi_param_names'][0].pop())
        payload['param_groups'][1]['params'].append(payload['param_groups'][0]['params'].pop())
    elif damage=='count':payload['param_groups'].append(dict(payload['param_groups'][0],params=[]));payload['_sushi_param_names'].append([])
    elif damage=='duplicate':payload['_sushi_param_names'][0][1]=payload['_sushi_param_names'][0][0]
    elif damage=='counter':payload['k']+=1
    elif damage=='policy':payload['param_groups'][0]['betas']=(.1,.9)
    runtime=dict(recipe=dict(schedule_free=sf.recipe(trainer)))
    if damage is not None:
        with pytest.raises(ValueError):prepare_runtime(trainer,runtime,payload);sf.validate_payload(trainer,payload)
        return
    prepare_runtime(trainer,runtime,payload);sf.validate_payload(trainer,payload)
    assert payload['_sushi_param_names']==current
    assert [group[sf.GROUP_STATE] for group in payload['param_groups']]==clocks
    for paths,group in zip(current,payload['param_groups']):
        for name,number in zip(paths,group['params']):same(payload['state'][number],expected[name])
