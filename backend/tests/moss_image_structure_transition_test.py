"""MOSS hidden-topology conversion keeps codec/body/optimizer/RNG contracts."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import native_config,configure_training_topology
from core.rewiring.spec import build_spec,OPERATORS
from core.models.components.parent_grid import ParentGrid
from core.rewiring.transition import convert,branch_name
from moss_image_native_test import CONFIG


def config(policy='target_native',spec=None,**extra):
    return dict(training_method='full_finetune',dit_structure_transition=True,vae_swap_token_policy=policy,
        dit_rewiring_mode='configure',dit_rewiring_spec=spec,**extra)


def spec_for(model,*,hybrid=False,parent=False):
    spec=build_spec('moss_image',[dict(name='main',block_count=4)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**{**OPERATORS,'down':'avg_pool','up':'nearest'})],native_config(model),
        **(dict(parent_grid=ParentGrid(16,32).declaration()) if parent else {}))
    if hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(spec,{'main':model.config.dim})
    return spec


def tiny(aligned=False,dtype=torch.float32):
    if aligned:
        from moss_image_codec_boundary_test import equipped
        value=equipped()
        configure_training_topology(value,config(),resuming=True)
    else:value=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    value.to(dtype=dtype).eval()
    return value


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_parent_unet_flat_roundtrip_preserves_body_codec_and_predictions(aligned,hybrid,dtype):
    torch.manual_seed(43);value=tiny(aligned,dtype)
    states=torch.randn(2,8,4,6);times=torch.tensor([200.,700.]);text=torch.randn(2,5,16,dtype=dtype)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    with torch.no_grad():expected=value(states,times,text,mask).sample
    shared={name:p for name,p in value.named_parameters() if not branch_name(name)}
    original=deepcopy(value.state_dict());spec=spec_for(value,hybrid=hybrid,parent=not aligned)
    configure_training_topology(value,config('preserve_nd',spec),resuming=True)
    assert value._residual_unet_spec.get('parent_grid')
    assert all(dict(value.named_parameters())[name] is p for name,p in shared.items())
    with torch.no_grad():actual=value(states,times,text,mask).sample
    torch.testing.assert_close(actual,expected,atol=.05 if dtype==torch.bfloat16 else 3e-5,rtol=.05 if dtype==torch.bfloat16 else 3e-5)
    if aligned:assert value.vae_latent_bridge.declaration['source_token_stride']==16
    configure_training_topology(value,config(),resuming=True)
    assert getattr(value,'_residual_unet_spec',None) is None and not hasattr(value,'parent_token_io')
    assert all(dict(value.named_parameters())[name] is p for name,p in shared.items())
    with torch.no_grad():torch.testing.assert_close(value(states,times,text,mask).sample,expected,atol=0,rtol=0)
    for key,tensor in original.items():
        if key.endswith('noise_alignment.identity'):continue
        assert torch.equal(value.state_dict()[key],tensor)


@pytest.mark.parametrize('aligned',[False,True])
def test_header_only_transition_does_not_mutate_model_rng_or_config(aligned):
    value=tiny(aligned);spec=spec_for(value,hybrid=True,parent=not aligned);options=config('preserve_nd',spec)
    before=deepcopy(value.state_dict());original=deepcopy(options);rng=torch.get_rng_state()
    result=configure_training_topology(value,options,resuming=True,install=False)
    assert result['method']=='hybrid_unet_ssdit'
    assert options==original and torch.equal(torch.get_rng_state(),rng)
    for key,tensor in before.items():assert torch.equal(value.state_dict()[key],tensor)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_transition_refuses_nonfull_before_weight_loading(tmp_path,monkeypatch,method):
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image import loader
    monkeypatch.setattr(loader,'load_components',lambda *a,**kw:pytest.fail('Non-Full transition reached weights'))
    with pytest.raises(ValueError,match='full-parameter'):
        preflight_training(config(base_model_path=str(tmp_path/'missing')),method=method)


def test_flatten_partition_header_skips_default_preset(tmp_path):
    from moss_image_training_public_test import package
    from moss_image_partition_global_test import OPTIONS
    from core.models.moss_image.training_options import preflight_training
    package(tmp_path)
    preflight_training(dict(OPTIONS,**config(),base_model_path=str(tmp_path/'base')),method='full_finetune')


def save_copy(source,folder,step):
    import shutil
    folder.mkdir(parents=True,exist_ok=True)
    for path in source.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(path,folder/path.name)


def saved_slots(folder,step=2):
    from core.training.base_trainer import BaseTrainer
    path=next(folder.glob(f'*step_{step:06d}*optimizer*.pt'))
    payload=torch.load(path,map_location='cpu',weights_only=False)
    states,_=BaseTrainer._split_saved_optimizer_states(payload);result={}
    for state in states:
        for names,group in zip(state['_sushi_param_names'],state['param_groups']):
            for name,key in zip(names,group['params']):result[name]=state['state'].get(key)
    return result


def check_restored_slots(trainer,slots):
    original=trainer.load_optimizer_state;observed=[]
    def load(step):
        result=original(step);assert result
        receipt=trainer.transformer._dit_structure_transition
        mapping=trainer._build_ema_param_name_map()
        for group in trainer.optimizer.param_groups:
            for parameter in group['params']:
                name=mapping[id(parameter)];saved=slots.get(name)
                fresh=any(name==key or name.endswith('.'+key) for key in receipt['fresh_parameters'])
                live=trainer.optimizer.state.get(parameter,{})
                if saved is not None and not fresh:
                    for key,value in saved.items():
                        if torch.is_tensor(value):torch.testing.assert_close(live[key],value,atol=0,rtol=0,msg=name)
                        else:assert live[key]==value
                    observed.append(name)
                elif fresh:assert not live or not live.get('step',0)
        return result
    trainer.load_optimizer_state=load
    return observed


@pytest.mark.parametrize('profile',['native','residual','gated','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('target',['flat','parent_hybrid'])
def test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,profile,target,*,aligned=False,ema=False,text=False,extra=None):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,train,data
    from core.models.moss_image.loader import load_components
    from safetensors import safe_open
    model_path=None
    if aligned:
        from moss_image_codec_partition_test import aligned_source
        model_path=aligned_source(tmp_path/'codec_source',existing=True,layout='hybrid' if profile=='hybrid' else 'residual')
    else:source(tmp_path,profile)
    common=dict(bundle_vae=True,use_ema=ema)
    common.update(extra or {})
    items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',model_path=model_path,extra=common,text=text);train(baseline,items)
    folder=tmp_path/'converted'/'run';save_copy(baseline,folder,2)
    from core.models.moss_image.model import load_transformer
    selected=load_transformer(folder/f'{baseline.run_name}_step_000002.safetensors',dtype=torch.float32)
    target_spec=None if target=='flat' else spec_for(selected,hybrid=True,parent=True)
    options=config('target_native' if target=='flat' else 'preserve_nd',target_spec)
    changed=training_owner(tmp_path,folder,'full',resume='latest',extra={**common,**options},model_path=model_path,text=text)
    if aligned:
        for key,value in selected.vae_latent_bridge.state_dict().items():
            if key=='identity':
                import hashlib,json
                pair=changed.transformer.vae_latent_bridge
                digest=hashlib.sha256(json.dumps(pair.declaration,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).digest()
                assert pair.identity.tolist()==list(digest)
            elif key!='noise_alignment.identity':
                assert torch.equal(value,changed.transformer.vae_latent_bridge.state_dict()[key])
        assert changed.transformer.vae_latent_bridge.declaration['new_scale']==16
        assert changed.transformer.vae_latent_bridge.declaration['source_token_stride']==16
    observed=check_restored_slots(changed,saved_slots(folder));train(changed,items,'latest')
    assert observed and changed._optimizer_update_step==baseline._optimizer_update_step
    receipt=changed.transformer._dit_structure_transition
    assert receipt['target']==getattr(changed.transformer,'_residual_unet_spec',None)
    path=changed.output_dir/f'{changed.run_name}_step_000006.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:assert 'sushi.dit_structure_transition' in handle.metadata()
    loaded=load_components(path,torch_dtype=torch.float32)['transformer'].eval();changed.transformer.eval()
    from core.models.moss_image.vae_alignment import latent_geometry
    channels,stride=latent_geometry(loaded)
    for key,value in changed.transformer.state_dict().items():assert torch.equal(value,loaded.state_dict()[key])
    x=torch.randn(1,channels,128//stride,128//stride);times=torch.tensor([400.]);embeddings=torch.randn(1,5,256)
    with torch.no_grad():torch.testing.assert_close(loaded(x,times,embeddings).sample,changed.transformer(x,times,embeddings).sample,atol=2e-6,rtol=2e-6)
    folder=tmp_path/'ordinary'/'run';save_copy(changed,folder,4)
    ordinary=training_owner(tmp_path,folder,'full',resume='latest',extra=common,model_path=model_path,text=text);train(ordinary,items,'latest')
    assert not hasattr(ordinary.transformer,'_dit_structure_transition')
    for key,value in changed.transformer.state_dict().items():torch.testing.assert_close(value,ordinary.transformer.state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    def moments(owner):
        names=owner._build_ema_param_name_map()
        return {names[id(parameter)]:state for parameter,state in owner.optimizer.state.items()}
    before=moments(changed);after=moments(ordinary);assert before.keys()==after.keys()
    for slot,state in before.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,after[slot][key],atol=1e-6,rtol=1e-6,msg=slot+'.'+key)
            else:assert value==after[slot][key]

    if ema:
        assert ordinary._ema_step_counter==changed._ema_step_counter
        assert ordinary.ema_shadow.keys()==changed.ema_shadow.keys()
        for key,value in changed.ema_shadow.items():torch.testing.assert_close(value,ordinary.ema_shadow[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('target',['flat','parent_hybrid'])
@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_actual_codec_transition_keeps_native_diffusion_and_moments(tmp_path,profile,target):
    test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,profile,target,aligned=True)


@pytest.mark.parametrize('aligned',[False,True])
def test_transition_preserves_ema_timeline_and_normal_continuation(tmp_path,aligned):
    test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,'hybrid','flat',aligned=aligned,ema=True)


@pytest.mark.parametrize('aligned',[False,True])
def test_transition_keeps_live_qwen_ownership_and_continuation(tmp_path,aligned):
    test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,'residual','parent_hybrid',aligned=aligned,text=True)


@pytest.mark.parametrize('mutation',['missing_optimizer','missing_names','wrong_algorithm','runtime_gradients','recipe'])
def test_transition_refuses_lost_state_or_nonstructural_changes(tmp_path,mutation):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,train,data
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'residual');items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full');train(baseline,items)
    folder=tmp_path/'converted'/'run';save_copy(baseline,folder,2)
    path=next(folder.glob('*step_000002*optimizer*.pt'))
    if mutation=='missing_optimizer':path.unlink()
    else:
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if mutation=='missing_names':payload.pop('_sushi_param_names')
        elif mutation=='wrong_algorithm':payload['_sushi_opt_class']='Lion'
        elif mutation=='runtime_gradients':payload[RUNTIME_KEY]['gradients']={'transformer.video_embedder.weight':torch.zeros_like(baseline.transformer.video_embedder.weight)}
        else:payload[RUNTIME_KEY]['recipe']['full_kv_query_chunks']={'format':'bad'}
        torch.save(payload,path)
    changed=training_owner(tmp_path,folder,'full',resume='latest',extra=config())
    before=deepcopy(changed.transformer.state_dict())
    with pytest.raises((ValueError,RuntimeError)):train(changed,items,'latest')
    for key,value in before.items():assert torch.equal(value,changed.transformer.state_dict()[key])


def test_transition_rejects_partial_gas_checkpoint(tmp_path):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    source(tmp_path,'native');items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full')
    train(baseline,items,total_steps=4,save_every_n_steps=1,num_epochs=3,base_resolutions=[64],gradient_accumulation_steps=2,multi_noise_timesteps=1)
    folder=tmp_path/'converted'/'run';save_copy(baseline,folder,1)
    assert list(folder.glob('*step_000001_state.json'))
    changed=training_owner(tmp_path,folder,'full',resume='latest',extra=config())
    before=deepcopy(changed.transformer.state_dict())
    with pytest.raises(ValueError,match='optimizer boundary'):train(changed,items,'latest',total_steps=4,gradient_accumulation_steps=2,multi_noise_timesteps=1,base_resolutions=[64])
    for key,value in before.items():assert torch.equal(value,changed.transformer.state_dict()[key])


@pytest.mark.parametrize('aligned',[False,True])
def test_transition_preserves_repa_projector_and_source_sidecar_contract(tmp_path,monkeypatch,aligned):
    from moss_image_repa_test import stub_teacher,OPTIONS
    stub_teacher(monkeypatch)
    test_actual_native_transition_keeps_moments_and_resumes_normally(tmp_path,'residual','parent_hybrid',aligned=aligned,extra=dict(OPTIONS,repa_align_depth=2))


def test_transition_empty_named_optimizer_retains_valid_unused_ownership():
    from core.training.base_trainer import BaseTrainer
    from core.rewiring.transition import prepare_optimizer
    value=tiny();original=torch.optim.AdamW(value.parameters(),lr=.001)
    names={id(p):'transformer.'+name for name,p in value.named_parameters()}
    saved=original.state_dict();saved['_sushi_param_names']=[[names[id(p)] for p in group['params']] for group in original.param_groups];saved['_sushi_opt_class']='AdamW'
    configure_training_topology(value,config('preserve_nd',spec_for(value,hybrid=True,parent=True)),resuming=True)
    optimizer=torch.optim.AdamW(value.parameters(),lr=.001)
    owner=SimpleNamespace(transformer=value,log_prefix='[test]',device='cpu')
    owner._build_ema_param_name_map=lambda:{id(p):'transformer.'+name for name,p in value.named_parameters()}
    owner._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
    prepared=prepare_optimizer(owner,[optimizer],[saved])[0]
    current=[[owner._build_ema_param_name_map()[id(p)] for p in group['params']] for group in optimizer.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(owner,optimizer,prepared,prepared['_sushi_param_names'],current,'test')
    assert not optimizer.state
    for parameter in value.parameters():parameter.grad=torch.full_like(parameter,.02)
    optimizer.step()
    assert all(state['step']==1 for state in optimizer.state.values())


def test_transition_source_view_rejects_a_changed_target():
    from core.models.moss_image.structure_transition import source_view
    value=tiny();configure_training_topology(value,config('preserve_nd',spec_for(value,parent=True)),resuming=True)
    owner=SimpleNamespace(transformer=value,config={})
    value._residual_unet_spec=None
    with pytest.raises(ValueError,match='target changed'):source_view(owner)


@pytest.mark.parametrize('aligned',[False,True])
def test_transition_public_api_create_edit_yaml(tmp_path,monkeypatch,aligned):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_global_test import OPTIONS
    model_path=None
    if aligned:
        from moss_image_codec_partition_test import aligned_source
        model_path=str(aligned_source(tmp_path/'source',existing=True))
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        model_path_override=model_path,extra_training_options={**OPTIONS,**{key:value for key,value in config().items() if key!='training_method'}})


@pytest.mark.parametrize('profile',['native','gated'])
def test_flatten_block_swap_header_skips_default_preset(tmp_path,profile):
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image.training_options import preflight_training
    source(tmp_path,profile)
    preflight_training(config(base_model_path=str(tmp_path/'base'),blocks_to_swap=1,gradient_checkpointing=True,
        optimizer='adafactor',block_swap_ring_size=1,gradient_accumulation_steps=1),method='full_finetune')


@pytest.mark.parametrize('aligned',[False,True])
def test_packed_transition_installs_parent_hooks_after_materialization(tmp_path,aligned):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,train,data
    from core.models.moss_image.model import load_transformer
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    if aligned:
        from moss_image_codec_partition_test import aligned_source
        path=aligned_source(tmp_path/'source',existing=True,packed=True)
    else:
        source(tmp_path,'residual',packed=True);path=tmp_path/'base'
    loaded=load_transformer(path,dtype=torch.float32)
    assert any(isinstance(layer,ConvRotInt8Linear) for layer in loaded.modules())
    options={**config('preserve_nd',spec_for(loaded,hybrid=True,parent=not aligned)),
        'full_finetune_dequantize_int8_base':True,'bundle_vae':True}
    trainer=training_owner(tmp_path,tmp_path/'run','full',model_path=path,extra=options)
    assert not any(isinstance(layer,ConvRotInt8Linear) for layer in trainer.transformer.modules())
    assert getattr(trainer.transformer,'_parent_grid_hooks',None)
    before=trainer.transformer.video_embedder.weight.detach().clone()
    train(trainer,data(tmp_path))
    assert not torch.equal(before,trainer.transformer.video_embedder.weight)
