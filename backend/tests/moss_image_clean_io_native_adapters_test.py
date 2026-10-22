"""Native clean-codec acceptance through shared adapters, refiners and export."""
import pytest
import torch
from moss_image_clean_io_native_test import native_checkpoint
from moss_image_native_io_pixel_residency_test import plan
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.moss_image.loader import load_components


@pytest.fixture(scope='module',params=[False,True],ids=['external-native','embedded-native'])
def native_clean(request,tmp_path_factory):
    root=tmp_path_factory.mktemp('moss-native-clean-'+str(request.param))
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.model import MOSSImageTransformer
    import json
    source,parts=native_checkpoint(root,request.param)
    model=MOSSImageTransformer(**dict(parts['transformer'].config,num_layers=4)).eval()
    metadata=read_metadata(str(source));metadata['moss_image_config']=json.dumps(dict(model.config))
    state=dict(model.state_dict())
    if request.param:state.update({'vae.'+k:v for k,v in parts['vae'].state_dict().items()})
    save_file(state,str(source),metadata=metadata)
    manifest,_=plan(root)
    path,_=export_checkpoint(source,root/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    return root,path


@pytest.mark.parametrize('method,algorithm,dora',[('lora','lora',False),('relora','lora',False),('controlnet','lora',False),
    ('lora','loha',False),('lora','lokr',False),('lora','lora',True)])
def test_native_clean_adapter_pending_resume_and_generation(native_clean,tmp_path,method,algorithm,dora):
    from moss_image_clean_io_adapters_test import test_clean_adapters_control_pending_resume_reload_unload_and_generation
    test_clean_adapters_control_pending_resume_reload_unload_and_generation(native_clean,tmp_path,method,algorithm,dora)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_native_clean_refiner_training_roundtrip(native_clean,tmp_path,mode):
    from moss_image_clean_io_features_test import test_fresh_clean_refiner_uses_x0_port_and_roundtrips
    test_fresh_clean_refiner_uses_x0_port_and_roundtrips(native_clean,tmp_path,mode)


def test_native_clean_time_head_lr_ownership(native_clean,tmp_path):
    from moss_image_clean_io_features_test import test_clean_time_head_uses_native_io_learning_rate_factor
    test_clean_time_head_uses_native_io_learning_rate_factor(native_clean,tmp_path)


def test_native_clean_control_rejects_same_codec_velocity_head(native_clean,tmp_path):
    from moss_image_clean_io_features_test import test_control_artifact_rejects_a_velocity_head_with_the_same_codec
    test_control_artifact_rejects_a_velocity_head_with_the_same_codec(native_clean,tmp_path)


def test_native_clean_convrot_export_preserves_codec_and_time_head(tmp_path):
    import json
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.model import MOSSImageTransformer
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.adapters import count_quantized_linears
    from core.models.components.target_channel_io import predicts_clean
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source,parts=native_checkpoint(tmp_path,True)
    model=MOSSImageTransformer(dim=256,ffn_dim=512,freq_dim=64,latent_channels=8,num_heads=2,
        num_layers=2,rope_base=10000.,text_dim=256).eval()
    metadata=read_metadata(str(source));metadata['moss_image_config']=json.dumps(dict(model.config))
    state=dict(model.state_dict());state.update({'vae.'+k:v for k,v in parts['vae'].state_dict().items()})
    save_file(state,str(source),metadata=metadata)
    manifest,_=plan(tmp_path)
    clean,_=export_checkpoint(source,tmp_path/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    owner=FullParameterTrainer(model_path=str(clean),output_dir=str(tmp_path/'full'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=431,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    owner.train([dataset(tmp_path)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    trained=owner.output_dir/'full_step_000001.safetensors'
    before=load_components(trained,torch_dtype=torch.float32)
    time=before['transformer'].vae_latent_bridge.output_time.detach().clone()
    packed=export_moss_full_checkpoint(trained,trained.parent)
    loaded=load_components(packed,torch_dtype=torch.float32)
    assert predicts_clean(loaded['transformer']) and count_quantized_linears(loaded['transformer'])>0
    torch.testing.assert_close(loaded['transformer'].vae_latent_bridge.output_time,time,rtol=0,atol=0)
    for name,value in before['vae'].inner.state_dict().items():
        torch.testing.assert_close(loaded['vae'].inner.state_dict()[name],value,rtol=0,atol=0)
    assert loaded['codec_identity'].latent_hash==before['codec_identity'].latent_hash
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='native-clean-packed',source_type='checkpoint',source=str(packed))
    request=params(width=32,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32) and request['moss_image_actual']['provenance']['clean_codec_io']['output_prediction']=='sample_v1'


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_clean_6fine_16coarse_6fine_identity_roundtrip(native_clean,tmp_path,dtype):
    from copy import deepcopy
    import hashlib,json,shutil
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.moss_image.residual_unet import native_config,configure_training_topology,model_topology_metadata
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.components.parent_grid import ParentGrid
    _,path=native_clean;parts=load_components(path,torch_dtype=torch.float32);model=parts['transformer']
    model.layers=torch.nn.ModuleList([deepcopy(model.layers[i%2]) for i in range(28)])
    model.register_to_config(num_layers=28);model.to(dtype=dtype).eval()
    generator=torch.Generator().manual_seed(419)
    states=torch.randn(1,8,8,12,generator=generator);text=torch.randn(1,5,256,generator=generator).to(dtype)
    time=torch.tensor([400.]);mask=torch.ones(1,5,dtype=torch.bool)
    with torch.no_grad():expected=model(states,time,text,mask,return_clean_prediction=True).sample
    shared=dict(model.named_parameters())
    base=build_spec('moss_image',[dict(name='main',block_count=28)],
        [dict(id='middle',stream='main',parent=None,start_block=6,end_block=22,down_factor=[2,2],
            **dict(OPERATORS,up='nearest'))],native_config(model),
        parent_grid=ParentGrid(8,16).declaration())
    spec=default_hybrid_spec(base,{'main':32})
    config=dict(training_method='full_finetune',dit_structure_transition=True,vae_swap_token_policy='preserve_nd',
        dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    configure_training_topology(model,config,resuming=True)
    pair=model.vae_latent_bridge
    def identity_matches(pair):
        return pair.identity.cpu().tolist()==list(hashlib.sha256(json.dumps(pair.declaration,sort_keys=True,
            separators=(',',':'),allow_nan=False).encode()).digest())
    assert pair.ready and identity_matches(pair) and not hasattr(pair,'output_noise')
    assert all(dict(model.named_parameters())[name] is value for name,value in shared.items())
    grids=[]
    hooks=[block.register_forward_pre_hook(lambda m,args:grids.append(tuple(args[0].shape))) for block in model.layers]
    with torch.no_grad():actual=model(states,time,text,mask,return_clean_prediction=True).sample
    for hook in hooks:hook.remove()
    assert grids==[grids[0]]*6+[grids[6]]*16+[grids[0]]*6 and grids[6]!=grids[0]
    tolerance=.06 if dtype==torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
    metadata=read_metadata(str(path));metadata.update(artifact_metadata(model));metadata.update(model_topology_metadata(model))
    metadata['moss_image_config']=json.dumps(native_config(model))
    state=dict(model.state_dict());state.update({'vae.'+k:v for k,v in parts['vae'].inner.state_dict().items()})
    saved=tmp_path/'parent.safetensors';save_file({k:v.contiguous() for k,v in state.items()},str(saved),metadata=metadata)
    shutil.copy2(path.with_name(path.name+'.components.json'),saved.with_name(saved.name+'.components.json'))
    restored=load_components(saved,torch_dtype=dtype)['transformer'];assert identity_matches(restored.vae_latent_bridge)
    for name,value in model.state_dict().items():torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)
    with torch.no_grad():torch.testing.assert_close(restored(states,time,text,mask,return_clean_prediction=True).sample,actual,rtol=1e-6,atol=1e-6)
    configure_training_topology(restored,dict(config,vae_swap_token_policy='target_native',dit_rewiring_spec=None),resuming=True)
    assert identity_matches(restored.vae_latent_bridge) and not hasattr(restored,'parent_token_io')
    with torch.no_grad():torch.testing.assert_close(restored(states,time,text,mask,return_clean_prediction=True).sample,expected,rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize('mutation',['output_prediction','target_identity','rewiring_source_config_sha256'])
def test_rebinding_rejects_non_geometry_changes(native_clean,mutation):
    from copy import deepcopy
    _,path=native_clean;pair=load_components(path,torch_dtype=torch.float32)['transformer'].vae_latent_bridge
    before=deepcopy(pair.declaration);identity=pair.identity.clone()
    value=dict(before);value.pop(mutation,None)
    if mutation=='target_identity':value[mutation]='b'*16
    if mutation=='rewiring_source_config_sha256':value[mutation]='b'*64
    with pytest.raises(ValueError):pair.rebind_hidden_grid(value)
    assert pair.declaration==before and torch.equal(pair.identity,identity)


@pytest.mark.parametrize('mutation',['no_topology','no_hidden','source_stride','target_stride'])
def test_native_clean_parent_declaration_must_match_topology(native_clean,mutation):
    from core.models.common.vae_source import read_vae_declaration
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.codec_artifact import validate_clean_alignment
    from core.models.components.parent_grid import ParentGrid
    _,path=native_clean;parts=load_components(path,torch_dtype=torch.float32)
    record=dict(parts['transformer'].vae_latent_bridge.declaration)
    record.update(hidden_grid=ParentGrid(8,16).declaration(),source_token_stride=8)
    topology=dict(parent_grid=record['hidden_grid']);codec=read_vae_declaration(read_metadata(str(path)))
    validate_clean_alignment(codec,record,topology)
    if mutation=='no_topology':topology=None
    elif mutation=='no_hidden':record.pop('hidden_grid')
    elif mutation=='source_stride':record['source_token_stride']=16
    else:record['hidden_grid']=ParentGrid(8,32).declaration();topology=dict(parent_grid=record['hidden_grid'])
    with pytest.raises(ValueError):validate_clean_alignment(codec,record,topology)


def test_native_clean_full_transition_keeps_optimizer_and_normal_resume(native_clean,tmp_path):
    import shutil
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    from moss_image_structure_transition_test import saved_slots,check_restored_slots
    from moss_image_native_io_training_test import compare_state
    from core.models.moss_image.residual_unet import native_config
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.components.parent_grid import ParentGrid
    _,path=native_clean
    base=dict(model_path=str(path),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False)
    cfg=dict(seed=443,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    options=dict(num_epochs=6,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        max_optimizer_saves_to_keep=4,max_step_saves_to_keep=4,
        enable_bucketing=False,base_resolutions=[64],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    data=dataset(tmp_path)
    initial=FullParameterTrainer(output_dir=str(tmp_path/'initial'/'run'),train_config=cfg,**base)
    initial.train([data],**options)
    folder=tmp_path/'changed'/'run';folder.mkdir(parents=True)
    def copy_step(source,destination,step):
        for file in source.glob(f'*step_{step:06d}*'):
            if file.is_dir():shutil.copytree(file,destination/file.name)
            else:shutil.copy2(file,destination/file.name)
    copy_step(initial.output_dir,folder,2)
    config=native_config(initial.transformer)
    spec=build_spec('moss_image',[dict(name='main',block_count=4)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**dict(OPERATORS,up='nearest'))],
        config,parent_grid=ParentGrid(8,16).declaration())
    spec=default_hybrid_spec(spec,{'main':32})
    changed_cfg=dict(cfg,dit_structure_transition=True,dit_rewiring_mode='configure',dit_rewiring_spec=spec,vae_swap_token_policy='preserve_nd')
    changed=FullParameterTrainer(output_dir=str(folder),train_config=changed_cfg,resume_from_checkpoint='latest',**base)
    observed=check_restored_slots(changed,saved_slots(folder))
    changed.train([data],**dict(options,total_steps=4,resume_from_checkpoint='latest'))
    assert observed and changed.transformer._residual_unet_spec['parent_grid']==ParentGrid(8,16).declaration()
    assert load_components(folder/'run_step_000004.safetensors',torch_dtype=torch.float32)['transformer'].vae_latent_bridge.ready
    ordinary=tmp_path/'ordinary'/'run';ordinary.mkdir(parents=True);copy_step(folder,ordinary,3)
    resumed=FullParameterTrainer(output_dir=str(ordinary),train_config=cfg,resume_from_checkpoint='latest',**base)
    resumed.train([data],**dict(options,total_steps=4,resume_from_checkpoint='latest'))
    for name in ('transformer','text_encoder','vae'):compare_state(getattr(changed,name).state_dict(),getattr(resumed,name).state_dict())
    compare_state(changed.optimizer.state_dict()['state'],resumed.optimizer.state_dict()['state'])
