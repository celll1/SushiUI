"""Exact-zero output-R retirement preserves MOSS packed-flow functions."""
from copy import deepcopy
import json
import pytest
import torch
from core.models.moss_image.target_channel_io import fuse,retire_output_noise,MossTargetChannelIO
from moss_image_target_channel_io_test import make_model
from core.models.components.vae_registry import _pack_2x2


@pytest.mark.parametrize('damage',['nonzero','trainable','gradient','uncalibrated','absent'])
def test_retirement_refuses_before_mutation(damage):
    model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge);pair=model.vae_latent_bridge
    pair.output_noise.requires_grad_(False)
    with torch.no_grad():pair.output_noise.zero_()
    if damage=='nonzero':pair.output_noise.data[0,0,0,0]=.01
    elif damage=='trainable':pair.output_noise.requires_grad_(True)
    elif damage=='gradient':pair.output_noise.grad=torch.zeros_like(pair.output_noise)
    elif damage=='uncalibrated':pair._ready=False
    else:del pair.output_noise
    before=deepcopy(pair.state_dict());declaration=deepcopy(pair.declaration)
    with pytest.raises(ValueError):pair.remove_output_noise()
    assert pair.declaration==declaration
    for name,value in before.items():assert torch.equal(value,pair.state_dict()[name])


@pytest.mark.parametrize('changes',[dict(channel_io=None),dict(output_noise_disabled=False),dict(output_noise_disabled='true'),dict(output_noise_disabled=1),dict(noise_policy=None)])
def test_retirement_declaration_is_explicit_gaussian_target_only(changes):
    from core.models.components.latent_adapter import validate_declaration
    model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge)
    declaration={**model.vae_latent_bridge.declaration,'output_noise_disabled':True,**changes}
    with pytest.raises(ValueError,match='Disabled output noise'):validate_declaration(declaration)


@pytest.mark.parametrize('profile',['native','residual','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_packed_forward_and_all_remaining_gradients_survive_retirement(profile,dtype):
    from core.models.moss_image.residual_unet import restore_topology
    from moss_image_local_refiner_grid_test import topology
    torch.manual_seed(43);original,_,_=make_model(3,7,True)
    from core.models.moss_image.model import MOSSImageTransformer
    config={k:v for k,v in dict(original.config).items() if not k.startswith('_')}
    model=MOSSImageTransformer(**dict(config,num_layers=4)).eval();model.vae_latent_bridge=original.vae_latent_bridge
    fuse(model,model.vae_latent_bridge)
    restore_topology(model,topology(model,profile));model.to(dtype=dtype).eval()
    pair=model.vae_latent_bridge
    with torch.no_grad():pair.output_noise.zero_()
    pair.output_noise.requires_grad_(False)
    from core.models.moss_image.residual_unet import native_config
    reference=MOSSImageTransformer(**native_config(model));reference.vae_latent_bridge=deepcopy(pair)
    restore_topology(reference,deepcopy(getattr(model,'_residual_unet_spec',None)))
    reference.to(dtype=dtype).eval();reference.load_state_dict(model.state_dict(),strict=True)
    before_identity=pair.identity.clone();remaining={name:id(p) for name,p in model.named_parameters() if name!='vae_latent_bridge.output_noise'}
    model._moss_codec_artifact_identity='obsolete'
    rng=torch.get_rng_state().clone();retire_output_noise(model)
    assert torch.equal(rng,torch.get_rng_state()) and not torch.equal(pair.identity,before_identity)
    assert not hasattr(pair,'output_noise') and not hasattr(model,'_moss_codec_artifact_identity')
    assert remaining=={name:id(p) for name,p in model.named_parameters()}
    assert pair.input_noise.dtype==torch.float32
    left=[_pack_2x2(torch.randn(2,7,8,12)).to(dtype).requires_grad_(),torch.tensor([0.,1000.],requires_grad=True),torch.randn(2,5,16,dtype=dtype,requires_grad=True)]
    right=[x.detach().clone().requires_grad_() for x in left]
    expected=reference(*left).sample;actual=model(*right).sample
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
    original=dict(reference.named_parameters())
    for name,p in model.named_parameters():
        other=original[name];assert (p.grad is None)==(other.grad is None)
        if p.grad is not None:torch.testing.assert_close(p.grad,other.grad,atol=0,rtol=0,msg=name)
    restored=MossTargetChannelIO(pair.declaration,model.config.dim).to(dtype=dtype)
    restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready and not hasattr(restored,'output_noise')



def retired_source(root,*,refiner=False,source_builder=None,large=False):
    import shutil
    from dataclasses import asdict
    from safetensors.torch import load_file,save_file
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.models.common.single_file_format import read_metadata
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.common.vae_source import read_vae_declaration
    source=(source_builder or aligned_source)(root/'source',existing=True,layout='hybrid',native_summary=True,packed=large)
    if large:source=next((root/'source'/'source_run').glob('*step_000002.safetensors'))
    parts=load_components(source,torch_dtype=torch.float32);model=parts['transformer'].eval()
    metadata=read_metadata(str(source))
    if refiner:
        from moss_image_local_refiner_grid_test import equip
        from core.models.components.local_refiner import make_manifest,manifest_entry,canonical_digest
        from core.models.components.local_refiner_resize import resize_refiner
        branch=equip(model,read_vae_declaration(metadata));old=branch.spec
        branch=resize_refiner(branch,8,seed=31);model.latent_detail_refiner=branch
        model.local_refiner_training_mode='joint'
        entry=manifest_entry(branch.spec,prefix='latent_detail_refiner.',seed=23)
        event=dict(stream='image',from_width=old.width,to_width=8,policy='preserve',seed=31,step=2,parent='fixture',
            source_spec=canonical_digest(asdict(old)),target_spec=canonical_digest(asdict(branch.spec)))
        model.local_refiner_manifest=make_manifest([entry],resizes=[event])
        with torch.no_grad():branch.out.weight.normal_(std=.01)
    with torch.no_grad():model.vae_latent_bridge.output_noise.zero_()
    model.vae_latent_bridge.output_noise.requires_grad_(False)
    x=torch.randn(1,model.config.latent_channels,4,6);t=torch.tensor([400.]);text=torch.randn(1,5,model.config.text_dim)
    with torch.no_grad():expected=model(x,t,text).sample
    before={name:p.detach().clone() for name,p in model.named_parameters() if name!='vae_latent_bridge.output_noise'}
    parameter_ids={name:id(p) for name,p in model.named_parameters() if name!='vae_latent_bridge.output_noise'}
    identity=deepcopy(model.local_refiner_manifest) if refiner else None
    rng=torch.get_rng_state().clone();retire_output_noise(model)
    assert torch.equal(rng,torch.get_rng_state())
    for name,p in model.named_parameters():assert torch.equal(p,before[name])
    assert parameter_ids=={name:id(p) for name,p in model.named_parameters()}
    with torch.no_grad():torch.testing.assert_close(model(x,t,text).sample,expected,atol=0,rtol=0)
    if refiner:
        from core.models.components.local_refiner import metadata_for
        metadata.update(metadata_for(model))
        assert len(model.local_refiner_manifest['resizes'])==2
        assert model.local_refiner_manifest['resizes'][:-1]==identity['resizes']
    metadata.update(artifact_metadata(model))
    state={k:v for k,v in load_file(str(source)).items() if k.startswith(('vae.','text_encoder.'))}
    state.update({k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()})
    target=root/'retired.safetensors';save_file(state,str(target),metadata=metadata)
    shutil.copy2(source.with_name(source.name+'.components.json'),target.with_name(target.name+'.components.json'))
    return target,model


@pytest.mark.parametrize('refiner',[False,True])
def test_real_artifact_reload_and_generation_retains_absent_R(tmp_path,refiner):
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.models.moss_image.vae_alignment import codec_source_identity
    path,model=retired_source(tmp_path,refiner=refiner)
    parts=load_components(path,torch_dtype=torch.float32);loaded=parts['transformer']
    assert not hasattr(loaded.vae_latent_bridge,'output_noise')
    assert codec_source_identity(loaded)==codec_source_identity(model)
    assert loaded.vae_latent_bridge.declaration['output_noise_disabled'] is True
    for k,v in model.state_dict().items():assert torch.equal(v,loaded.state_dict()[k]),k
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='retired-r',source_type='safetensors',source=str(path))
    assert manager.generate_txt2img(params(width=128,height=128,steps=2,cfg_scale=1.))[0]


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_fresh_retired_artifact_training_and_new_run_continuation(tmp_path,monkeypatch,method):
    import moss_image_codec_partition_test as helpers
    original=helpers.aligned_source
    def source(root,**kwargs):
        path,model=retired_source(root,source_builder=original)
        return path
    monkeypatch.setattr(helpers,'aligned_source',source)
    helpers.test_actual_codec_summary_continuation_and_generation(tmp_path,method,True,False,layout='hybrid')


@pytest.mark.parametrize('damage',['orphan','missing_flag','bad_flag'])
def test_corrupt_retired_artifact_refuses_strict_load(tmp_path,damage):
    from safetensors.torch import load_file,save_file
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.loader import load_components
    path,model=retired_source(tmp_path);state=load_file(str(path));metadata=read_metadata(str(path))
    key='component.vae.alignment';declaration=json.loads(metadata[key])
    if damage=='orphan':state['vae_latent_bridge.output_noise']=torch.zeros(3,3,3,3)
    elif damage=='missing_flag':declaration.pop('output_noise_disabled')
    else:declaration['output_noise_disabled']=False
    metadata[key]=json.dumps(declaration)
    save_file(state,str(path),metadata=metadata)
    with pytest.raises((ValueError,RuntimeError)):load_components(path,torch_dtype=torch.float32)


@pytest.mark.parametrize('refiner',[False,True])
def test_retired_full_int8_export_keeps_contract_and_generation(tmp_path,refiner):
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    path,model=retired_source(tmp_path,refiner=refiner,large=True)
    before=path.read_bytes();target=export_moss_full_checkpoint(path,path.parent)
    assert path.read_bytes()==before
    parts=load_components(target,torch_dtype=torch.float32)
    assert parts['transformer'].vae_latent_bridge.declaration['output_noise_disabled'] is True
    assert not hasattr(parts['transformer'].vae_latent_bridge,'output_noise')
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='retired-int8',source_type='safetensors',source=str(target))
    assert manager.generate_txt2img(params(width=128,height=128,steps=2,cfg_scale=1.))[0]


@pytest.mark.parametrize('damage',['training','pending','live_swap','stale_refiner','adapter'])
def test_model_retirement_refuses_without_partial_changes(tmp_path,damage):
    from types import SimpleNamespace
    from dataclasses import replace
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.models.common.vae_source import read_vae_declaration
    from core.models.common.single_file_format import read_metadata
    from moss_image_local_refiner_grid_test import equip
    path=aligned_source(tmp_path,existing=True)
    model=load_components(path,torch_dtype=torch.float32)['transformer'].eval()
    pair=model.vae_latent_bridge
    with torch.no_grad():pair.output_noise.zero_()
    pair.output_noise.requires_grad_(False)
    if damage=='training':model.train()
    elif damage=='pending':next(model.parameters()).grad=torch.zeros_like(next(model.parameters()))
    elif damage=='live_swap':model._layer_offload_conductor=SimpleNamespace(_closed=False)
    elif damage=='adapter':
        from core.adapters.composite import CompositeAdapterLayer
        CompositeAdapterLayer.attach(model.layers[0].proj,'q')
    else:
        branch=equip(model,read_vae_declaration(read_metadata(str(path))))
        branch.spec=replace(branch.spec,feature_tap='stale')
    before=deepcopy(model.state_dict());declaration=deepcopy(pair.declaration)
    with pytest.raises(ValueError):retire_output_noise(model)
    assert pair.declaration==declaration and hasattr(pair,'output_noise')
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])



@pytest.mark.parametrize('sharded',[False,True])
def test_equipped_refiner_new_training_ema_and_exact_continuation(tmp_path,monkeypatch,sharded):
    import shutil
    from moss_image_codec_partition_test import training_owner,train,dataset
    from core.models.moss_image.loader import load_components
    path,model=retired_source(tmp_path,refiner=True);items=dataset(tmp_path)
    if sharded:
        import core.models.common.quantized_export as export
        monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',16000)
    options=dict(latent_refiner='inherit',use_ema=True,ema_decay=.7,ema_update_every=2)
    baseline=training_owner(path,tmp_path/'baseline'/'run','full',extra=options);train(baseline,items)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(path,folder,'full',extra=options,resume='latest');train(resumed,items,'latest')
    for name,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[name],atol=1e-6,rtol=1e-6)
    assert baseline._ema_step_counter==resumed._ema_step_counter
    for name,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[name],atol=1e-6,rtol=1e-6)
    assert not any('output_noise' in name for name,_ in resumed.transformer.named_parameters())
    final=next(path for path in folder.glob('*step_000006.safetensors*') if path.name.endswith(('.safetensors','.index.json')))
    assert final.name.endswith('.index.json')==sharded
    loaded=load_components(final,torch_dtype=torch.float32)['transformer']
    assert not hasattr(loaded.vae_latent_bridge,'output_noise')
    assert loaded.local_refiner_manifest==resumed.transformer.local_refiner_manifest


@pytest.mark.parametrize('refiner',[False,True])
def test_public_retired_artifact_full_create_edit_yaml(tmp_path,monkeypatch,refiner):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_partition_global_test import OPTIONS
    source=tmp_path/'source';source.mkdir();path,model=retired_source(source,refiner=refiner)
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'full_finetune',return_config=True,
        model_path_override=str(path),extra_training_options=dict(OPTIONS,bundle_vae=True,latent_refiner='inherit' if refiner else 'off'))
    assert process['model']['name_or_path']==str(path)
    assert config['bundle_vae'] is True



def test_shared_anima_reader_restores_retired_output_R(tmp_path):
    from safetensors.torch import save_file
    from target_channel_io_test import make_model as anima_model
    from core.models.anima.target_channel_io import fuse as anima_fuse
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config
    from core.models.components.spatial_swap import artifact_metadata
    model,_,_=anima_model(3,7,True);anima_fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge
    with torch.no_grad():pair.output_noise.zero_()
    pair.output_noise.requires_grad_(False)
    x=torch.randn(1,7,1,8,12);time=torch.tensor([.25]);text=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    with torch.no_grad():expected=model(x,time,text,padding_mask=mask)
    pair.remove_output_noise()
    path=tmp_path/'anima_no_R.safetensors'
    save_file({'net.'+key:value.contiguous() for key,value in model.state_dict().items()},str(path),
        metadata=dict(artifact_metadata(model),transformer_config=json.dumps(native_config(model))))
    restored=load_anima_dit(str(path),dtype=torch.float32,latent_channels=7)
    assert not hasattr(restored.vae_latent_bridge,'output_noise')
    with torch.no_grad():torch.testing.assert_close(restored(x,time,text,padding_mask=mask),expected,atol=0,rtol=0)
