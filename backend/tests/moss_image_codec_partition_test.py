"""Aligned MOSS partitions preserve full-canvas codec/noise boundaries and ownership."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.components.vae_registry import _pack_2x2,_unpack_2x2
from core.models.moss_image.partition import Coordinates,execute,training_plan
from core.models.moss_image.repa import capture
from core.models.moss_image.residual_unet import restore_topology,native_config
from moss_image_partition_test import owner
from moss_image_partition_global_test import OPTIONS,NAME


def model(scale=16,layout='residual',summary=False,gaussian=False):
    from moss_image_codec_boundary_test import equipped
    value=equipped(scale,old=2 if gaussian else 4,new=3 if gaussian else 2)
    if gaussian:
        from core.models.components.latent_adapter import SpatialAlignmentPair,PairedSpatialCalibration,NOISE_ESTIMATE,NOISE_OUTPUT_ESTIMATE
        from core.models.components.gaussian_alignment import POLICY
        declaration=dict(value.vae_latent_bridge.declaration,version=2,noise_policy=POLICY,noise_estimate=NOISE_ESTIMATE,noise_output=NOISE_OUTPUT_ESTIMATE)
        pair=SpatialAlignmentPair(declaration);fit=PairedSpatialCalibration(pair,ridge=.01)
        targets=[]
        for _ in range(3):
            target=torch.randn(2,3,8,12);fit.add(torch.randn(2,2,8,12),target);targets.append(target)
        fit.finish();pair.noise_prior.capture(targets)
        pair.noise_prior.power.copy_(torch.linspace(.1,4.,48)[None].expand(3,-1));assert pair.ready
        value.vae_latent_bridge=pair
    spec=deepcopy(value._residual_unet_spec)
    restore_topology(value,None)
    from core.rewiring.spec import build_spec,OPERATORS
    spec=build_spec('moss_image',[dict(name='main',block_count=4)],[] if layout=='flat' else [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],native_config(value),parent_grid=spec['parent_grid'])
    if layout=='hybrid':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(spec,{'main':value.config.dim})
    restore_topology(value,spec)
    if summary:
        from core.models.moss_image.partition_global import configure_training
        configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
        with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
    value.requires_grad_(True).train();value.gradient_checkpointing=True
    with torch.no_grad():
        value.parent_token_io.features.fine_input.weight.normal_(std=.01)
        value.parent_token_io.features.phase.normal_(std=.01)
    return value


def independent(body,pair,states,times,text,mask,plan,*,summary):
    raw=_unpack_2x2(states);sigma=times/1000
    estimate=pair.noise_prior.estimate(raw,sigma) if hasattr(pair,'noise_prior') else None
    incoming=_pack_2x2(pair.flow_state(raw,sigma,estimate=estimate))
    result=torch.zeros_like(states);features=None
    for region in plan.regions:
        window,core,local=region.input,region.core,region.core_in_input
        with capture(body,len(states),True) as tap:
            prediction=body(incoming[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=incoming) if summary else {})).sample
        raw_local=raw[...,window.top*2:window.bottom*2,window.left*2:window.right*2]
        noise=None if estimate is None else estimate[...,window.top*2:window.bottom*2,window.left*2:window.right*2]
        velocity=_pack_2x2(pair.flow_velocity(_unpack_2x2(prediction),convention='eps_minus_x0',x_t=raw_local,sigma=sigma,estimate=noise))
        result=result+F.pad(velocity[...,local.top:local.bottom,local.left:local.right],(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
        h,w=tap.grid
        y=lambda n:n*h//window.height
        x=lambda n:n*w//window.width
        grid=body._repa_tap_out.reshape(len(states),h,w,-1).permute(0,3,1,2);body._repa_tap_out=None
        core_feature=grid[...,y(local.top):y(local.bottom),x(local.left):x(local.right)]
        added=F.pad(core_feature,(x(core.left),x(plan.full_width)-x(core.right),y(core.top),y(plan.full_height)-y(core.bottom)))
        features=added if features is None else features+added
    return result,features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('scale,gaussian',[(2,False),(16,False),(16,True)])
@pytest.mark.parametrize('layout',['flat','residual','hybrid'])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('depth',[0,2])
def test_codec_partition_replay_matches_independent_boundaries_and_all_gradients(scale,gaussian,layout,summary,depth):
    torch.manual_seed(57);value=model(scale,layout,summary,gaussian);value._repa_tap_depth=depth
    reference=model(scale,layout,summary,gaussian);reference.load_state_dict(value.state_dict());reference._repa_tap_depth=depth
    pair=reference.vae_latent_bridge;del reference.vae_latent_bridge
    trainer=owner(value,dict(dit_partition_fixed_count=4,dit_partition_halo_tokens=0,dit_partition_gradient_checkpointing_blocks=1))
    shape=(16,24) if scale==2 else (8,12)
    states=torch.randn(2,12 if gaussian else 8,*shape,requires_grad=True)
    times=torch.tensor([200.,700.],requires_grad=True);text=torch.randn(2,5,16,requires_grad=True)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[value.detach().clone().requires_grad_() for value in (states,times,text)]
    with capture(value,2,True):actual=execute(trainer,states,times,text,mask)
    feature=value._repa_tap_out;value._repa_tap_out=None
    objective=lambda prediction,tap:prediction.square().mean()+tap.square().mean()*.1
    objective(actual,feature).backward()
    expected,wanted=independent(reference,pair,*others,mask,training_plan(trainer,states),summary=summary)
    objective(expected,wanted).backward()
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(feature,wanted,atol=3e-6,rtol=1e-5)
    for actual,expected in zip((states,times,text),others):torch.testing.assert_close(actual.grad,expected.grad,atol=3e-6,rtol=1e-4)
    wanted_parameters=dict(reference.named_parameters());wanted_parameters.update({'vae_latent_bridge.'+key:p for key,p in pair.named_parameters()})
    for key,p in value.named_parameters():torch.testing.assert_close(p.grad,wanted_parameters[key].grad,atol=3e-6,rtol=1e-4,msg=key)
    assert trainer.config['dit_partition_halo_tokens']==0
    from core.models.moss_image.partition import recipe
    assert recipe(trainer.config,value)['format']=='moss-partition-codec-v1'
    assert trainer._moss_partition_last_receipt['format']=='moss-partition-codec-receipt-v1'


def dataset(root):
    from PIL import Image
    root.mkdir(parents=True,exist_ok=True)
    items=[]
    for index in range(2):
        target=root/f'target{index}.png';condition=root/f'condition{index}.png'
        Image.new('RGB',(128,128),(80+index*40,60,120)).save(target)
        Image.new('RGB',(128,128),(40,80+index*40,60)).save(condition)
        items.append(dict(image_path=str(target),caption='a cat',width=128,height=128,reference_images=[str(condition)]))
    return SimpleNamespace(unique_id='moss-codec-partition',dataset_root=root,items=items,reload_for_epoch=lambda **kwargs:None)


def train(trainer,items,resume=None,**changes):
    from moss_image_control_training_test import train as shared
    shared(trainer,items,resume,num_epochs=5,total_steps=changes.pop('total_steps',6),save_every_n_steps=2,
        base_resolutions=[128],multi_noise_timesteps=2,gradient_accumulation_steps=2,**changes)


def aligned_source(root,*,existing=False,packed=False,scale=16,channels=3,layout='residual',native_summary=False):
    import json
    from safetensors.torch import save_file
    from moss_image_training_public_test import package,topology
    from moss_image_vae_swap_test import target_codec
    from core.models.moss_image.model import MOSSImageTransformer
    from core.training.full_parameter_trainer import FullParameterTrainer
    root.mkdir(parents=True,exist_ok=True);native=package(root)
    if packed:
        config=dict(native.config,dim=256,ffn_dim=256,num_heads=4)
        config={key:value for key,value in config.items() if not key.startswith('_')}
        native=MOSSImageTransformer(**config);folder=root/'base'/'transformer'
        (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(native.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    if native_summary:
        from core.models.moss_image.partition_global import configure_training,metadata_for
        configure_training(SimpleNamespace(transformer=native,config=OPTIONS))
        with torch.no_grad():getattr(native,NAME).out.weight.normal_(std=.1)
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(native)),**metadata_for(native))
        save_file(native.state_dict(),str(root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),metadata=metadata)
    target=target_codec(root,scale,channels)
    spec=topology(native,preserve=False)
    if layout=='hybrid':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(spec,{'main':native.config.dim})
    config=dict(OPTIONS,seed=17,bundle_vae=True,gradient_checkpointing=True,dit_partition_global_adapter_enabled=existing,
        vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
        dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    trainer=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'source_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    train(trainer,dataset(root),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    assert trainer.transformer.vae_latent_bridge.ready
    if packed:
        from core.training.moss_full_export import export_moss_full_checkpoint
        result=export_moss_full_checkpoint(path,trainer.output_dir)
        path=result
    return path


def training_owner(source,folder,method,*,packed=False,resume=None,dtype='fp32',mixed=False,extra=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(OPTIONS,seed=17,bundle_vae=True,gradient_checkpointing=True,gradient_accumulation_steps=2,multi_noise_timesteps=2,
        full_finetune_dequantize_int8_base=packed if method in ('full','relora') else False,
        bucket_strategy='resize',text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly')
    config.update(extra or {})
    cls={'full':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':ControlNetTrainer}[method]
    options=dict(model_path=str(source),output_dir=str(folder),device='cpu',weight_dtype=dtype,training_dtype=dtype,
        vae_dtype='fp32',mixed_precision=mixed,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':options.update(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4);config['controlnet_type']='lllite'
    elif method!='full':options.update(lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if method=='relora':options.update(relora_merge_every=2,restart_warmup_steps=0)
    return cls(**options)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('existing',[False,True])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_codec_summary_continuation_and_generation(tmp_path,method,existing,packed,*,layout='residual',scale=16,channels=3):
    import shutil
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract,latent_geometry
    source=aligned_source(tmp_path/'source',existing=existing,packed=packed,layout=layout,scale=scale,channels=channels);items=dataset(tmp_path)
    baseline=training_owner(source,tmp_path/'baseline'/'run',method,packed=packed);train(baseline,items)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    restored=training_owner(source,folder,method,packed=packed,resume='latest');train(restored,items,'latest')
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else []):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    before=baseline.optimizer.state_dict()['state'];after=restored.optimizer.state_dict()['state'];assert before.keys()==after.keys()
    for slot,state in before.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,after[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==after[slot][key]
    artifact=next(baseline.output_dir.glob('*lllite_step_000006.safetensors' if method=='controlnet' else '*step_000006.safetensors'))
    parts=load_components(artifact if method=='full' else source,torch_dtype=torch.float32)
    current=parts['transformer'].eval();baseline.transformer.eval();original=deepcopy(current.state_dict())
    session=make_session(lambda value:value,lambda *args:None);port=component(current);control=None
    if method in ('lora','relora'):load_session(session,[dict(path=str(artifact),strength=1.)],current,port)
    elif method=='controlnet':
        control=MossImageControl.load(artifact,current.config,topology=current._residual_unet_spec,codec_geometry=codec_contract(current)).eval()
        from core.models.moss_image.fp8_control import install_generation
        files=load_session(session,[],current,port)
        install_generation(session,files,current,control,port)
    channels,stride=latent_geometry(current);image=torch.randn(1,channels,128//stride,128//stride)
    times=torch.tensor([400.]);pixels=torch.rand(1,3,128,128)
    with torch.no_grad():
        text,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        expected=baseline.transformer(image,times,text,mask,**(dict(control=baseline.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
        actual=current(image,times,text,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
        torch.testing.assert_close(actual,expected,atol=4e-4,rtol=1e-3)
    session.unload([port])
    for key,value in original.items():assert torch.equal(value,current.state_dict()[key])


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_codec_partition_boundary_preserves_full_canvas_precision(dtype):
    from core.models.moss_image.vae_alignment import input_boundary,output_boundary
    from core.training.partition import PartitionBox
    value=model(16,'flat',False,True).to(dtype)
    states=torch.randn(2,12,8,12);times=torch.tensor([200.,700.])
    box=PartitionBox(1,2,7,10);coordinates=Coordinates(8,12,box)
    incoming,_=input_boundary(value,states,times)
    local=states[...,1:7,2:10]
    mapped,context=input_boundary(value,local,times,partition=coordinates,full_canvas=states)
    assert torch.equal(mapped,incoming[...,1:7,2:10])
    prediction=torch.randn_like(incoming)
    full=output_boundary(value,prediction,input_boundary(value,states,times)[1])
    actual=output_boundary(value,prediction[...,1:7,2:10],context)
    torch.testing.assert_close(actual[...,1:-1,1:-1],full[...,2:6,3:9],atol=0,rtol=0)


def test_codec_noise_prior_sees_full_canvas_only(monkeypatch):
    value=model(16,'residual',False,True);prior=value.vae_latent_bridge.noise_prior
    original=prior.estimate;shapes=[]
    def estimate(states,*args,**kwargs):
        shapes.append(tuple(states.shape[-2:]));return original(states,*args,**kwargs)
    monkeypatch.setattr(prior,'estimate',estimate)
    states=torch.randn(2,12,8,12);times=torch.tensor([200.,700.]);text=torch.randn(2,5,16);mask=torch.ones(2,5,dtype=torch.bool)
    with torch.no_grad():execute(owner(value,dict(dit_partition_fixed_count=4)),states,times,text,mask)
    assert len(shapes)>=4 and set(shapes)=={(16,24)}
    raw=_unpack_2x2(states)
    full=original(raw,times/1000)
    local=original(raw[...,2:14,4:20],times/1000)
    assert not torch.allclose(local,full[...,2:14,4:20],atol=1e-4,rtol=1e-4)


@pytest.mark.parametrize('change',['missing','invalid','other_codec'])
def test_summary_codec_source_is_required_and_strict(change):
    import json
    from core.models.moss_image.partition_global import payload_metadata,read_payload,validate_codec,PAYLOAD_KEY
    value=model(16,'flat',True,True);metadata=payload_metadata(SimpleNamespace(transformer=value))
    tensors={key:p.detach().clone() for key,p in value.state_dict().items() if key.startswith(NAME+'.')}
    record=json.loads(metadata[PAYLOAD_KEY])
    if change=='missing':record.pop('codec')
    elif change=='invalid':record['codec']='invalid'
    else:record['codec']='0'*64
    metadata[PAYLOAD_KEY]=json.dumps(record)
    with pytest.raises(ValueError):
        _,record=read_payload(metadata,tensors,value.config);validate_codec(record,value)


def test_codec_source_identity_uses_saved_weights_before_runtime_dtype(tmp_path):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.partition_global import codec_identity
    source=aligned_source(tmp_path/'source',existing=True)
    fp32=load_transformer(source,dtype=torch.float32);bf16=load_transformer(source,dtype=torch.bfloat16)
    assert codec_identity(fp32)==codec_identity(bf16)
    with safe_open(str(source),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    weights=load_file(str(source));weights['vae_latent_bridge.output_bias' if 'vae_latent_bridge.output_bias' in weights else 'vae_latent_bridge.output.projection.bias'].add_(.001)
    changed=tmp_path/'changed.safetensors';save_file(weights,str(changed),metadata=metadata)
    assert codec_identity(load_transformer(changed,dtype=torch.float32))!=codec_identity(fp32)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_hybrid_codec_summary_continuation(tmp_path,method):
    test_actual_codec_summary_continuation_and_generation(tmp_path,method,True,False,layout='hybrid')


@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('mixed',[False,True])
def test_actual_bf16_codec_summary_training_and_generation(tmp_path,method,mixed):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract,latent_geometry
    source=aligned_source(tmp_path/'source',existing=True,packed=True)
    trainer=training_owner(source,tmp_path/'run',method,packed=True,dtype='bf16',mixed=mixed);train(trainer,dataset(tmp_path))
    summary=getattr(trainer.transformer,NAME)
    assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in summary.parameters())
    artifact=next(trainer.output_dir.glob('*lllite_step_000006.safetensors' if method=='controlnet' else '*step_000006.safetensors'))
    model=load_components(artifact if method=='full' else source,torch_dtype=torch.float32)['transformer'].eval()
    session=make_session(lambda value:value,lambda *args:None);port=component(model);control=None
    if method=='lora':load_session(session,[dict(path=str(artifact),strength=1.)],model,port)
    elif method=='controlnet':control=MossImageControl.load(artifact,model.config,topology=model._residual_unet_spec,codec_geometry=codec_contract(model))
    channels,stride=latent_geometry(model)
    with torch.no_grad():prediction=model(torch.randn(1,channels,128//stride,128//stride),torch.tensor([400.]),torch.randn(1,5,256),torch.ones(1,5,dtype=torch.bool),**(dict(control=control,control_images=torch.rand(1,3,128,128)) if control is not None else {})).sample
    assert torch.isfinite(prediction).all()
    session.unload([port])


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_codec_public_api_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    source=aligned_source(tmp_path/'source',existing=True)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune' if method=='full' else method,
        model_path_override=str(source),extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_finer_codec_partition_summary_continuation(tmp_path,method):
    test_actual_codec_summary_continuation_and_generation(tmp_path,method,True,False,scale=2,channels=1)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_codec_partition_repa_projector_updates(tmp_path,monkeypatch,method):
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    stub_teacher(monkeypatch);source=aligned_source(tmp_path/'source',existing=True)
    trainer=training_owner(source,tmp_path/'run',method,extra=dict(REPA,repa_align_depth=2))
    train(trainer,dataset(tmp_path))
    assert list(trainer.output_dir.glob('*.repa.safetensors'))
    for parameter in trainer.repa_projector.parameters():assert parameter in trainer.optimizer.state and trainer.optimizer.state[parameter]
    assert len(trainer._moss_partition_last_receipt['repa_grid'])==2


@pytest.mark.parametrize('channels',[4,12])
def test_global_codec_resize_preserves_channel_prefix_and_coordinate_columns(channels):
    from core.models.moss_image.partition_global import resize_input,configure_training
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    value=MOSSImageTransformer(**CONFIG);configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
    original=getattr(value,NAME);weights=deepcopy(original.state_dict());rng=torch.get_rng_state()
    resize_input(value,channels);current=getattr(value,NAME)
    assert torch.equal(torch.get_rng_state(),rng) and current.channels==channels
    for key,before in weights.items():
        after=current.state_dict()[key]
        if key in ('key.weight','value.weight','query.weight'):
            count=min(channels,8)
            assert torch.equal(after[:,:count],before[:,:count]) and torch.equal(after[:,-2:],before[:,-2:])
            if channels>8:assert not torch.count_nonzero(after[:,8:-2])
        else:assert torch.equal(after,before)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
def test_new_codec_swap_warmstarts_existing_native_summary(tmp_path,scale,channels):
    from core.models.moss_image.loader import load_components
    path=aligned_source(tmp_path,existing=True,scale=scale,channels=channels,native_summary=True)
    value=load_components(path,torch_dtype=torch.float32)['transformer']
    assert getattr(value,NAME).channels==value.config.latent_channels
    assert getattr(value,NAME).out.weight.count_nonzero()


@pytest.mark.parametrize('change',['missing','mismatch','nonfinite'])
def test_codec_partition_requires_its_actual_full_canvas(change):
    from core.models.moss_image.vae_alignment import input_boundary
    from core.training.partition import PartitionBox
    value=model();states=torch.randn(1,8,8,12);box=PartitionBox(1,2,7,10)
    local=states[...,1:7,2:10].clone();full=states
    if change=='missing':full=None
    elif change=='mismatch':local.add_(1)
    else:full=states.clone();full[0,0,0,0]=float('nan')
    with pytest.raises(ValueError,match='full external canvas'):
        input_boundary(value,local,400.,partition=Coordinates(8,12,box),full_canvas=full)


@pytest.mark.parametrize('change',['missing_alignment','exposure_noise'])
def test_partition_codec_header_refuses_unsafe_alignment(tmp_path,monkeypatch,change):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from core.models.components.spatial_swap import META_KEY
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image import loader
    source=aligned_source(tmp_path/'source')
    with safe_open(str(source),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    target_layout=json.loads(metadata[META_KEY]).get('channel_io')=='target_channels_v1'
    if change=='missing_alignment':metadata.pop(META_KEY)
    else:
        declaration=json.loads(metadata[META_KEY]);declaration.update(version=1)
        declaration.pop('noise_estimate');declaration.pop('noise_output');metadata[META_KEY]=json.dumps(declaration)
    path=tmp_path/'bad.safetensors';save_file(load_file(str(source)),str(path),metadata=metadata)
    def forbidden(*args,**kwargs):raise AssertionError('Unsafe codec reached weight loading')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(ValueError,match='saved alignment' if change=='missing_alignment' else 'estimated input and output noise' if target_layout else 'estimated-noise'):
        preflight_training(dict(OPTIONS,base_model_path=str(path),bundle_vae=True),method='lora')
