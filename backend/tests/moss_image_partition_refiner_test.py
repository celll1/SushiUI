"""Whole-canvas refiner after independent tiled backbone/core feature assembly."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image.partition import execute,training_plan,Coordinates,recipe
from core.models.moss_image.local_refiner import prepare_training
from moss_image_partition_test import owner


def factory(profile,summary,declaration,mode,dtype=torch.float32):
    from moss_image_unet_partition_test import model
    from moss_image_local_refiner_grid_test import equip
    value=model(profile,summary).to(dtype)
    branch=equip(value,declaration)
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    value.local_refiner_training_mode=mode
    value.gradient_checkpointing=True
    prepare_training(value)
    return value


def independent(model,states,times,text,mask,plan,summary):
    from core.models.moss_image.local_refiner import base_context
    from moss_image_local_refiner_test import pack,unpack
    branch=model.latent_detail_refiner
    delattr(model,'latent_detail_refiner')
    output=torch.zeros_like(states,dtype=torch.float32);features=None
    try:
        with base_context(model,conditioning_requires_grad=text.requires_grad):
            for region in plan.regions:
                window,core,local=region.input,region.core,region.core_in_input
                captured=[]
                handle=model.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
                try:
                    prediction=model(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                        partition=Coordinates(plan.full_height,plan.full_width,window),
                        **(dict(full_canvas=states) if summary or getattr(model,'vae_latent_bridge',None) is not None else {})).sample.float()
                finally:handle.remove()
                cropped=prediction[...,local.top:local.bottom,local.left:local.right]
                output=output+F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
                grid=torch.cat(captured).reshape(len(states),window.height,window.width,-1).permute(0,3,1,2)
                cropped=grid[...,local.top:local.bottom,local.left:local.right]
                padded=F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
                features=padded if features is None else features+padded
    finally:model.add_module('latent_detail_refiner',branch)
    hidden=features.movedim(1,-1)
    result=branch.predict(unpack(states),unpack(output),hidden,(times/1000).reshape(len(states),1),
        checkpoint_blocks=branch.training and model.gradient_checkpointing)
    return pack(result),hidden


@pytest.mark.parametrize('profile',['native','residual','gated','parent','hybrid','parent_hybrid'])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_prediction_and_all_gradients_match_full_refiner_after_independent_tiles(profile,summary,mode,*,dtype=torch.float32):
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    torch.manual_seed(37)
    declaration=read_vae_declaration(native_metadata(codec()))
    model=factory(profile,summary,declaration,mode,dtype)
    reference=factory(profile,summary,declaration,mode,dtype);reference.load_state_dict(model.state_dict())
    states=torch.randn(2,8,8,12,dtype=dtype,requires_grad=True)
    times=torch.tensor([200.,600.],requires_grad=True);text=torch.randn(2,5,16,dtype=dtype,requires_grad=True)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    other=[tensor.detach().clone().requires_grad_() for tensor in (states,times,text)]
    trainer=owner(model,dict(dit_partition_fixed_count=4,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=1))
    actual=execute(trainer,states,times,text,mask)
    expected,hidden=independent(reference,*other,mask,training_plan(trainer,states),summary)
    tolerance=.002 if dtype==torch.bfloat16 else 3e-6
    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    assert trainer._moss_partition_last_receipt['refiner_grid']==list(hidden.shape[1:3])
    assert recipe(trainer.config,model)['local_refiner']['application']=='full-canvas-after-base-and-feature-core-stitch'
    loss=lambda prediction:prediction.float().square().mean()+prediction.float().mean().square()
    loss(actual).backward();loss(expected).backward()
    for left,right in zip((states,times,text),other):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=tolerance,rtol=.03 if dtype==torch.bfloat16 else 2e-4)
    left=dict(model.named_parameters());right=dict(reference.named_parameters());assert left.keys()==right.keys()
    for name,parameter in left.items():
        assert (parameter.grad is None)==(right[name].grad is None),name
        if parameter.grad is not None:torch.testing.assert_close(parameter.grad,right[name].grad,atol=tolerance,rtol=.03 if dtype==torch.bfloat16 else 2e-4,msg=name)


@pytest.mark.parametrize('profile',['parent','hybrid'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_bf16_refiner_uses_fp32_masters_and_preserves_caption_gradients(profile,mode):
    test_prediction_and_all_gradients_match_full_refiner_after_independent_tiles(profile,True,mode,dtype=torch.bfloat16)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('kind',['native','parent','codec'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,2)])
def test_actual_refiner_partition_pending_gradients_and_optimizer_continuation(tmp_path,monkeypatch,mode,kind,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    from moss_image_local_refiner_training_test import OPTIONS
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    options=dict(OPTIONS,**GLOBAL,latent_refiner_training_mode=mode,dit_partition_halo_tokens=0)
    import core.models.moss_image.partition as partition
    original=partition.execute;counts=[]
    def observe(trainer,states,*args,**kwargs):
        counts.append(len(training_plan(trainer,states).regions))
        return original(trainer,states,*args,**kwargs)
    monkeypatch.setattr(partition,'execute',observe)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',mnt,gas,total,checkpoint,
        parent=kind=='parent',swap=kind=='codec',resolution=128,refiner_options=options,numerical_tolerance=3e-6)
    assert counts and set(counts)=={2}


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,aligned,mode,*,extra=None,packed_inherit=False,partitioned=True,global_summary=None):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_codec_partition_test import aligned_source
    from moss_image_unet_partition_test import training_owner,data,train
    from moss_image_control_training_test import train as shared_train
    from moss_image_partition_global_test import OPTIONS
    from core.models.moss_image.loader import load_components
    if aligned:path=aligned_source(tmp_path/'source',existing=True,layout='hybrid',packed=mode=='joint')
    else:
        source(tmp_path,'parent_hybrid',packed=mode=='joint');path=tmp_path/'base'
    common=dict(OPTIONS,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,
        use_ema=True,ema_decay=.7,ema_update_every=2,latent_refiner_training_mode='joint',
        full_finetune_dequantize_int8_base=mode=='joint')
    common.update(extra or {})
    common.update(dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned if global_summary is None else global_summary)
    items=data(tmp_path)
    initial=training_owner(tmp_path,tmp_path/'initial'/'run','full',text=True,model_path=path,extra=common)
    shared_train(initial,items,total_steps=2,save_every_n_steps=2,base_resolutions=[128],text_encoding_mode='onthefly_gpu')
    checkpoint=initial.output_dir/'run_step_000002.safetensors'
    options=dict(common,latent_refiner_training_mode=mode)
    packed_digest=None
    if packed_inherit:
        import hashlib
        from core.training.moss_full_export import export_moss_full_checkpoint
        checkpoint=export_moss_full_checkpoint(checkpoint,checkpoint.parent)
        packed_digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        options.update(latent_refiner='inherit',full_finetune_dequantize_int8_base=True)
        from core.models.moss_image.training_options import preflight_training
        with pytest.raises(ValueError,match='full_finetune_dequantize_int8_base'):
            preflight_training(dict(options,base_model_path=str(checkpoint),full_finetune_dequantize_int8_base=False),method='full_finetune')
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',text=True,model_path=checkpoint,extra=options)
    if packed_inherit:
        from core.models.common.convrot_int8_linear import ConvRotInt8Linear
        assert not any(isinstance(m,ConvRotInt8Linear) for m in baseline.transformer.modules())
    before={key:value.clone() for key,value in baseline.transformer.state_dict().items()}
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        base_resolutions=[128],text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],
        sample_width=128,sample_height=128,sample_steps=2,sample_guidance_scale=1.,sample_image_format='png')
    shared_train(baseline,items,**args)
    if partitioned:assert len(baseline._moss_partition_last_receipt['regions'])==2
    else:assert baseline._moss_partition_last_receipt is None
    changed={key for key,value in baseline.transformer.state_dict().items() if not torch.equal(value,before[key])}
    if packed_inherit and options.get('blockskip_enable'):
        lo,back=options['blockskip_front'],options['blockskip_back']
        for i,layer in enumerate(baseline.transformer.layers):
            if i<lo or i>=len(baseline.transformer.layers)-back:
                assert all(not p.requires_grad for p in layer.parameters())
                assert not any(key.startswith(f'layers.{i}.') for key in changed)
    assert any(key.startswith('latent_detail_refiner.') for key in changed)==(mode!='base_only')
    assert any(not key.startswith('latent_detail_refiner.') for key in changed)==(mode!='refiner_only')
    assert list(baseline.output_dir.glob('samples/*.png'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,'full',text=True,model_path=checkpoint,extra=options,resume='latest')
    shared_train(resumed,items,'latest',**args)
    for component in ('transformer','text_encoder'):
        for key,value in getattr(baseline,component).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component).state_dict()[key],atol=3e-6,rtol=3e-6,msg=key)
    before_state=baseline.optimizer.state_dict()['state'];after_state=resumed.optimizer.state_dict()['state']
    assert before_state.keys()==after_state.keys()
    for slot,entry in before_state.items():
        for key,value in entry.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,after_state[slot][key],atol=3e-6,rtol=3e-6)
            else:assert value==after_state[slot][key]
    assert resumed._ema_step_counter==baseline._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=3e-6,rtol=3e-6,msg=key)
    if packed_digest is not None:assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==packed_digest
    path=baseline.output_dir/'run_step_000006.safetensors'
    parts=load_components(path,torch_dtype=torch.float32)
    for key,value in baseline.transformer.state_dict().items():assert torch.equal(value,parts['transformer'].state_dict()[key]),key
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='partition-refined',source_type='checkpoint',source=str(path))
    images,_,_=manager.generate_txt2img(params(width=128,height=128,cfg_scale=1.))
    assert images[0].size==(128,128)
    if mode=='joint':
        from core.training.moss_full_export import export_moss_full_checkpoint
        from core.models.moss_image.partition_global import NAME
        exported=export_moss_full_checkpoint(path,path.parent)
        packed=load_components(exported,torch_dtype=torch.float32)
        for module_name in ('latent_detail_refiner',NAME):
            if not hasattr(baseline.transformer,module_name):continue
            for key,value in getattr(baseline.transformer,module_name).state_dict().items():
                assert torch.equal(value,getattr(packed['transformer'],module_name).state_dict()[key])
        manager._install_moss_image(packed,model_id='packed-partition-refined',source_type='checkpoint',source=str(exported))
        images,_,_=manager.generate_txt2img(params(width=128,height=128,cfg_scale=1.))
        assert images[0].size==(128,128)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_codec_refiner_predictions_and_all_gradients_match_stitched_feature_oracle(tmp_path,scale,channels,mode):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.model import load_transformer
    from moss_image_local_refiner_grid_test import equip
    from core.models.common.single_file_format import read_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.vae_alignment import latent_geometry
    torch.manual_seed(39)
    path=aligned_source(tmp_path/'source',existing=True,scale=scale,channels=channels,layout='hybrid')
    declaration=read_vae_declaration(read_metadata(str(path)))
    model=load_transformer(path,dtype=torch.float32);reference=load_transformer(path,dtype=torch.float32)
    for value in (model,reference):
        branch=equip(value,declaration)
        with torch.no_grad():branch.out.weight.normal_(std=.03)
        value.local_refiner_training_mode=mode;value.gradient_checkpointing=True
        value.train();prepare_training(value)
    reference.load_state_dict(model.state_dict())
    count,_=latent_geometry(model)
    from core.models.moss_image.partition import alignment
    ah,aw=alignment(model)
    states=torch.randn(2,count,4*ah,6*aw,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,model.config.text_dim,requires_grad=True);mask=torch.ones(2,5,dtype=torch.bool)
    others=[tensor.detach().clone().requires_grad_() for tensor in (states,times,text)]
    trainer=owner(model,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=1))
    actual=execute(trainer,states,times,text,mask)
    expected,features=independent(reference,*others,mask,training_plan(trainer,states),True)
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    for left,right in zip((states,times,text),others):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=2e-4)
    for (name,left),(key,right) in zip(model.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=2e-4,msg=name)


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','base_only'])
def test_refiner_partition_repa_projector_updates_and_continues(tmp_path,monkeypatch,aligned,mode):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_codec_partition_test import aligned_source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    stub_teacher(monkeypatch)
    if aligned:path=aligned_source(tmp_path/'source',existing=True)
    else:
        source(tmp_path,'gated');path=tmp_path/'base'
    initial=dict(REPA,repa_align_depth=2,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True)
    if mode=='base_only':
        equipped=training_owner(tmp_path,tmp_path/'equipped'/'run','full',model_path=path,extra=initial)
        train(equipped,data(tmp_path),total_steps=2,base_resolutions=[128])
        path=equipped.output_dir/'run_step_000002.safetensors'
    options=dict(initial,latent_refiner_training_mode=mode)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',model_path=path,extra=options)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,base_resolutions=[128])
    items=data(tmp_path);train(baseline,items,**args)
    assert len(baseline._moss_partition_last_receipt['regions'])==2
    receipt=baseline._moss_partition_last_receipt
    repa=receipt['repa_grid'];refiner=receipt['refiner_grid']
    assert (repa if aligned else [size*2 for size in repa])==refiner
    assert refiner==receipt['full_shape']
    assert all(parameter in baseline.optimizer.state for parameter in baseline.repa_projector.parameters())
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,'full',model_path=path,extra=options,resume='latest')
    train(resumed,items,'latest',**args)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=3e-6,rtol=3e-6,msg=key)
    for left,right in zip(baseline.repa_projector.parameters(),resumed.repa_projector.parameters()):torch.testing.assert_close(left,right,atol=3e-6,rtol=3e-6)


@pytest.mark.parametrize('aligned',[False,True])
def test_refiner_partition_public_api_create_edit_yaml(tmp_path,monkeypatch,aligned):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_codec_partition_test import aligned_source
    from moss_image_partition_global_test import OPTIONS
    path=aligned_source(tmp_path/'source',existing=True) if aligned else None
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(path) if path else None,
        extra_training_options=dict(OPTIONS,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True))


def test_direct_tile_refiner_requires_core_assembly_and_full_recipe_binding():
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.training.partition import PartitionBox
    model=factory('native',False,read_vae_declaration(native_metadata(codec())),'joint')
    states=torch.randn(1,8,4,6);times=torch.tensor([200.]);text=torch.randn(1,5,16)
    coordinates=Coordinates(4,6,PartitionBox(0,0,4,6))
    with pytest.raises(ValueError,match='full-canvas core assembly'):model(states,times,text,partition=coordinates)
    with pytest.raises(ValueError,match='equipped partition forward'):model(states,times,text,_partition_refiner_features=[])
    trainer=owner(model,{})
    tagged=recipe(trainer.config,model)
    branch=model.latent_detail_refiner;del model.latent_detail_refiner
    assert 'local_refiner' not in recipe(trainer.config,model)
    model.add_module('latent_detail_refiner',branch)
    assert recipe(trainer.config,model)==tagged


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('action',['attach','off','resize','mode','flatten'])
def test_partition_refiner_boundary_lifecycle_preserves_shared_moments(tmp_path,aligned,action,*,corrupt=False):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_codec_partition_test import aligned_source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from moss_image_partition_global_test import OPTIONS
    from moss_image_structure_transition_test import saved_slots
    if aligned:path=aligned_source(tmp_path/'source',existing=True)
    else:
        source(tmp_path,'gated');path=tmp_path/'base'
    common=dict(OPTIONS,bundle_vae=True,use_ema=True,latent_refiner='off' if action=='attach' else 'attach',
        **({} if action=='attach' else dict(latent_refiner_width=6)))
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',model_path=path,extra=common)
    items=data(tmp_path);args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,base_resolutions=[128])
    train(baseline,items,**args)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    options=dict(common)
    if action=='attach':options.update(latent_refiner='attach',latent_refiner_width=6)
    elif action=='off':options.update(latent_refiner='off',latent_refiner_width=0)
    elif action=='resize':options['latent_refiner_width']=8
    elif action=='flatten':options.update(latent_refiner='off',latent_refiner_width=0,dit_structure_transition=True,
        dit_rewiring_mode='configure',dit_rewiring_spec=None,vae_swap_token_policy='target_native')
    else:options['latent_refiner_training_mode']='refiner_only'
    resumed=training_owner(tmp_path,folder,'full',model_path=path,extra=options,resume='latest')
    if corrupt:
        from core.training.checkpoint_runtime import RUNTIME_KEY
        optimizer=folder/'run_step_000002_optimizer.pt';payload=torch.load(optimizer,map_location='cpu',weights_only=False)
        payload[RUNTIME_KEY]['recipe']['partition_training']['options']['seed']+=1
        torch.save(payload,optimizer)
        before=deepcopy(resumed.transformer.state_dict())
        with pytest.raises(ValueError,match='source checkpoint'):train(resumed,items,'latest',**args)
        for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key])
        return
    slots=saved_slots(folder);restored=resumed.load_optimizer_state;observed=[]
    def inspect(step):
        result=restored(step);assert result
        names=resumed._build_ema_param_name_map()
        for parameter,entry in resumed.optimizer.state.items():
            name=names[id(parameter)]
            if 'latent_detail_refiner.' in name:continue
            expected=slots.get(name)
            if expected is None:continue
            for key,value in expected.items():
                if torch.is_tensor(value):torch.testing.assert_close(entry[key],value,atol=0,rtol=0,msg=name)
                else:assert entry[key]==value
            observed.append(name)
        for name,record in getattr(resumed,'_local_refiner_parked',{}).get('entries',{}).items():
            expected=slots.get(name)
            if 'latent_detail_refiner.' in name or expected is None:continue
            for key,value in expected.items():
                if torch.is_tensor(value):torch.testing.assert_close(record['state'][key],value,atol=0,rtol=0,msg=name)
                else:assert record['state'][key]==value
            observed.append(name)
        return result
    resumed.load_optimizer_state=inspect
    train(resumed,items,'latest',**args)
    assert observed and resumed._optimizer_update_step==baseline._optimizer_update_step
    assert resumed._ema_step_counter==baseline._ema_step_counter
    assert ('local_refiner' in recipe(resumed.config,resumed.transformer))==(action not in ('off','flatten'))
    if action=='resize':assert resumed.transformer.latent_detail_refiner.spec.width==8
    if action=='flatten':assert getattr(resumed.transformer,'_residual_unet_spec',None) is None


@pytest.mark.parametrize('action',['attach','off'])
def test_refiner_boundary_recipe_keeps_other_partition_settings_strict(tmp_path,action):
    test_partition_refiner_boundary_lifecycle_preserves_shared_moments(tmp_path,False,action,corrupt=True)
