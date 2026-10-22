"""Independent restored-grid depth/refiner composition and real Full continuation."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth
from core.models.moss_image.local_refiner import base_context,prepare_training
from core.models.moss_image.partition import execute,training_plan
from moss_image_partition_test import owner
from moss_image_partition_depth_test import model,options,training_options,independent as depth_oracle


def equipped(summary,kind,mode,dtype):
    from moss_image_local_refiner_grid_test import equip
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    value=model(summary,kind!='folded',dtype)
    branch=equip(value,read_vae_declaration(native_metadata(codec())))
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    value.local_refiner_training_mode=mode
    if kind=='folded':
        for i in (0,3):value.layers[i].requires_grad_(False)
    prepare_training(value)
    return value


def independent(value,states,times,text,mask,plan,kind,summary):
    from moss_image_local_refiner_test import pack,unpack
    branch=value.latent_detail_refiner;captured=[]
    hook=value.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    delattr(value,'latent_detail_refiner')
    try:
        with base_context(value,conditioning_requires_grad=text.requires_grad):
            prediction,_=depth_oracle(value,states,times,text,mask,plan,kind,summary)
    finally:
        hook.remove();value.add_module('latent_detail_refiner',branch)
    assert len(captured)==len(plan.regions)*len(states)
    features=None
    for index,region in enumerate(plan.regions):
        window,core,local=region.input,region.core,region.core_in_input
        grid=torch.cat(captured[index*len(states):(index+1)*len(states)]).reshape(len(states),window.height,window.width,-1).movedim(-1,1)
        cropped=grid[...,local.top:local.bottom,local.left:local.right]
        added=F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
        features=added if features is None else features+added
    return pack(branch.predict(unpack(states),unpack(prediction),features.movedim(1,-1),(times/1000).reshape(len(states),1),checkpoint_blocks=False))


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('caption_grad',[False,True])
def test_independent_depth_math_stitched_features_refiner_all_gradients_rng(kind,mode,summary,dtype,checkpointing,caption_grad,*,partitioned=True):
    torch.manual_seed(49)
    value=equipped(summary,kind,mode,dtype);reference=deepcopy(value)
    value.gradient_checkpointing=checkpointing
    trainer=owner(value,dict(options(kind),repa_enable=False,dit_partition_fixed_count=4,dit_partition_halo_tokens=1,dit_partition_training_enabled=partitioned))
    states=torch.randn(2,8,5,7,dtype=dtype,requires_grad=True)
    times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=caption_grad)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_(v.requires_grad) for v in (states,times,text)]
    before=torch.get_rng_state()
    with depth.training_forward(trainer):
        actual=execute(trainer,states,times,text,mask) if partitioned else value(states,times,text,mask).sample
    after=torch.get_rng_state()
    actual.float().square().mean().backward()
    assert torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None
    torch.set_rng_state(before)
    if partitioned:plan=training_plan(trainer,states)
    else:
        from core.training.partition import PartitionBox
        box=PartitionBox(0,0,states.shape[-2],states.shape[-1])
        plan=SimpleNamespace(full_height=box.height,full_width=box.width,
            regions=[SimpleNamespace(input=box,core=box,core_in_input=box)])
    expected=independent(reference,*others,mask,plan,kind,summary)
    assert torch.equal(after,torch.get_rng_state())
    expected.float().square().mean().backward()
    atol=.002 if dtype==torch.bfloat16 else 3e-6;rtol=.03 if dtype==torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    for left,right in zip((states,times,text),others):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol,msg=name)
    if partitioned:
        receipt=trainer._moss_partition_last_receipt
        assert len(receipt['depth_regions'])==4 and receipt['refiner_grid']==[5,7]
        if kind in ('tread','combined'):assert all(r['kept_tokens']<r['input_tokens'] for r in receipt['depth_regions'])
    if mode=='refiner_only':assert not value.training and value.latent_detail_refiner.training


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_full_pending_gradient_and_optimizer_continuation(tmp_path,monkeypatch,kind,mode,partitioned):
    import moss_image_trainer_test as shared
    from moss_image_training_public_test import package
    from moss_image_local_refiner_training_test import OPTIONS
    monkeypatch.setattr(shared,'saved_components',package)
    config=dict(training_options(kind),**OPTIONS,latent_refiner_training_mode=mode,
        dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned)
    shared.test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,
        resolution=64,refiner_options=config,numerical_tolerance=3e-6)
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_eval_preview_without_training_context_is_complete_and_rng_exact(kind,mode):
    value=equipped(True,kind,mode,torch.float32)
    states=torch.randn(1,8,4,6);times=torch.tensor([300.]);text=torch.randn(1,5,16)
    value.eval();before=torch.get_rng_state();calls=[]
    handles=[layer.register_forward_hook(lambda *args:calls.append(True)) for layer in value.layers]
    try:
        with torch.no_grad():
            expected=value(states,times,text).sample
            with depth.training_forward(owner(value,training_options(kind))):actual=value(states,times,text).sample
    finally:
        for hook in handles:hook.remove()
    assert len(calls)==8 and torch.equal(expected,actual) and torch.equal(before,torch.get_rng_state())
    assert depth._ACTIVE.get() is None


def flat_codec_source(root):
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import target_codec
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    root.mkdir(parents=True);package(root)
    target=target_codec(root,16,3)
    initial=training_owner(root,root/'codec'/'run','full',summary=False,extra=dict(
        dit_partition_training_enabled=False,vae_swap_source='file:'+str(target),vae_swap_token_policy='target_native',
        vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,bundle_vae=True))
    train(initial,data(root),total_steps=2,save_every_n_steps=2,base_resolutions=[128])
    assert initial.transformer.vae_latent_bridge.ready and not getattr(initial.transformer,'_residual_unet_spec',None)
    return initial.output_dir/'run_step_000002.safetensors'


@pytest.mark.parametrize('kind',['combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('aligned',[False,True])
def test_live_qwen_ema_codec_modes_resume_generation_and_png_preview(tmp_path,kind,mode,aligned):
    import shutil
    from moss_image_training_public_test import package
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.models.moss_image.loader import load_components
    if aligned:path=flat_codec_source(tmp_path/'source')
    else:
        package(tmp_path);path=tmp_path/'base'
    items=data(tmp_path)
    common=dict(training_options(kind),latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,
        use_ema=True,ema_decay=.7,ema_update_every=2)
    initial=training_owner(tmp_path,tmp_path/'initial'/'run','full',text=True,model_path=path,extra=common)
    train(initial,items,total_steps=2,save_every_n_steps=2,base_resolutions=[128],text_encoding_mode='onthefly_gpu')
    source=initial.output_dir/'run_step_000002.safetensors'
    config=dict(common,latent_refiner_training_mode=mode)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',text=True,model_path=source,extra=config)
    before={k:v.clone() for k,v in baseline.transformer.state_dict().items()}
    before_text=deepcopy(baseline.text_encoder.state_dict())
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        base_resolutions=[128],text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],
        sample_width=128,sample_height=128,sample_steps=2,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**args)
    changed={k for k,v in baseline.transformer.state_dict().items() if not torch.equal(v,before[k])}
    assert any(k.startswith('latent_detail_refiner.') for k in changed)==(mode!='base_only')
    assert any(not k.startswith('latent_detail_refiner.') for k in changed)==(mode!='refiner_only')
    assert any(not torch.equal(v,baseline.text_encoder.state_dict()[k]) for k,v in before_text.items())
    if kind=='folded':
        assert all(torch.equal(v,baseline.transformer.state_dict()[k]) for k,v in before.items() if k.startswith(('layers.0.','layers.3.')))
    assert len(baseline._moss_partition_last_receipt['depth_regions'])==2
    assert list(baseline.output_dir.glob('samples/*.png'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,'full',text=True,model_path=source,extra=config,resume='latest')
    train(resumed,items,'latest',**args)
    for component in ('transformer','text_encoder'):
        for key,value in getattr(baseline,component).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component).state_dict()[key],atol=3e-6,rtol=3e-6,msg=key)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state']
    assert left.keys()==right.keys()
    for slot,state in left.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[slot][key],atol=3e-6,rtol=3e-6)
            else:assert value==right[slot][key]
    assert baseline._ema_step_counter==resumed._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=3e-6,rtol=3e-6,msg=key)
    checkpoint=baseline.output_dir/'run_step_000006.safetensors'
    parts=load_components(checkpoint,torch_dtype=torch.float32)
    for key,value in baseline.transformer.state_dict().items():assert torch.equal(value,parts['transformer'].state_dict()[key]),key
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='depth-refined',source_type='checkpoint',source=str(checkpoint))
    calls=[];hooks=[layer.register_forward_hook(lambda *args:calls.append(True)) for layer in parts['transformer'].layers]
    try:images,_,_=manager.generate_txt2img(params(width=128,height=128,cfg_scale=1.))
    finally:
        for hook in hooks:hook.remove()
    assert images[0].size==(128,128) and len(calls)>=4 and len(calls)%4==0
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','base_only'])
def test_repa_refiner_depth_pending_projector_continuation(tmp_path,monkeypatch,kind,mode):
    import shutil
    from moss_image_training_public_test import package
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from safetensors.torch import load_file
    stub_teacher(monkeypatch);package(tmp_path);path=tmp_path/'base';items=data(tmp_path)
    initial={**training_options(kind),**REPA,'repa_align_depth':2,'latent_refiner':'attach','latent_refiner_width':6,'bundle_vae':True}
    if mode=='base_only':
        equipped=training_owner(tmp_path,tmp_path/'equipped'/'run','full',model_path=path,extra=initial)
        train(equipped,items,total_steps=2,base_resolutions=[64]);path=equipped.output_dir/'run_step_000002.safetensors'
    config=dict(initial,latent_refiner_training_mode=mode)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',model_path=path,extra=config)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,base_resolutions=[64])
    train(baseline,items,**args)
    receipt=baseline._moss_partition_last_receipt
    assert receipt['repa_grid']==receipt['refiner_grid']==receipt['full_shape'] and len(receipt['depth_regions'])==2
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,'full',model_path=path,extra=config,resume='latest')
    train(resumed,items,'latest',**args)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=3e-6,rtol=3e-6,msg=key)
    left=load_file(str(baseline.output_dir/'run_step_000004.repa.safetensors'))
    right=load_file(str(folder/'run_step_000004.repa.safetensors'))
    for key,value in left.items():torch.testing.assert_close(value,right[key],atol=3e-6,rtol=3e-6,msg=key)


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only'])
def test_public_refiner_depth_create_edit_and_yaml(tmp_path,monkeypatch,kind,mode):
    from moss_image_training_public_test import package,test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();package(root)
    config=dict(training_options(kind),latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,
        latent_refiner_training_mode=mode)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        model_path_override=str(root/'base'),extra_training_options=config)


def test_cancelled_refiner_depth_tile_unwinds_plan_and_conditioning_mode(monkeypatch):
    value=equipped(True,'combined','refiner_only',torch.float32)
    trainer=owner(value,dict(training_options('combined')))
    def fail(*args,**kwargs):raise RuntimeError('cancel refiner depth tile')
    monkeypatch.setattr(value.layers[0],'forward',fail)
    with pytest.raises(RuntimeError,match='cancel refiner depth tile'):
        with depth.training_forward(trainer):execute(trainer,torch.randn(1,8,4,6),torch.tensor([300.]),torch.randn(1,5,16,requires_grad=True),None)
    assert depth._ACTIVE.get() is None and not getattr(value,'_moss_refiner_conditioning_grad',False)


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('caption_grad',[False,True])
def test_fullframe_depth_refiner_matches_independent_complete_grid(kind,mode,caption_grad):
    test_independent_depth_math_stitched_features_refiner_all_gradients_rng(kind,mode,False,torch.float32,True,caption_grad,partitioned=False)
