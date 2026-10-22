"""Shared native-block stochastic masks across U-Net grids and checkpoint replay."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth
from core.models.moss_image.partition import execute,training_plan,Coordinates
from core.models.moss_image.repa import capture
from moss_image_partition_test import owner,DropLinear
from moss_image_unet_partition_test import model

OPTIONS=dict(block_skip_rate=.25,block_skip_protect_start=2,block_skip_protect_end=3)
PROFILES=['residual','gated','parent','hybrid','hybrid_cpu','hybrid_recompute','parent_hybrid','nested','anisotropic']


def body(profile,summary,dtype):
    value=model(profile,summary).to(dtype)
    old=value.layers[2].proj.ffn_up_gate
    replacement=DropLinear(old.in_features,old.out_features,bias=old.bias is not None).to(dtype)
    replacement.load_state_dict(old.state_dict());value.layers[2].proj.ffn_up_gate=replacement
    value._repa_tap_depth=2
    return value


def independent(value,states,times,text,mask,plan,summary):
    output=torch.zeros_like(states,dtype=torch.float32);features=None;originals=[layer.forward for layer in value.layers]
    eligible=[i for i in range(len(value.layers)) if i!=2]
    for region in plan.regions:
        dropped=[False]*len(value.layers)
        for i,draw in zip(eligible,torch.rand(len(eligible))):dropped[i]=bool(draw<.25)
        def wrapped(index):
            original=originals[index];skip=dropped[index]
            def forward(hidden,*args,**kwargs):
                if skip:return hidden
                result=original(hidden,*args,**kwargs)
                return result if index==2 else hidden+(result-hidden)/.75
            return forward
        for i,layer in enumerate(value.layers):layer.forward=wrapped(i)
        window,core,local=region.input,region.core,region.core_in_input
        try:
            with capture(value,len(states),True) as tap:
                prediction=value(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                    partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=states) if summary else {})).sample.float()
            crop=prediction[...,local.top:local.bottom,local.left:local.right]
            output=output+F.pad(crop,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
            h,w=tap.grid;y=lambda n:n*h//window.height;x=lambda n:n*w//window.width
            grid=value._repa_tap_out.reshape(len(states),h,w,-1).movedim(-1,1);value._repa_tap_out=None
            crop=grid[...,y(local.top):y(local.bottom),x(local.left):x(local.right)]
            padded=F.pad(crop,(x(core.left),x(plan.full_width)-x(core.right),y(core.top),y(plan.full_height)-y(core.bottom)))
            features=padded if features is None else features+padded
        finally:
            for layer,original in zip(value.layers,originals):layer.forward=original
    return output,features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_independent_masks_all_resolution_gradients_rng_and_encoder_replay(profile,summary,dtype,checkpointing,partitioned,*,shape=(8,12)):
    from core.training.partition import PartitionBox
    torch.manual_seed(69)
    value=body(profile,summary,dtype)
    reference=body('hybrid' if profile in ('hybrid_cpu','hybrid_recompute') else profile,summary,dtype)
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=checkpointing
    config=dict(OPTIONS,repa_enable=True,repa_align_depth=2,dit_partition_training_enabled=partitioned,
        dit_partition_fixed_count=4,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=2)
    trainer=owner(value,config)
    states=torch.randn(2,8,*shape,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    if partitioned:plan=training_plan(trainer,states)
    else:
        box=PartitionBox(0,0,*shape);plan=SimpleNamespace(full_height=shape[0],full_width=shape[1],regions=[SimpleNamespace(input=box,core=box,core_in_input=box)])
    before=torch.get_rng_state()
    with depth.training_forward(trainer),capture(value,2,True):
        actual=execute(trainer,states,times,text,mask) if partitioned else value(states,times,text,mask).sample.float()
    features=value._repa_tap_out;value._repa_tap_out=None;after=torch.get_rng_state()
    loss=lambda pred,hidden:pred.float().square().mean()+hidden.float().square().mean()*.01
    loss(actual,features).backward()
    assert torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None
    torch.set_rng_state(before)
    expected,wanted=independent(reference,*others,mask,plan,summary)
    assert torch.equal(after,torch.get_rng_state())
    loss(expected,wanted).backward()
    atol=.003 if dtype==torch.bfloat16 else 4e-6;rtol=.04 if dtype==torch.bfloat16 else 3e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    torch.testing.assert_close(features,wanted,atol=atol,rtol=rtol)
    for left,right in zip((states,times,text),others):torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol,msg=name)
    if partitioned:assert len(trainer._moss_partition_last_receipt['depth_regions'])==4
    assert depth.unet_recipe(config,value)['format']=='moss-unet-stochastic-v1'


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid_recompute','parent_hybrid'])
@pytest.mark.parametrize('method',['full','lora','relora'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_pending_qwen_optimizer_and_native_reload(tmp_path,profile,method,packed,*,partitioned=True):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    torch.manual_seed(69)
    source(tmp_path,profile,packed=packed);items=data(tmp_path)
    config=dict(OPTIONS,dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned,
        gradient_accumulation_steps=3,full_finetune_dequantize_int8_base=packed and method!='lora',
        use_ema=method=='full',ema_decay=.7,ema_update_every=2,bundle_vae=True)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,text=True,extra=config)
    before_text=deepcopy(baseline.text_encoder.state_dict())
    frozen={}
    if OPTIONS.get('blockskip_enable'):
        lo,back=OPTIONS['blockskip_front'],OPTIONS['blockskip_back']
        for i,layer in enumerate(baseline.transformer.layers):
            if i<lo or i>=len(baseline.transformer.layers)-back:
                assert all(not p.requires_grad for p in layer.parameters())
                frozen[i]=deepcopy(layer.state_dict())
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128] if profile.startswith('parent') else [64],text_encoding_mode='onthefly_gpu')
    train(baseline,items,**args)
    assert any(not torch.equal(v,baseline.text_encoder.state_dict()[k]) for k,v in before_text.items())
    for i,state in frozen.items():
        for key,value in state.items():assert torch.equal(value,baseline.transformer.layers[i].state_dict()[key]),key
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients']
    if OPTIONS.get('block_skip_rate'):assert runtime['recipe']['unet_stochastic_depth']['format']=='moss-unet-stochastic-v1'
    if OPTIONS.get('tread_enable'):assert runtime['recipe']['unet_token_routing']['format']=='moss-unet-routing-v1'
    if OPTIONS.get('blockskip_enable'):assert runtime['recipe']['unet_folded_blockskip']['format']=='moss-unet-folded-v1'
    if partitioned:assert len(baseline._moss_partition_last_receipt['depth_regions'])==2
    if method=='relora':assert baseline._moss_relora_history
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,method,text=True,extra=config,resume='latest')
    train(resumed,items,'latest',**args)
    for component_name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,component_name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,component_name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    left=baseline.optimizer.state_dict()['state'];right=resumed.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for slot,entry in left.items():
        for key,value in entry.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,right[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==right[slot][key]
    if method=='full':
        assert baseline._ema_step_counter==resumed._ema_step_counter
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    path=baseline.output_dir/'run_step_000006.safetensors'
    parts=load_components(path if method=='full' else tmp_path/'base',torch_dtype=torch.float32)
    session=None
    if method!='full':
        session=make_session(lambda p:p,lambda *a:None)
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    try:
        for key in ('transformer','text_encoder'):getattr(baseline,key).eval();parts[key].eval()
        expected,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5);assert torch.equal(mask,actual_mask)
        image=torch.randn(2,8,8,8);times=torch.tensor([200.,600.]);calls=[]
        hooks=[layer.register_forward_pre_hook(lambda module,args,index=index:calls.append(index)) for index,layer in enumerate(parts['transformer'].layers)]
        try:
            with torch.no_grad():
                predicted=parts['transformer'](image,times,actual,actual_mask).sample
                target=baseline.transformer(image,times,expected,mask).sample
        finally:
            for hook in hooks:hook.remove()
        if packed and OPTIONS.get('blockskip_enable'):
            from core.models.common.convrot_int8_linear import ConvRotInt8Linear
            packed_modules=[m for owner in (baseline.transformer,parts['transformer']) for m in owner.modules() if isinstance(m,ConvRotInt8Linear)]
            flags=[m._force_dequant for m in packed_modules]
            try:
                for m in packed_modules:m._force_dequant=True
                with torch.no_grad():
                    decoded=parts['transformer'](image,times,actual,actual_mask).sample
                    decoded_target=baseline.transformer(image,times,expected,mask).sample
                torch.testing.assert_close(decoded,decoded_target,atol=2e-5,rtol=2e-5)
            finally:
                for m,flag in zip(packed_modules,flags):m._force_dequant=flag
        torch.testing.assert_close(predicted,target,atol=4e-4 if packed else 2e-5,rtol=1e-3 if packed else 2e-5)
        assert set(calls)==set(range(4)) and depth._ACTIVE.get() is None
    finally:
        if session is not None:session.unload([component(parts['transformer']),text_component(parts['text_encoder'])])


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('method',['full','lora','relora'])
def test_fullframe_pending_continuation_and_native_reload(tmp_path,profile,method):
    test_actual_pending_qwen_optimizer_and_native_reload(tmp_path,profile,method,False,partitioned=False)


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
def test_public_inherited_unet_stochastic_create_edit_yaml(tmp_path,monkeypatch,profile,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,profile)
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(GLOBAL,**OPTIONS))


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_unet_refiner_qwen_ema_codec_preview_generation(tmp_path,aligned,mode):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,aligned,mode,extra=OPTIONS)


@pytest.mark.parametrize('partitioned',[False,True])
def test_fresh_preserve_nd_codec_stochastic_pending_continuation(tmp_path,monkeypatch,partitioned):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    config=dict(GLOBAL,**OPTIONS,dit_partition_training_enabled=partitioned,dit_partition_global_adapter_enabled=partitioned)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,
        swap=True,resolution=128,depth_options=config,numerical_tolerance=1e-6)


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('caption_grad',[False,True])
def test_unet_refiner_all_gradients_match_independent_masked_canvas(profile,mode,caption_grad):
    from moss_image_local_refiner_grid_test import equip
    from moss_image_local_refiner_test import codec,pack,unpack
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.local_refiner import prepare_training,base_context
    torch.manual_seed(91)
    value=body(profile,True,torch.float32);reference=body('hybrid' if profile=='hybrid_recompute' else profile,True,torch.float32)
    for item in (value,reference):
        branch=equip(item,read_vae_declaration(native_metadata(codec())))
        with torch.no_grad():branch.out.weight.normal_(std=.03)
        item.local_refiner_training_mode=mode;prepare_training(item)
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=True
    states=torch.randn(2,8,8,12,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,requires_grad=caption_grad);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_(v.requires_grad) for v in (states,times,text)]
    trainer=owner(value,dict(OPTIONS,dit_partition_fixed_count=4,dit_partition_halo_tokens=1));plan=training_plan(trainer,states)
    before=torch.get_rng_state()
    with depth.training_forward(trainer):actual=execute(trainer,states,times,text,mask)
    after=torch.get_rng_state();actual.square().mean().backward()
    assert torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None
    branch=reference.latent_detail_refiner;captured=[]
    hook=reference.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    del reference.latent_detail_refiner
    torch.set_rng_state(before)
    try:
        with base_context(reference,conditioning_requires_grad=caption_grad):base,_=independent(reference,*others,mask,plan,True)
    finally:hook.remove();reference.add_module('latent_detail_refiner',branch)
    assert torch.equal(after,torch.get_rng_state())
    hidden=None
    for i,region in enumerate(plan.regions):
        window,core,local=region.input,region.core,region.core_in_input
        grid=torch.cat(captured[i*2:(i+1)*2]).reshape(2,window.height,window.width,-1).movedim(-1,1)
        cropped=grid[...,local.top:local.bottom,local.left:local.right]
        padded=F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
        hidden=padded if hidden is None else hidden+padded
    expected=pack(branch.predict(unpack(others[0]),unpack(base),hidden.movedim(1,-1),(others[1]/1000).reshape(2,1),checkpoint_blocks=False))
    expected.square().mean().backward();torch.testing.assert_close(actual,expected,atol=4e-6,rtol=3e-4)
    for left,right in zip((states,times,text),others):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=3e-4)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=3e-4,msg=name)


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_rational_parent_masks_keep_physical_gradients_and_replay_rng(monkeypatch,up,down,hybrid,checkpointing):
    from core.models.components.parent_grid import ParentGrid
    from core.models.moss_image.residual_unet import restore_topology
    import sys
    module=sys.modules[__name__];original=body
    def make(profile,summary,dtype):
        value=original('residual',False,dtype);spec=deepcopy(value._residual_unet_spec)
        spec['parent_grid']=ParentGrid(down*16,up*16).declaration();restore_topology(value,None)
        if hybrid:
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':value.config.dim})
        restore_topology(value,spec)
        if summary:
            from core.models.moss_image.partition_global import configure_training,NAME
            from moss_image_partition_global_test import OPTIONS as GLOBAL
            configure_training(SimpleNamespace(transformer=value,config=GLOBAL))
            with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
        return value
    monkeypatch.setattr(module,'body',make)
    test_independent_masks_all_resolution_gradients_rng_and_encoder_replay('parent',True,torch.float32,checkpointing,True,shape=(8*down,12*down))


@pytest.mark.parametrize('method',['full','lora','relora'])
def test_corrupt_unet_stochastic_recipe_refuses_before_model_update(tmp_path,method):
    import shutil
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'gated');items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=OPTIONS)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64])
    train(baseline,items,**args)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    state[RUNTIME_KEY]['recipe']['unet_stochastic_depth']['replay']='redraw-invalid'
    torch.save(state,path)
    resumed=training_owner(tmp_path,folder,method,extra=OPTIONS,resume='latest')
    before=deepcopy(resumed.transformer.state_dict())
    with pytest.raises(ValueError):train(resumed,items,'latest',**args)
    for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key


def test_zero_or_fully_protected_stochastic_masks_are_exact_and_cancel_unwinds(monkeypatch):
    value=body('hybrid_recompute',False,torch.float32);reference=body('hybrid',False,torch.float32)
    reference.load_state_dict(value.state_dict());value.eval();reference.eval()
    image=torch.randn(1,8,4,6);times=torch.tensor([300.]);text=torch.randn(1,5,16)
    with torch.no_grad():expected=reference(image,times,text).sample
    value.train();value.layers[2].eval()
    before=torch.get_rng_state()
    for config in [dict(OPTIONS,block_skip_rate=0.),dict(OPTIONS,block_skip_protect_start=0,block_skip_protect_end=4)]:
        with depth.training_forward(owner(value,config)),torch.no_grad():actual=value(image,times,text).sample
        assert torch.equal(actual,expected) and torch.equal(before,torch.get_rng_state())
    def cancel(*args,**kwargs):raise RuntimeError('cancel U-Net depth')
    monkeypatch.setattr(value.layers[2],'forward',cancel)
    with pytest.raises(RuntimeError,match='cancel U-Net depth'):
        with depth.training_forward(owner(value,OPTIONS)):value(image,times,text)
    assert depth._ACTIVE.get() is None


def test_frozen_hybrid_encoder_checkpoint_policy_without_depth():
    from moss_image_partition_refiner_test import test_prediction_and_all_gradients_match_full_refiner_after_independent_tiles
    test_prediction_and_all_gradients_match_full_refiner_after_independent_tiles('hybrid_recompute',True,'refiner_only')
