"""Independent per-tile depth plans and straight-through/replay gradient oracles."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth
from core.models.moss_image.partition import execute,training_plan,Coordinates,recipe
from core.models.moss_image.repa import capture
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG
from moss_image_partition_test import owner,DropLinear


def options(kind):
    return dict(tread_enable=kind in ('tread','combined'),tread_drop_ratio=.5,tread_start_block=0,tread_end_block=2,
        block_skip_rate=.25 if kind in ('stochastic','combined') else 0.,block_skip_protect_start=0,block_skip_protect_end=3,
        blockskip_enable=kind=='folded',blockskip_front=1,blockskip_back=1,repa_enable=True,repa_align_depth=2)


def model(summary,dropout=False,dtype=torch.float32):
    value=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype).train()
    if dropout:
        original=value.layers[2].proj.ffn_up_gate
        replacement=DropLinear(original.in_features,original.out_features,bias=original.bias is not None).to(dtype)
        replacement.load_state_dict(original.state_dict());value.layers[2].proj.ffn_up_gate=replacement
    if summary:
        from core.models.moss_image.partition_global import configure_training,NAME
        from moss_image_partition_global_test import OPTIONS
        configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
        with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
    value._repa_tap_depth=2
    return value


def independent(value,states,times,text,mask,plan,kind,summary):
    context={};originals=[layer.forward for layer in value.layers]
    def wrapped(index):
        def forward(hidden,rope,modulation,**kwargs):
            original=originals[index]
            if kind=='folded' and index in (0,3):
                with torch.no_grad():teacher=original(hidden,rope,modulation,**kwargs)
                return (hidden-hidden.detach())+teacher
            if index==0 and context['kept'] is not None:
                context['full']=hidden
                context['indices']=torch.cat((context['kept'],torch.arange(context['count'],hidden.shape[1],device=hidden.device)))
                hidden=hidden[:,context['indices']];rope=rope[:,context['indices']]
            if index==1 and context['kept'] is not None:rope=rope[:,context['indices']]
            if index==3 and context['rate']:
                result=hidden if context['dropped'] else hidden+(original(hidden,rope,modulation,**kwargs)-hidden)/(1-context['rate'])
            else:result=original(hidden,rope,modulation,**kwargs)
            if index==1 and context['kept'] is not None:result=context['full'].clone().index_copy(1,context['indices'],result)
            return result
        return forward
    for index,layer in enumerate(value.layers):layer.forward=wrapped(index)
    output=torch.zeros_like(states,dtype=torch.float32);features=None
    try:
        for region in plan.regions:
            window,core,local=region.input,region.core,region.core_in_input
            count=window.height*window.width;rate=.25 if kind in ('stochastic','combined') else 0.
            dropped=bool(torch.rand(1)[0]<rate) if rate else False
            kept=torch.randperm(count)[:max(1,count-int(round(count*.5)))].sort().values if kind in ('tread','combined') and count>1 else None
            context.update(count=count,rate=rate,dropped=dropped,kept=kept)
            with capture(value,len(states),True):
                prediction=value(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                    partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=states) if summary else {})).sample.float()
            cropped=prediction[...,local.top:local.bottom,local.left:local.right]
            output=output+F.pad(cropped,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
            grid=value._repa_tap_out.reshape(len(states),window.height,window.width,-1).movedim(-1,1);value._repa_tap_out=None
            added=F.pad(grid[...,local.top:local.bottom,local.left:local.right],(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
            features=added if features is None else features+added
    finally:
        for layer,original in zip(value.layers,originals):layer.forward=original
    return output,features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('halo',[0,1])
def test_unequal_tiles_full_positions_repa_all_gradients_and_dropout_rng(kind,summary,dtype,checkpointing,halo):
    torch.manual_seed(39)
    value=model(summary,kind!='folded',dtype);reference=deepcopy(value);value.gradient_checkpointing=checkpointing
    trainer=owner(value,dict(options(kind),dit_partition_fixed_count=4,dit_partition_halo_tokens=halo))
    states=torch.randn(2,8,5,7,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    rng=torch.get_rng_state()
    with depth.training_forward(trainer),capture(value,2,True):actual=execute(trainer,states,times,text,mask)
    actual_features=value._repa_tap_out;value._repa_tap_out=None
    after=torch.get_rng_state();assert depth._ACTIVE.get() is None
    loss=lambda pred,features:pred.float().square().mean()+features.float().square().mean()*.01
    loss(actual,actual_features).backward();assert torch.equal(torch.get_rng_state(),after)
    torch.set_rng_state(rng)
    expected,features=independent(reference,*others,mask,training_plan(trainer,states),kind,summary)
    assert torch.equal(torch.get_rng_state(),after)
    loss(expected,features).backward()
    atol=.002 if dtype==torch.bfloat16 else 3e-6;rtol=.03 if dtype==torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    torch.testing.assert_close(actual_features,features,atol=atol,rtol=rtol)
    for left,right in zip((states,times,text),others):torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol,msg=name)
    assert len(trainer._moss_partition_last_receipt['depth_regions'])==4
    assert recipe(trainer.config,value)['training_depth']['plans']=='per-tile-shared-batch-outside-checkpoint'


def training_options(kind):
    from moss_image_partition_global_test import OPTIONS
    return {**OPTIONS,**options(kind),'repa_enable':False}


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,2),(2,4,8,2)])
def test_actual_partition_depth_pending_gradient_and_optimizer_continuation(tmp_path,monkeypatch,kind,method,mnt,gas,total,step):
    import moss_image_trainer_test as shared
    from moss_image_training_public_test import package
    import core.models.moss_image.partition as partition
    monkeypatch.setattr(shared,'saved_components',package)
    original=partition.execute;counts=[]
    def observe(trainer,*args,**kwargs):
        result=original(trainer,*args,**kwargs)
        receipt=trainer._moss_partition_last_receipt
        counts.append((len(receipt['regions']),len(receipt.get('depth_regions',[]))))
        return result
    monkeypatch.setattr(partition,'execute',observe)
    shared.test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,step,
        resolution=64,depth_options=training_options(kind))
    assert counts and set(counts)=={(2,2)}
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
def test_relora_partition_depth_merge_and_pending_continuation(tmp_path,monkeypatch,kind):
    import moss_image_relora_accumulation_test as shared
    from moss_image_training_public_test import package
    monkeypatch.setattr(shared,'saved_components',package)
    shared.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'dit',2,3,4,extra=training_options(kind))
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
def test_public_partition_depth_create_edit_yaml(tmp_path,monkeypatch,kind,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_training_public_test import package
    root=tmp_path/'source';root.mkdir();package(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=training_options(kind))


def test_single_cell_tiles_zero_route_and_disabled_transform_are_rng_exact():
    value=model(False);reference=deepcopy(value)
    config=dict(options('combined'),tread_drop_ratio=0.,block_skip_rate=0.,repa_enable=False)
    trainer=owner(value,dict(config,dit_partition_fixed_count=2,dit_partition_halo_tokens=0))
    states=torch.randn(2,8,1,2);times=torch.tensor([200.,600.]);text=torch.randn(2,5,16)
    before=torch.get_rng_state()
    with depth.training_forward(trainer):actual=execute(trainer,states,times,text,None)
    assert torch.equal(before,torch.get_rng_state()) and depth._ACTIVE.get() is None
    other=owner(reference,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=0))
    expected=execute(other,states,times,text,None)
    assert torch.equal(actual,expected) and torch.equal(before,torch.get_rng_state())
    assert all(row['kept_tokens'] is None for row in trainer._moss_partition_last_receipt['depth_regions'])


def test_partition_depth_cancel_clears_context_and_preview_stays_native(monkeypatch):
    value=model(True);trainer=owner(value,training_options('combined'))
    states=torch.randn(1,8,4,6);times=torch.tensor([300.]);text=torch.randn(1,5,16)
    original=value.layers[0].forward
    def fail(*args,**kwargs):raise RuntimeError('cancel tile')
    monkeypatch.setattr(value.layers[0],'forward',fail)
    with pytest.raises(RuntimeError,match='cancel tile'):
        with depth.training_forward(trainer):execute(trainer,states,times,text,None)
    assert depth._ACTIVE.get() is None
    monkeypatch.setattr(value.layers[0],'forward',original);value.eval()
    with torch.no_grad():
        baseline=value(states,times,text).sample
        with depth.training_forward(trainer):preview=value(states,times,text).sample
    assert torch.equal(baseline,preview) and depth._ACTIVE.get() is None


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
@pytest.mark.parametrize('method',['full','lora'])
def test_partition_depth_repa_pending_continuation(tmp_path,monkeypatch,kind,method):
    import moss_image_trainer_test as shared
    from moss_image_training_public_test import package
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from safetensors.torch import load_file
    stub_teacher(monkeypatch);monkeypatch.setattr(shared,'saved_components',package)
    config={**training_options(kind),**REPA,'repa_align_depth':2}
    shared.test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,2,4,8,2,
        resolution=64,depth_options=config)
    baseline=load_file(str(next((tmp_path/'baseline'/'run').glob('*step_000008.repa.safetensors'))))
    resumed=load_file(str(next((tmp_path/'resumed'/'run').glob('*step_000008.repa.safetensors'))))
    for key,value in baseline.items():torch.testing.assert_close(value,resumed[key],atol=1e-6,rtol=1e-6)
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('method',['full','lora','relora'])
@pytest.mark.parametrize('kind',['combined','folded'])
@pytest.mark.parametrize('packed',[False,True])
def test_live_qwen_packed_sources_frozen_spans_resume_and_full_generation(tmp_path,method,kind,packed):
    import shutil
    from moss_image_training_public_test import package
    from moss_image_relora_materialization_test import source
    from moss_image_unet_partition_test import training_owner,data,train
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    (source if packed else package)(tmp_path)
    config=dict(training_options(kind),full_finetune_dequantize_int8_base=packed and method!='lora',
        use_ema=method=='full',ema_decay=.7,ema_update_every=2,bundle_vae=True)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,text=True,extra=config)
    frozen={index:deepcopy(layer.state_dict()) for index,layer in enumerate(baseline.transformer.layers)
        if kind=='folded' and index in (0,3)}
    te=deepcopy(baseline.text_encoder.state_dict());items=data(tmp_path)
    train(baseline,items)
    assert any(not torch.equal(value,baseline.text_encoder.state_dict()[key]) for key,value in te.items())
    for index,state in frozen.items():
        for key,value in state.items():assert torch.equal(value,baseline.transformer.layers[index].state_dict()[key])
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,method,text=True,extra=config,resume='latest');train(resumed,items,'latest')
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    before=baseline.optimizer.state_dict()['state'];after=resumed.optimizer.state_dict()['state'];assert before.keys()==after.keys()
    for slot,state in before.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,after[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==after[slot][key]
    if method=='full':
        assert baseline._ema_step_counter==resumed._ema_step_counter
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    path=baseline.output_dir/'run_step_000006.safetensors'
    parts=load_components(path if method=='full' else tmp_path/'base',torch_dtype=torch.float32)
    session=None
    if method!='full':
        session=make_session(lambda path:path,lambda *a:None)
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    try:
        for name in ('transformer','text_encoder'):getattr(baseline,name).eval();parts[name].eval()
        expected,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5);assert torch.equal(mask,actual_mask)
        image=torch.randn(2,8,4,6);times=torch.tensor([200.,600.]);calls=[]
        hooks=[layer.register_forward_pre_hook(lambda module,args,index=index:calls.append(index)) for index,layer in enumerate(parts['transformer'].layers)]
        try:
            with torch.no_grad():
                prediction=parts['transformer'](image,times,actual,actual_mask).sample
                target=baseline.transformer(image,times,expected,mask).sample
        finally:
            for hook in hooks:hook.remove()
        if packed and method=='lora':
            from core.models.common.convrot_int8_linear import ConvRotInt8Linear
            modules=[module for root in (parts['transformer'],baseline.transformer) for module in root.modules() if isinstance(module,ConvRotInt8Linear)]
            flags=[module._force_dequant for module in modules]
            try:
                for module in modules:module._force_dequant=True
                with torch.no_grad():
                    decoded=parts['transformer'](image,times,expected,mask).sample
                    decoded_target=baseline.transformer(image,times,expected,mask).sample
                torch.testing.assert_close(decoded,decoded_target,atol=2e-5,rtol=2e-5)
            finally:
                for module,flag in zip(modules,flags):module._force_dequant=flag
        # FP32 branch accumulation can cross packed activation-quantization thresholds.
        tolerance=4e-4 if packed and method=='lora' else 2e-5
        torch.testing.assert_close(prediction,target,atol=tolerance,rtol=1e-3 if packed and method=='lora' else 2e-5)
        assert calls==list(range(4))*2 and depth._ACTIVE.get() is None
    finally:
        if session is not None:session.release()


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
def test_calibrated_flat_codec_partition_depth_continues_and_reloads(tmp_path,kind):
    import shutil
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import target_codec
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    package(tmp_path);target=target_codec(tmp_path,16,3);items=data(tmp_path)
    bootstrap=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'codec'/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bundle_vae=True,vae_swap_source='file:'+str(target),vae_swap_token_policy='target_native',
            vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128))
    train(bootstrap,items,total_steps=2,save_every_n_steps=2,base_resolutions=[64])
    path=bootstrap.output_dir/'run_step_000002.safetensors'
    config=dict(training_options(kind),bundle_vae=True)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run','full',model_path=path,extra=config)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=2,base_resolutions=[64])
    train(baseline,items,**args)
    assert baseline._moss_partition_last_receipt['format']=='moss-partition-codec-receipt-v1'
    assert len(baseline._moss_partition_last_receipt['depth_regions'])==2
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    resumed=training_owner(tmp_path,folder,'full',model_path=path,extra=config,resume='latest')
    train(resumed,items,'latest',**args)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    restored=load_components(baseline.output_dir/'run_step_000004.safetensors',torch_dtype=torch.float32)
    from core.models.moss_image.vae_alignment import latent_geometry
    channels,_=latent_geometry(restored['transformer'])
    with torch.no_grad():result=restored['transformer'](torch.randn(1,channels,4,6),torch.tensor([300.]),torch.randn(1,5,256)).sample
    assert result.shape==(1,channels,4,6) and torch.isfinite(result).all()


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
def test_partition_depth_keeps_unet_refusal_and_accepts_flat_refiner(kind):
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.partition import validate
    from core.models.moss_image.local_refiner import validate_options
    value=model(False)
    if kind=='stochastic':validate(training_options(kind),depth=4,source=topology(value,'residual'))
    else:
        with pytest.raises(ValueError,match='native topology'):validate(training_options(kind),depth=4,source=topology(value,'residual'))
    validate_options(dict(training_options(kind),training_method='full_finetune',latent_refiner='attach',bundle_vae=True))


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
def test_scheduled_png_preview_is_native_and_preserves_training_rng(tmp_path,monkeypatch,kind):
    from moss_image_training_public_test import package
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.arch.moss_image import MossImageArchHandler
    package(tmp_path);calls=[];original=MossImageArchHandler.sample
    def sample(self,trainer,ctx):
        assert depth._ACTIVE.get() is None
        before=torch.get_rng_state().clone();image=original(self,trainer,ctx)
        assert depth._ACTIVE.get() is None and torch.equal(before,torch.get_rng_state())
        calls.append(image.size);return image
    monkeypatch.setattr(MossImageArchHandler,'sample',sample)
    trainer=training_owner(tmp_path,tmp_path/'run','full',extra=training_options(kind))
    train(trainer,data(tmp_path),num_epochs=3,total_steps=2,save_every_n_steps=1,base_resolutions=[64],
        sample_every_n_steps=1,sample_prompts=[dict(positive='a cat')],sample_width=64,sample_height=64,
        sample_steps=2,sample_guidance_scale=1.,sample_image_format='png')
    assert len(calls)>=2 and all(size==(64,64) for size in calls)
    assert len(list((trainer.output_dir/'samples').glob('*.png')))==len(calls)


@pytest.mark.parametrize('kind',['tread','stochastic','combined','folded'])
def test_fresh_preserve_nd_depth_swap_refuses_before_weights(kind):
    from core.models.moss_image.training_options import preflight_training
    config=dict(training_options(kind),vae_swap_source='file:must-not-load.safetensors',vae_swap_token_policy='preserve_nd')
    if kind=='stochastic':preflight_training(config,method='full_finetune')
    else:
        with pytest.raises(ValueError,match='target_native codec policy'):preflight_training(config,method='full_finetune')
