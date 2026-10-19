"""MOSS native training routing: independent joint-row/gradient oracles and continuation."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import training_depth as depth
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG, inputs

OPTIONS=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=0,tread_end_block=1,
    block_skip_rate=.25,block_skip_protect_start=0,block_skip_protect_end=1)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('dropped',[False,True])
def test_joint_row_rotary_and_all_gradient_oracle(monkeypatch,dtype,checkpointing,dropped):
    torch.manual_seed(17)
    model=MOSSImageTransformer(**CONFIG).to(dtype=dtype).train();reference=deepcopy(model)
    model.gradient_checkpointing=checkpointing
    image,time,text=inputs(batch=3);image=image.to(dtype);text=text.to(dtype)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
    kept=torch.tensor([0,2,5]);calls=[]
    monkeypatch.setattr(depth,'select_kept_indices',lambda *a:kept)
    monkeypatch.setattr(depth,'compute_skip_mask',lambda *a,**k:([False,dropped],[1]))
    original0=reference.layers[0].forward;original1=reference.layers[1].forward
    def route(value,rope,modulation,**kw):
        indices=torch.cat((kept,torch.arange(6,value.shape[1])))
        result=original0(value[:,indices],rope[:,indices],modulation,**kw)
        return value.clone().index_copy(1,indices,result)
    def stochastic(value,rope,modulation,**kw):
        return value if dropped else value+(original1(value,rope,modulation,**kw)-value)/.75
    reference.layers[0].forward=route;reference.layers[1].forward=stochastic
    for index,layer in enumerate(model.layers):
        layer.register_forward_pre_hook(lambda layer,args,index=index:calls.append((index,args[0].shape[1],args[1].detach().clone())))
    with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=OPTIONS)):
        actual=model(image,time,text,mask).sample
    expected=reference(image,time,text,mask).sample
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for (name,left),right in zip(model.named_parameters(),reference.parameters()):
        if right.grad is None:assert left.grad is None,name
        else:torch.testing.assert_close(left.grad,right.grad,atol=3e-5 if dtype==torch.bfloat16 else 1e-6,rtol=.03 if dtype==torch.bfloat16 else 1e-5,msg=name)
    assert [count for index,count,rope in calls[:(3 if dropped else 6)] if index==0]==[5,8,6]
    assert depth._ACTIVE.get() is None


def test_zero_ratio_exact_noop_and_preview_rng_cleanup():
    torch.manual_seed(29);model=MOSSImageTransformer(**CONFIG).train();image,time,text=inputs()
    expected=model(image,time,text).sample
    state=torch.get_rng_state().clone()
    with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=dict(OPTIONS,tread_drop_ratio=0,block_skip_rate=0))):
        actual=model(image,time,text).sample
    assert torch.equal(actual,expected) and torch.equal(state,torch.get_rng_state())
    assert torch.equal(model(image,time,text).sample,expected)
    with pytest.raises(RuntimeError):
        with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=OPTIONS)):
            raise RuntimeError('cancel')
    assert depth._ACTIVE.get() is None and torch.equal(model(image,time,text).sample,expected)


@pytest.mark.parametrize('bad',[dict(tread_drop_ratio=-.1),dict(tread_drop_ratio=1),dict(tread_end_block=0),
    dict(tread_end_block=3),dict(tread_start_block=True),dict(block_skip_rate=float('nan')),
    dict(block_skip_rate=.36),dict(block_skip_protect_end=3),dict(tread_enable=1)])
def test_invalid_active_options(bad):
    with pytest.raises(ValueError):depth.validate(dict(OPTIONS,**bad),2)


@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
def test_public_depth_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,2)])
def test_mutable_native_training_resume(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,depth_options=OPTIONS)


def test_repa_tap_after_restoration_keeps_student_and_projector_gradients(tmp_path):
    from moss_image_crop_decode_test import fixture
    from moss_image_repa_test import configure
    from core.training.ops.moss_image_ops import train_step
    owner,ctx,noise=fixture(tmp_path,'cpu');owner.crop_decode_loss_enable=False;configure(owner)
    owner.repa_align_depth=1;owner.transformer._repa_tap_depth=1
    owner.config.update(OPTIONS,block_skip_protect_start=1,block_skip_protect_end=2)
    ctx.repa_pixels=torch.linspace(-1,1,3*3*16*24).reshape(3,3,16,24)
    loss,_,_=train_step(owner,ctx);loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in owner.repa_projector.parameters())
    assert all(p.grad is None for p in owner.repa_encoder.parameters())
    assert owner.transformer._repa_tap_out is None

@pytest.mark.parametrize('tap',[0,1])
def test_repa_preflight_grid_and_drop_refusal(tap):
    values=dict(OPTIONS,repa_enable=True,repa_align_depth=tap)
    with pytest.raises(ValueError):depth.validate(values,2)


@pytest.mark.parametrize('changed',[False,True])
def test_runtime_recipe_matching_and_legacy_guard(changed):
    from core.training.arch.moss_image import MossImageArchHandler
    from core.training.checkpoint_runtime import queue_runtime,RUNTIME_KEY
    owner=SimpleNamespace(arch=MossImageArchHandler(),transformer=MOSSImageTransformer(**CONFIG),
        config=dict(OPTIONS),run_seed=17,run_seed_drawn=False,train_unet=True,train_text_encoder=False,training_method='full_finetune')
    runtime=dict(schema_version=1,contract='moss-image-v1',run_seed=17,gradient_accumulation_steps=1,
        torch_device='cpu',torch_cpu=torch.get_rng_state(),torch_cuda=None,numpy=None,python=None,gradients={},
        grad_scaler=None,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        latent_buffer=None,next_latent_swap_batch=0,recipe=owner.arch.training_runtime_recipe(owner))
    if changed:owner.config=dict(OPTIONS,tread_drop_ratio=.25)
    if changed:
        with pytest.raises(ValueError,match='recipe differs'):queue_runtime(owner,{RUNTIME_KEY:runtime})
    else:queue_runtime(owner,{RUNTIME_KEY:runtime})
    runtime.pop('recipe')
    with pytest.raises(ValueError,match='recipe differs'):queue_runtime(owner,{RUNTIME_KEY:runtime})
    owner.config={};queue_runtime(owner,{RUNTIME_KEY:runtime})

@pytest.mark.parametrize('checkpointing',[False,True])
def test_packed_adapter_gradients_keep_codes_and_full_inference(tmp_path,checkpointing):
    from moss_image_adapter_test import base
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    model=base(tmp_path,True).requires_grad_(False).train()
    owner=SimpleNamespace(transformer=model,device='cpu',config=OPTIONS,train_unet=True,
        train_text_encoder=False,unet_lr=.01,gradient_checkpointing=checkpointing)
    adapter=MossImageLoRAAdapter(owner,lora_rank=2,lora_alpha=2,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    parameters=[p for layer in layers.values() for p in layer.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=.01)
    codes={key:value.clone() for key,value in model.state_dict().items() if value.dtype==torch.int8}
    assert codes
    image,time,text=inputs()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with depth.training_forward(owner):loss=model(image,time,text).sample.square().mean()
        loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in parameters);optimizer.step()
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in codes.items())
    assert torch.isfinite(model(image,time,text).sample).all()


def test_postmerge_relora_depth_continuation(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_relora_postmerge_continuation
    test_relora_postmerge_continuation(tmp_path,monkeypatch,None,depth_options=OPTIONS)


@pytest.mark.parametrize('change',[dict(blocks_to_swap=1),dict(dit_rewiring_mode='configure')])
def test_public_preload_execution_boundary(change):
    from core.models.moss_image.training_options import preflight_training
    if 'blocks_to_swap' in change:
        with pytest.raises(ValueError):preflight_training(dict(OPTIONS,**change),method='lora')
    else:preflight_training(dict(OPTIONS,**change),method='lora')
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,controlnet_type='lllite'),method='controlnet')


@pytest.mark.parametrize('parent',[False,True])
def test_equipped_unet_tread_preload_acceptance(tmp_path,parent):
    from moss_image_control_training_test import equip_unet
    from core.models.moss_image.training_options import preflight_training
    equip_unet(tmp_path,parent=parent)
    preflight_training(dict(OPTIONS,base_model_path=str(tmp_path/'base')),method='lora')


def test_scheduled_full_preview_is_outside_training_context(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    from moss_image_control_training_test import dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.arch.moss_image import MossImageArchHandler
    saved_components(tmp_path);data=dataset(tmp_path);calls=[]
    original=MossImageArchHandler.sample
    def sample(self,trainer,ctx):
        assert depth._ACTIVE.get() is None
        result=original(self,trainer,ctx);calls.append(result.size);return result
    monkeypatch.setattr(MossImageArchHandler,'sample',sample)
    owner=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(OPTIONS,seed=17))
    owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[dict(positive='cat')],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    assert calls and all(size==(32,32) for size in calls)

def test_single_image_cell_does_not_exclude_inactive_route(monkeypatch):
    model=MOSSImageTransformer(**CONFIG).train();image,time,text=inputs();seen=[]
    original=depth.compute_skip_mask
    def record(*args,**kwargs):seen.append(kwargs['exclude']);return original(*args,**kwargs)
    monkeypatch.setattr(depth,'compute_skip_mask',record)
    with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=OPTIONS)):
        value=model(image[:,:,:1,:1],time,text).sample
    assert value.shape==(1,8,1,1) and seen==[None]


def test_invalid_rewiring_mode_remains_refused():
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,dit_rewiring_mode='off'),method='lora')


def test_control_method_switch_has_required_depth_values():
    from api.arch_capabilities import TRAINING_REQUIRED_VALUES
    values=TRAINING_REQUIRED_VALUES['moss_image']
    for key in ('tread_enable','block_skip_rate'):
        assert values[key]['value']==depth.D[key] and values[key]['methods']==['controlnet']
