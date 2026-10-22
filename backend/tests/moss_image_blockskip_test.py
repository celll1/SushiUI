"""MOSS folded joint-stream BlockSkip: independent straight-through oracle and lifecycle."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import training_depth as depth
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG,inputs

OPTIONS=dict(blockskip_enable=True,blockskip_front=0,blockskip_back=1)


@pytest.mark.parametrize('front,back',[(1,1),(0,1),(1,0),(0,0)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_full_joint_value_and_straight_through_gradient_oracle(front,back,dtype,checkpointing):
    torch.manual_seed(27)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype).train();reference=deepcopy(model)
    model.gradient_checkpointing=checkpointing
    image,time,text=inputs(batch=3);image=image.to(dtype);text=text.to(dtype)
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
    native=reference(image,time,text,mask).sample.detach()
    for index,layer in enumerate(reference.layers):
        if index<front or index>=4-back:
            original=layer.forward
            def frozen(value,rope,modulation,original=original,**kw):
                with torch.no_grad():teacher=original(value,rope,modulation,**kw)
                return (value-value.detach())+teacher
            layer.forward=frozen
    calls=[]
    for index,layer in enumerate(model.layers):
        layer.register_forward_pre_hook(lambda module,args,index=index:calls.append((index,torch.is_grad_enabled(),args[0].shape[1])))
    config=dict(OPTIONS,blockskip_front=front,blockskip_back=back)
    with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=config)):
        actual=model(image,time,text,mask).sample
    expected=reference(image,time,text,mask).sample
    torch.testing.assert_close(actual,native,atol=0,rtol=0)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    if front or back:
        assert [index for index,grad,tokens in calls if not grad]==list(range(4))*3
        assert [index for index,grad,tokens in calls if grad]==list(range(front,4-back))*3
        assert [tokens for index,grad,tokens in calls if index==0 and not grad]==[8,11,9]
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for (name,left),right in zip(model.named_parameters(),reference.parameters()):
        if right.grad is None:assert left.grad is None,name
        else:torch.testing.assert_close(left.grad,right.grad,atol=3e-5 if dtype==torch.bfloat16 else 1e-6,rtol=.03 if dtype==torch.bfloat16 else 1e-5,msg=name)
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,2)])
def test_saved_optimizer_and_weights_resume(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,depth_options=OPTIONS)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_public_create_edit_and_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


@pytest.mark.parametrize('packed',[False,True])
def test_lora_excludes_skipped_targets_and_preserves_codes(tmp_path,packed):
    from moss_image_adapter_test import base
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    model=base(tmp_path,packed).requires_grad_(False).train()
    owner=SimpleNamespace(transformer=model,device='cpu',config=OPTIONS,train_unet=True,
        train_text_encoder=False,unet_lr=.01,gradient_checkpointing=True)
    adapter=MossImageLoRAAdapter(owner,lora_rank=2,lora_alpha=2,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    assert not any(getattr(module,'lora_down',None) is not None for module in model.layers[1].modules())
    params=[p for layer in layers.values() for p in layer.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.01)
    codes={key:value.clone() for key,value in model.state_dict().items() if value.dtype==torch.int8}
    image,time,text=inputs()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with depth.training_forward(owner):loss=model(image,time,text).sample.square().mean()
        loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in params);optimizer.step()
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in codes.items())
    assert all(p.grad is None for p in model.layers[1].parameters())


def test_full_skipped_blocks_have_no_optimizer_parameters(tmp_path):
    from moss_image_loader_test import saved_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    saved_components(tmp_path)
    owner=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=OPTIONS)
    assert all(not p.requires_grad for p in owner.transformer.layers[1].parameters())
    groups=owner.adapter.arch_param_groups();ids={id(p) for group in groups for p in group['params']}
    assert not ids.intersection(id(p) for p in owner.transformer.layers[1].parameters())
    assert ids.intersection(id(p) for p in owner.transformer.layers[0].parameters())


@pytest.mark.parametrize('change',[dict(blockskip_front=-1),dict(blockskip_front=True),dict(blockskip_back=2),
    dict(tread_enable=True),dict(block_skip_rate=.1)])
def test_invalid_or_conflicting_options(change):
    with pytest.raises(ValueError):depth.validate(dict(OPTIONS,**change),2)


@pytest.mark.parametrize('method',['controlnet'])
def test_method_preload_refusal(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='DiT-BlockSkip'):
        preflight_training(dict(OPTIONS,controlnet_type='lllite',bucket_strategy='resize',
            crop_augment_enable=False,latent_encoding_mode='swap_onthefly'),method=method)


def test_repa_inside_only_and_recipe_backward_compatibility(tmp_path):
    for tap in (0,2):
        with pytest.raises(ValueError):depth.validate(dict(OPTIONS,blockskip_front=1,blockskip_back=1,repa_enable=True,repa_align_depth=tap),3)
    depth.validate(dict(OPTIONS,blockskip_front=1,blockskip_back=1,repa_enable=True,repa_align_depth=1),3)
    assert depth.recipe({}) is None
    from moss_image_training_depth_test import OPTIONS as prior
    assert depth.recipe(prior)['format']=='moss-training-depth-v1'
    assert 'blockskip_enable' not in depth.recipe(prior)
    assert depth.recipe(OPTIONS)['format']=='moss-training-depth-v2'

def test_repa_records_only_gradient_middle_not_teacher(tmp_path):
    from moss_image_crop_decode_test import fixture
    from moss_image_repa_test import configure
    from core.training.ops.moss_image_ops import train_step
    owner,ctx,noise=fixture(tmp_path,'cpu');owner.crop_decode_loss_enable=False;configure(owner)
    owner.config.update(OPTIONS,blockskip_front=1,blockskip_back=0)
    owner.repa_align_depth=1;owner.transformer._repa_tap_depth=1
    ctx.repa_pixels=torch.linspace(-1,1,3*3*16*24).reshape(3,3,16,24)
    loss,_,_=train_step(owner,ctx);loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in owner.repa_projector.parameters())
    assert all(p.grad is None for p in owner.transformer.layers[0].parameters())
    assert any(p.grad is not None for p in owner.transformer.layers[1].parameters())
    assert all(p.grad is None for p in owner.repa_encoder.parameters())
    assert owner.transformer._repa_tap_out is None


def test_folded_failure_restores_full_forward_context(monkeypatch):
    model=MOSSImageTransformer(**CONFIG).train();image,time,text=inputs()
    expected=model(image,time,text).sample.detach();original=model.layers[0].forward
    def fail(*a,**k):raise RuntimeError('cancel folded pass')
    monkeypatch.setattr(model.layers[0],'forward',fail)
    with pytest.raises(RuntimeError,match='cancel folded'):
        with depth.training_forward(SimpleNamespace(transformer=model,device='cpu',config=OPTIONS)):
            model(image,time,text)
    assert depth._ACTIVE.get() is None and torch.is_grad_enabled()
    monkeypatch.setattr(model.layers[0],'forward',original)
    assert torch.equal(model(image,time,text).sample,expected)


def test_native_preview_uses_all_blocks_without_teacher_pass(tmp_path,monkeypatch):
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
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(OPTIONS,seed=17))
    owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_image_format='png',sample_prompts=[dict(positive='cat')],sample_width=32,
        sample_height=32,sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    assert calls and list((owner.output_dir/'samples').glob('*.png'))


def test_depth_capabilities_do_not_leave_hidden_active_flags_on_foreign_models():
    from api.arch_capabilities import training_feature_unsupported_reason
    for feature in ('token_routing','stochastic_depth','dit_blockskip'):
        assert training_feature_unsupported_reason('sdxl',feature,'lora')
        assert training_feature_unsupported_reason('qwen_image_21',feature,'lora')
        assert training_feature_unsupported_reason('moss_image',feature,'lora') is None
    assert training_feature_unsupported_reason('moss_image','dit_blockskip','relora') is None
    assert training_feature_unsupported_reason('moss_image','dit_blockskip','controlnet')
    assert training_feature_unsupported_reason('anima','dit_blockskip','lora') is None
    assert training_feature_unsupported_reason('ltx2','token_routing','lora') is None

@pytest.mark.parametrize('algorithm,decompose',[('loha',False),('lokr',False),('lora',True)])
def test_extended_adapter_blockskip_continuation(tmp_path,monkeypatch,algorithm,decompose):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',1,1,4,2,
        algorithm=algorithm,decompose=decompose,depth_options=OPTIONS)
