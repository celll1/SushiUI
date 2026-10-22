"""Folded MOSS ReLoRA owns middle targets and preserves full inference exports."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image import training_depth as depth
import moss_image_relora_accumulation_test as accumulation

OPTIONS=dict(blockskip_enable=True,blockskip_front=1,blockskip_back=1)


def install_fixture(monkeypatch,*,packed=False,spans=(1,1),extra=None):
    from moss_image_training_public_test import package
    from moss_image_relora_materialization_test import source
    source_fn=source if packed else package
    monkeypatch.setattr(accumulation,'saved_components',source_fn)
    original=accumulation.owner;owners=[]
    def owner(*args,**kwargs):
        trainer=original(*args,**kwargs);front,back=spans;end=len(trainer.transformer.layers)-back
        frozen={index:{key:value.detach().clone() for key,value in layer.state_dict().items()}
            for index,layer in enumerate(trainer.transformer.layers) if not front<=index<end}
        for index in frozen:
            assert all(not parameter.requires_grad for parameter in trainer.transformer.layers[index].parameters())
            assert not any(hasattr(module,'lora_down') for module in trainer.transformer.layers[index].modules())
        converted=getattr(trainer,'_moss_relora_materialization',None)
        if converted is not None:
            for name in converted['targets']:
                if name.startswith('layers.'):assert front<=int(name.split('.')[1])<end
        owners.append((trainer,frozen));return trainer
    monkeypatch.setattr(accumulation,'owner',owner)
    config=dict(OPTIONS,blockskip_front=spans[0],blockskip_back=spans[1],**(extra or {}))
    if packed:config['full_finetune_dequantize_int8_base']=True
    return config,owners


def assert_frozen(owners):
    assert len(owners)==2
    for trainer,frozen in owners:
        ids={id(parameter) for group in trainer.optimizer.param_groups for parameter in group['params']}
        for index,state in frozen.items():
            layer=trainer.transformer.layers[index]
            assert not ids.intersection(id(parameter) for parameter in layer.parameters())
            for key,value in state.items():assert torch.equal(value,layer.state_dict()[key])
        assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4),(3,2,3)])
def test_actual_folded_relora_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint):
    config,owners=install_fixture(monkeypatch)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,extra=config)
    assert_frozen(owners)


@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,4)])
def test_packed_folded_targets_and_codes(tmp_path,monkeypatch,role,mnt,gas,checkpoint):
    config,owners=install_fixture(monkeypatch,packed=True)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,extra=config)
    assert_frozen(owners)
    for trainer,frozen in owners:
        assert any(value.dtype==torch.int8 for state in frozen.values() for value in state.values())


@pytest.mark.parametrize('spans',[(0,0),(0,1),(1,0)])
def test_zero_span_and_one_sided_folded_relora(tmp_path,monkeypatch,spans):
    config,owners=install_fixture(monkeypatch,spans=spans)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,4,extra=config)
    assert_frozen(owners)


def test_folded_relora_without_checkpointing(tmp_path,monkeypatch):
    config,owners=install_fixture(monkeypatch,extra={'gradient_checkpointing':False})
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,4,extra=config)
    assert_frozen(owners)


@pytest.mark.parametrize('spans',[(0,0),(0,1),(1,0),(1,1)])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_live_relora_factors_match_independent_folded_gradient(tmp_path,spans,checkpointing):
    from moss_image_training_public_test import package
    package(tmp_path)
    config=dict(OPTIONS,blockskip_front=spans[0],blockskip_back=spans[1],gradient_checkpointing=checkpointing)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','joint',gas=3,extra=config)
    model=trainer.transformer.train()
    with torch.no_grad():
        for layer in trainer.lora_layers.values():layer.lora_up.weight.normal_(std=.02)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    reference=deepcopy(model)
    image=torch.randn(2,8,2,3);time=torch.tensor([200.,600.]);text=torch.randn(2,5,256,requires_grad=True)
    other_text=text.detach().clone().requires_grad_();mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    native=model(image,time,text,mask).sample.detach()
    for index,layer in enumerate(reference.layers):
        if index<spans[0] or index>=4-spans[1]:
            forward=layer.forward
            def identity(value,rope,modulation,forward=forward,**kwargs):
                with torch.no_grad():teacher=forward(value,rope,modulation,**kwargs)
                return value-value.detach()+teacher
            layer.forward=identity
    with depth.training_forward(trainer):actual=model(image,time,text,mask).sample
    expected=reference(image,time,other_text,mask).sample
    torch.testing.assert_close(actual,native,atol=0,rtol=0)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(text.grad,other_text.grad,atol=1e-6,rtol=1e-5)
    expected_parameters=dict(reference.named_parameters())
    for name,left in model.named_parameters():
        right=expected_parameters[name]
        if right.grad is None:assert left.grad is None,name
        else:torch.testing.assert_close(left.grad,right.grad,atol=1e-6,rtol=1e-5,msg=name)
    assert depth._ACTIVE.get() is None


@pytest.mark.parametrize('unit',['steps','epochs'])
def test_public_folded_relora_create_edit_yaml(tmp_path,monkeypatch,unit):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',extra_training_options=dict(
        blockskip_enable=True,blockskip_front=0,blockskip_back=1,gradient_accumulation_steps=3,
        multi_noise_timesteps=2,relora_merge_unit=unit))


def test_epoch_folded_relora_pending_gradient_resume(tmp_path,monkeypatch):
    config,owners=install_fixture(monkeypatch)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,4,unit='epochs',extra=config)
    assert_frozen(owners)


def test_folded_previews_keep_full_network_and_resume(tmp_path,monkeypatch):
    from core.training.arch.moss_image import MossImageArchHandler
    config,owners=install_fixture(monkeypatch);sample=MossImageArchHandler.sample;train=accumulation.train
    calls=[]
    def preview(handler,trainer,ctx):
        assert depth._ACTIVE.get() is None
        order=[];hooks=[]
        for index,layer in enumerate(trainer.transformer.layers):
            def record(module,args,index=index):
                assert not torch.is_grad_enabled();order.append(index)
            hooks.append(layer.register_forward_pre_hook(record))
        try:result=sample(handler,trainer,ctx)
        finally:
            for hook in hooks:hook.remove()
        assert order==list(range(4))*ctx.num_inference_steps
        calls.append(result.size);return result
    def with_previews(trainer,data,resume=None,**options):
        options.update(sample_every_n_steps=2,sample_prompts=[dict(positive='cat')],sample_width=32,
            sample_height=32,sample_steps=2,sample_guidance_scale=1.,sample_image_format='png')
        return train(trainer,data,resume,**options)
    monkeypatch.setattr(MossImageArchHandler,'sample',preview);monkeypatch.setattr(accumulation,'train',with_previews)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,4,extra=config)
    assert_frozen(owners)
    assert calls and all(list((trainer.output_dir/'samples').glob('*.png')) for trainer,state in owners)


@pytest.mark.parametrize('role',['joint','text'])
@pytest.mark.parametrize('spans',[(0,1),(1,0),(0,0)])
def test_postmerge_resume_rejects_folded_span_changes(tmp_path,spans,role):
    from moss_image_training_public_test import package
    from moss_image_control_training_test import dataset,train
    package(tmp_path);data=dataset(tmp_path)
    initial=accumulation.owner(tmp_path,tmp_path/'run',role,gas=3,extra=OPTIONS)
    options=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=4,text_encoding_mode='onthefly_gpu')
    train(initial,data,**options)
    changed=dict(OPTIONS,blockskip_front=spans[0],blockskip_back=spans[1])
    with pytest.raises(ValueError,match='ownership|recipe|target'):
        resumed=accumulation.owner(tmp_path,initial.output_dir,role,gas=3,extra=changed,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=8))


@pytest.mark.parametrize('architecture',['anima','sdxl','flux2'])
def test_other_relora_architectures_still_refuse_before_load(tmp_path,monkeypatch,architecture):
    from core.model_loader import ModelLoader
    from moss_image_loader_test import saved_components
    from core.training.ops import anima_ops,flux2_ops
    saved_components(tmp_path)
    monkeypatch.setattr(ModelLoader,'detect_model_type',staticmethod(lambda *args:architecture))
    def forbidden(*args,**kwargs):raise AssertionError('foreign components must not load')
    for module in (anima_ops,flux2_ops):monkeypatch.setattr(module,'load_components',forbidden)
    with pytest.raises(ValueError,match='BlockSkip.*only for MOSS'):
        accumulation.owner(tmp_path,tmp_path/'run','joint',gas=3,extra=OPTIONS)



def test_served_blockskip_method_capabilities_agree_with_preload_contract():
    from api.arch_capabilities import training_feature_unsupported_reason
    assert training_feature_unsupported_reason('moss_image','dit_blockskip','relora') is None
    assert training_feature_unsupported_reason('moss_image','dit_blockskip','controlnet') is None
    from core.models.moss_image.training_options import preflight_training
    preflight_training(dict(blockskip_enable=True,blockskip_front=1,blockskip_back=1,
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,bucket_strategy='resize'),method='controlnet')
    for architecture in ('anima','ltx2'):
        assert training_feature_unsupported_reason(architecture,'dit_blockskip','relora')
        assert training_feature_unsupported_reason(architecture,'dit_blockskip','lora') is None


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','text','joint'])
def test_cumulative_folded_export_runs_full_original_source_and_releases(tmp_path,packed,role):
    from moss_image_training_public_test import package
    from moss_image_relora_materialization_test import source
    from moss_image_control_training_test import dataset,train
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    (source if packed else package)(tmp_path)
    options=dict(OPTIONS,full_finetune_dequantize_int8_base=packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run',role,gas=2,every=3,extra=options)
    train(trainer,dataset(tmp_path),num_epochs=4,total_steps=8,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=8,text_encoding_mode=trainer.config['text_encoding_mode'])
    assert trainer.merge_count==2 and any(layer.lora_up.weight.count_nonzero() for layer in trainer.lora_layers.values())
    path=next(trainer.output_dir.glob('*step_000008.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    frozen={name:{key:value.clone() for key,value in parts[name].state_dict().items()} for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for name in ('transformer','text_encoder'):parts[name].eval();getattr(trainer,name).eval()
        features,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
        expected,expected_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
        assert torch.equal(mask,expected_mask)
        torch.testing.assert_close(features,expected,atol=1e-5,rtol=1e-5)
        image=torch.randn(2,8,2,3);time=torch.tensor([200.,600.]);calls=[];hooks=[]
        for index,layer in enumerate(parts['transformer'].layers):
            hooks.append(layer.register_forward_pre_hook(lambda module,args,index=index:calls.append(index)))
        try:
            with torch.no_grad():
                actual=parts['transformer'](image,time,features,mask).sample
                reference=trainer.transformer(image,time,expected,expected_mask).sample
        finally:
            for hook in hooks:hook.remove()
        torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-5)
        assert calls==list(range(4))*2 and depth._ACTIVE.get() is None
    finally:session.release()
    for name,state in frozen.items():
        assert state.keys()==parts[name].state_dict().keys()
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
