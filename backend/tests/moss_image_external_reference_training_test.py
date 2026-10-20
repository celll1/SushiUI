"""Frozen SigLIP2 prefixes reach real MOSS reference losses and buffers."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from core.models.moss_image import reference_training as refs
from core.models.moss_image.external_reference import FORMAT
from core.models.moss_image.external_artifact import current
from moss_image_external_asset_test import owned_base,strip_base,reference_params
from moss_image_reference_training_test import owner
from moss_image_control_training_test import train,dataset
from moss_image_reference_generation_test import manager_for
from core.models.moss_image.loader import load_components


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('mode',['onthefly_gpu','pre_encoded_cache','swap_onthefly','cpu_prefetch'])
def test_real_external_reference_training_modes(tmp_path,monkeypatch,method,mode):
    _,original,_=owned_base(tmp_path,monkeypatch)
    data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',method,use_reference_images=True,text_encoding_mode=mode)
    before={key:value.detach().clone() for key,value in original.state_dict_for_save().items()}
    calls=[]
    import core.models.moss_image.external_reference as external
    encode=external.encode
    def observe(*args,**kwargs):
        result=encode(*args,**kwargs);calls.append(result[0].detach().clone());return result
    monkeypatch.setattr(external,'encode',observe)
    train(trainer,data,total_steps=4,use_reference_images=True,text_encoding_mode=mode)
    assert calls and refs.stable_recipe(trainer)['format']==FORMAT
    vision=current(trainer)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in vision.parameters())
    for key,value in before.items():torch.testing.assert_close(value,vision.state_dict_for_save()[key],atol=0,rtol=0)
    assert trainer._optimizer_update_step==4
    checkpoint=next(trainer.output_dir.glob('*step_000004.safetensors'))
    with safe_open(str(checkpoint),framework='pt') as handle:assert refs.read(handle.metadata())==refs.stable_recipe(trainer)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_language_updates_with_frozen_external_references(tmp_path,monkeypatch,method):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,use_reference_images=True)
    before=deepcopy(trainer.text_encoder.state_dict())
    train(trainer,dataset(tmp_path),total_steps=2,use_reference_images=True,text_encoding_mode='onthefly_gpu')
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())
    assert all(parameter.grad is None for parameter in current(trainer).parameters())


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('mode',['onthefly_gpu','cpu_prefetch'])
def test_pending_external_reference_continuation_and_generation(tmp_path,monkeypatch,method,mode):
    _,vision,file=owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        use_reference_images=True,text_encoding_mode=mode)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,use_reference_images=True,text_encoding_mode=mode)
    train(baseline,data,**options)
    source=next(baseline.output_dir.glob('*step_000004.safetensors'))
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000004*'):shutil.copy2(item,destination/item.name)
    checkpoint=destination/source.name;strip_base(file)
    resumed=owner(tmp_path,destination,method,resume='latest',model_path=checkpoint if method=='full_finetune' else None,
        use_reference_images=True,text_encoding_mode=mode,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    train(resumed,data,'latest',**options)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    for name in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        expected=getattr(baseline,name).state_dict();actual=getattr(resumed,name).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    final=next(resumed.output_dir.glob('*step_000006.safetensors'))
    parts=load_components(final if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path);extra={}
    if method=='controlnet':
        config=dict(model_path=str(final),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(48,32),'gray'))])
    elif method!='full_finetune':extra=dict(loras=[dict(path=str(final))])
    values=reference_params(**extra);assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==vision._moss_external_record['state_sha256']


def test_null_exposures_processor_and_weight_mutation_refusal(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True)
    refs.configure(trainer,[data],True)
    positive,mask=refs.encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=False)
    null,nullmask=refs.encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=False,cfg_null=True)
    from core.models.moss_image.conditioning import encode_prompts
    expected,expected_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[''],device='cpu',max_sequence_length=128)
    torch.testing.assert_close(null,expected,atol=0,rtol=0);assert torch.equal(nullmask,expected_mask[0])
    assert positive.shape[1]>null.shape[1]
    vision=current(trainer)
    with torch.no_grad():vision.header_token.add_(1)
    with pytest.raises(ValueError,match='weights changed'):refs.stable_recipe(trainer)


@pytest.mark.parametrize('mode',['onthefly_gpu','cpu_prefetch'])
def test_external_reference_preview_restores_state_and_receipt(tmp_path,monkeypatch,mode):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True,text_encoding_mode=mode)
    train(trainer,data,total_steps=1,use_reference_images=True,text_encoding_mode=mode)
    rng=torch.get_rng_state().clone();vision=current(trainer);device=vision.device
    image=trainer.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17,
        reference_image_path=data.items[0]['reference_images'][0])
    assert image.size==(32,32) and torch.equal(rng,torch.get_rng_state()) and vision.device==device
    actual=image._moss_sampling_actual
    assert actual['external_references']['encoded'] and 'native_references' not in actual


def test_external_reference_pixels_change_features_and_preserve_pairing(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True)
    refs.configure(trainer,[data],True)
    first,_=refs.encode_item(trainer,data.items[0],data.unique_id,'same caption',requires_grad=False)
    second,_=refs.encode_item(trainer,data.items[1],data.unique_id,'same caption',requires_grad=False)
    assert first.shape==second.shape and not torch.equal(first,second)
    original=deepcopy(data.items[0])
    data.items[0]['reference_images']=data.items[1]['reference_images']
    with pytest.raises(ValueError,match='pairing'):
        refs.encode_item(trainer,data.items[0],data.unique_id,'same caption',requires_grad=False)
    data.items[0].update(original)
    Image.new('RGB',(48,32),'blue').save(data.items[0]['reference_images'][0])
    with pytest.raises(ValueError,match='content'):
        refs.encode_item(trainer,data.items[0],data.unique_id,'same caption',requires_grad=False,cfg_null=True)


def test_external_reference_processor_mutation_refuses(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True)
    refs.stable_recipe(trainer)
    current(trainer).processor.max_num_patches=8
    with pytest.raises(ValueError,match='processor changed'):refs.stable_recipe(trainer)


def test_external_reference_recipe_requires_owned_payload(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True)
    metadata=refs.metadata(trainer)
    from safetensors.torch import save_file
    from core.models.moss_image.external_artifact import inspect_source,split_payload
    target=tmp_path/'missing.safetensors'
    state={'unrelated':torch.ones(1)}
    save_file(state,str(target),metadata=metadata)
    with pytest.raises(ValueError,match='requires its owned VE payload'):inspect_source(target)
    with pytest.raises(ValueError,match='requires its owned VE payload'):split_payload(state,metadata)
