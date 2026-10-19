"""Native image-conditioned training, immutable sources and exact CPU continuation."""
from copy import deepcopy
from pathlib import Path
import shutil
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from moss_image_reference_generation_test import equipped
from moss_image_control_training_test import dataset,train
from core.models.moss_image import reference_training as refs


def owner(root,folder,method='lora',*,text=False,resume=None,dtype='fp32',model_path=None,**options):
    config=dict(seed=17,use_reference_images=True,text_encoding_mode='onthefly_gpu',
        latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,gradient_checkpointing=True,
        cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True)
    config.update(options)
    common=dict(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',weight_dtype=dtype,
        training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':
        from core.training.controlnet_trainer import ControlNetTrainer
        return ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,
            controlnet_pretrained_path=config.get('controlnet_pretrained_path'),
            condition_preprocessors=config.get('condition_preprocessors'),train_text_encoder=text)
    if method=='full_finetune':
        from core.training.full_parameter_trainer import FullParameterTrainer
        return FullParameterTrainer(**common,train_unet=True,train_text_encoder=text,output_dtype='fp32')
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    cls=LoRATrainer if method=='lora' else ReLoRATrainer
    return cls(**common,train_text_encoder=text,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        **({} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)))


def run(trainer,data,resume=None,**changes):
    train(trainer,data,resume,text_encoding_mode='onthefly_gpu',use_reference_images=True,**changes)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('text',[False,True])
def test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text,ema=False):
    equipped(tmp_path);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,text=text,use_ema=ema)
    before=deepcopy(baseline.text_encoder.visual.state_dict())
    owned=[parameter for module in (baseline.transformer,baseline.text_encoder,getattr(baseline,'controlnet',None)) if module is not None for parameter in module.parameters() if parameter.requires_grad]
    initial=[parameter.detach().clone() for parameter in owned]
    import core.models.moss_image.conditioning as conditioning
    original=conditioning.encode_prompts;calls=[]
    def observe(*args,**kwargs):
        result=original(*args,**kwargs)
        if kwargs.get('reference_images'):calls.append(result[0].detach().clone())
        return result
    monkeypatch.setattr(conditioning,'encode_prompts',observe)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=1)
    run(baseline,data,**options)
    assert calls and any(not torch.equal(value,parameter) for value,parameter in zip(initial,owned))
    assert all(torch.equal(value,baseline.text_encoder.visual.state_dict()[key]) for key,value in before.items())
    files=[path for path in baseline.output_dir.glob('*step_000002.safetensors') if '_ema_' not in path.name]
    assert len(files)==1
    with safe_open(str(files[0]),framework='pt',device='cpu') as handle:
        record=refs.read(handle.metadata())
    assert record==refs.stable_recipe(baseline)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    source=destination/files[0].name if method=='full_finetune' else None
    # Full weights restore through the saved model path; optimizer resumes from its sibling.
    if source is not None:
        from core.training.full_parameter_trainer import FullParameterTrainer
        resumed=FullParameterTrainer(model_path=str(source),output_dir=str(destination),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',output_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            train_unet=True,train_text_encoder=text,resume_from_checkpoint='latest',train_config=dict(baseline.config))
    else:resumed=owner(tmp_path,destination,method,text=text,resume='latest',use_ema=ema)
    run(resumed,data,'latest',**options)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    targets=['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else [])
    for target in targets:
        expected=getattr(baseline,target).state_dict();actual=getattr(resumed,target).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    assert expected or method=='relora' and baseline._moss_relora_history
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    if ema:
        assert baseline._ema_step_counter==resumed._ema_step_counter
        assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    assert not torch.cuda.is_initialized()


def test_reference_content_pairing_null_and_processor_contract(tmp_path):
    equipped(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run')
    refs.configure(trainer,[data],True)
    item=data.items[0]
    empty,mask=refs.encode_item(trainer,item,data.unique_id,'',requires_grad=False)
    null,null_mask=refs.encode_item(trainer,item,data.unique_id,'',requires_grad=False,cfg_null=True)
    assert mask.sum()>null_mask.sum() and empty.shape!=null.shape
    original=deepcopy(item)
    item['reference_images']=data.items[1]['reference_images']
    with pytest.raises(ValueError,match='pairing'):refs.encode_item(trainer,item,data.unique_id,'a cat',requires_grad=False)
    item.update(original)
    Image.new('RGB',(48,32),'blue').save(item['reference_images'][0])
    with pytest.raises(ValueError,match='content'):refs.encode_item(trainer,item,data.unique_id,'a cat',requires_grad=False,cfg_null=True)
    refs.validate_resume(trainer,refs.metadata(trainer))
    with pytest.raises(ValueError,match='same reference'):refs.validate_resume(trainer,{})
    refs.validate_resume(trainer,{},initializing=True)


@pytest.mark.parametrize('change',[dict(text_encoding_mode='swap_onthefly',train_text_encoder=True),dict(text_encoding_mode='cpu_prefetch',train_text_encoder=True),
    dict(text_encoding_mode='pre_encoded_cache',train_text_encoder=True),dict(danbooru_aug_enable=True),dict(resume_dataset_change_policy='rebase_remaining')])
def test_reference_modes_refuse_before_model_load(change):
    with pytest.raises(ValueError):refs.validate_config({**dict(use_reference_images=True,text_encoding_mode='onthefly_gpu'),**change})


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_reference_job_create_edit_and_yaml(tmp_path,monkeypatch,method):
    equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    process,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(use_reference_images=True,text_encoding_mode='onthefly_gpu'),return_config=True)
    assert config['use_reference_images'] is True
    from api.arch_capabilities import TRAINING_FEATURE_UNSUPPORTED,TRAINING_FEATURE_ADVISORY
    assert 'reference_images' not in TRAINING_FEATURE_UNSUPPORTED.get('moss_image',{})
    assert TRAINING_FEATURE_ADVISORY['moss_image']['reference_images']['level']=='experimental'


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_native_reference_preview_branches_and_restoration(tmp_path,monkeypatch,method):
    equipped(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method)
    import core.models.moss_image.training_sampling as sampling
    original=sampling.encode_prompts;branches=[]
    def observe(*args,**kwargs):
        branches.append(bool(kwargs.get('reference_images')));return original(*args,**kwargs)
    monkeypatch.setattr(sampling,'encode_prompts',observe)
    modules=(trainer.transformer,trainer.text_encoder,trainer.vae)+(() if method=='lora' else (trainer.controlnet,))
    modes=[(child,child.training) for module in modules for child in module.modules()]
    rng=torch.get_rng_state().clone();position=trainer.text_encoder.rope_deltas
    options=dict(prompt='a cat',negative_prompt='a',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17,
        reference_image_path=data.items[0]['reference_images'][0],nag_enable=True,nag_scale=2.,nag_alpha=.2,
        **({} if method=='lora' else dict(condition_image_path=data.items[1]['reference_images'][0])))
    image=trainer.generate_sample(**options)
    assert branches==[True,False,False]
    assert image._moss_sampling_actual['native_references']['images'][0]['width']==48
    assert torch.equal(rng,torch.get_rng_state()) and trainer.text_encoder.rope_deltas is position
    assert all(child.training==mode for child,mode in modes)
    def cancel(*args):raise RuntimeError('cancel reference preview')
    with pytest.raises(RuntimeError,match='cancel reference preview'):
        trainer.generate_sample(**options,step_progress_callback=cancel)
    assert torch.equal(rng,torch.get_rng_state()) and trainer.text_encoder.rope_deltas is position
    assert all(child.training==mode for child,mode in modes)


def test_ordered_mixed_references_and_null_match_native_encoding(tmp_path):
    equipped(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run',text=True,cfg_uncond_drop_rate=0.)
    first,second=data.items
    first['reference_images']+=second['reference_images'];second['reference_images']=[]
    refs.configure(trainer,[data],True)
    original=deepcopy(first)
    left,left_mask=refs.encode_item(trainer,first,data.unique_id,'a cat',requires_grad=True)
    left.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in trainer.text_encoder.parameters() if p.requires_grad)
    assert all(p.grad is None for p in trainer.text_encoder.visual.parameters())
    from core.models.moss_image.conditioning import encode_prompts
    images,_=refs.load_images(refs.paths(first));processor,_=refs._processor(trainer)
    expected,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',
        max_sequence_length=128,reference_images=[images],processor=processor)
    torch.testing.assert_close(left,expected,atol=0,rtol=0);assert torch.equal(left_mask,mask[0])
    blank,blank_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[''],device='cpu',max_sequence_length=128)
    null,null_mask=refs.encode_item(trainer,first,data.unique_id,'a cat',requires_grad=False,cfg_null=True)
    torch.testing.assert_close(null,blank,atol=0,rtol=0);assert torch.equal(null_mask,blank_mask[0])
    plain,plain_mask=refs.encode_item(trainer,second,data.unique_id,'',requires_grad=False)
    torch.testing.assert_close(plain,blank,atol=0,rtol=0);assert torch.equal(plain_mask,blank_mask[0])
    first['reference_images'].reverse()
    with pytest.raises(ValueError,match='pairing'):refs.encode_item(trainer,first,data.unique_id,'a cat',requires_grad=False)
    first.update(original)
    recipe=refs.recipe(trainer);refs.configure(trainer,[data],True)
    assert recipe==refs.recipe(trainer)
    Image.new('RGB',(48,32),'purple').save(first['reference_images'][0])
    refs.configure(trainer,[data],True)
    with pytest.raises(ValueError,match='source manifest'):
        trainer.arch.validate_training_runtime_recipe(trainer,dict(native_references=recipe),dict(native_references=refs.recipe(trainer)))


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_trained_artifact_reference_generation_checks_processor(tmp_path,method):
    from core.models.moss_image.loader import load_components
    from moss_image_reference_generation_test import manager_for,images
    from moss_image_generation_backend_test import params
    from safetensors.torch import load_file,save_file
    equipped(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method,cfg_uncond_drop_rate=0.)
    run(trainer,data,total_steps=1)
    checkpoint=next(trainer.output_dir.glob('*step_000001.safetensors'))
    base=checkpoint if method=='full_finetune' else tmp_path/'base'
    parts=load_components(base,torch_dtype=torch.float32);manager=manager_for(parts,tmp_path)
    loras=[] if method=='full_finetune' else [dict(path=str(checkpoint))]
    values=params(ref_images=images(),loras=loras,moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    assert manager.generate_txt2img(values)[0]
    baseline={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    if method=='full_finetune':parts['reference_training_recipe']['processor_sha256']='0'*64
    else:
        with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        record=refs.read(metadata);record['processor_sha256']='0'*64
        import json
        metadata[refs.KEY]=json.dumps(record)
        bad=tmp_path/'bad.safetensors';save_file(load_file(str(checkpoint)),str(bad),metadata=metadata)
        values['loras']=[dict(path=str(bad))]
    with pytest.raises(Exception,match='processor used'):manager.generate_txt2img(values)
    for target,state in baseline.items():
        assert all(torch.equal(value,parts[target].state_dict()[key]) for key,value in state.items())
    assert not torch.cuda.is_initialized()


def test_missing_reference_processor_fails_without_component_load(tmp_path,monkeypatch):
    _,_,folder,_=equipped(tmp_path)
    (folder/'preprocessor_config.json').unlink()
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises((ValueError,OSError)):
        preflight_training(dict(model_path=str(tmp_path/'base'),use_reference_images=True,text_encoding_mode='onthefly_gpu'),method='lora')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_packed_qwen_reference_training_with_native_unet(tmp_path,monkeypatch,method,dtype):
    parts,_,_,_=equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:parts)
    from moss_image_control_training_test import equip_unet
    equip_unet(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path)
    data=dataset(tmp_path)
    if method=='relora' and dtype=='bf16':
        with pytest.raises(ValueError,match='training_dtype=fp32'):
            owner(tmp_path,tmp_path/'run',method,dtype=dtype)
        return
    trainer=owner(tmp_path,tmp_path/'run',method,text=method in ('lora','controlnet'),dtype=dtype,cfg_uncond_drop_rate=0.)
    codes={key:value.clone() for key,value in trainer.text_encoder.state_dict().items() if value.dtype==torch.int8}
    assert codes
    run(trainer,data,total_steps=2)
    assert trainer._optimizer_update_step==2
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in codes.items())
    assert all(parameter.grad is None for parameter in trainer.text_encoder.visual.parameters())
    assert refs.read(next_metadata(trainer))==refs.stable_recipe(trainer)


def next_metadata(trainer):
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:return handle.metadata()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_live_reference_ema_pending_continuation(tmp_path,monkeypatch,method):
    test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,True,ema=True)


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_scheduled_reference_preview_png_receipt(tmp_path,method):
    import json
    equipped(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method)
    reference=data.items[0]['reference_images'][0]
    prompt=dict(positive='a cat',reference_image_path=reference,
        **({} if method=='lora' else dict(condition_image_path=reference)))
    run(trainer,data,total_steps=1,sample_every_n_steps=1,sample_width=32,sample_height=32,sample_steps=2,
        sample_guidance_scale=1.,sample_prompts=[prompt],sample_image_format='png')
    files=list((trainer.output_dir/'samples').glob('*.png'))
    assert files
    for file in files:
        with Image.open(file) as image:receipt=json.loads(image.info['moss_image_sampling_actual'])
        assert receipt['native_references']['format']=='qwen-native-images-v1'
        assert receipt['native_references']['branches']==['positive']
        assert receipt['native_references']['processor']['processor_sha256']==refs.stable_recipe(trainer)['processor_sha256']


def test_missing_processor_is_public_validation_error_before_weights(tmp_path,monkeypatch):
    import asyncio,httpx
    from fastapi import FastAPI
    from api import routes
    import core.models.moss_image.loader as loader
    _,_,folder,_=equipped(tmp_path);(folder/'preprocessor_config.json').unlink()
    def forbidden(*args,**kwargs):raise AssertionError('weights must not load')
    monkeypatch.setattr(loader,'load_components',forbidden)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    def database():yield None
    app.dependency_overrides[routes.get_training_db]=database
    app.dependency_overrides[routes.get_datasets_db]=database
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/training/runs',json=dict(base_model_path=str(tmp_path/'base'),
                training_method='lora',use_reference_images=True,text_encoding_mode='onthefly_gpu',dataset_configs=[dict(dataset_id=1)]))
    response=asyncio.run(request())
    assert response.status_code==422 and 'reference_processor' in response.text


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_text_only_descendant_retains_reference_generation_contract(tmp_path,method):
    equipped(tmp_path);data=dataset(tmp_path)
    seed=owner(tmp_path,tmp_path/'seed',method,cfg_uncond_drop_rate=0.)
    run(seed,data,total_steps=1)
    checkpoint=next(seed.output_dir.glob('*step_000001.safetensors'))
    inherited=refs.read_conditioning(next_header(checkpoint))
    changes=dict(use_reference_images=False,text_encoding_mode='swap_onthefly',cfg_uncond_drop_rate=0.)
    if method=='full_finetune':changes['model_path']=checkpoint
    elif method=='controlnet':changes['controlnet_pretrained_path']=str(checkpoint)
    else:changes['moss_adapter_initialization_path']=str(checkpoint)
    fresh=owner(tmp_path,tmp_path/'new',method,**changes)
    assert not refs.active(fresh)
    train(fresh,data,total_steps=1,text_encoding_mode='swap_onthefly')
    result=next(fresh.output_dir.glob('*step_000001.safetensors'))
    metadata=next_header(result)
    assert refs.KEY not in metadata and refs.read_conditioning(metadata)==inherited
    refs.validate_resume(fresh,metadata)
    assert refs.recipe(fresh)['conditioning']==inherited
    with pytest.raises(ValueError,match='processor used'):
        refs.validate_generation([refs.read_conditioning(metadata)],dict(processor_sha256='0'*64,effective_sha256='0'*64))
    if method=='full_finetune':
        from core.models.moss_image.loader import load_components
        assert load_components(result,torch_dtype=torch.float32)['reference_training_recipe']==inherited


def next_header(path):
    with safe_open(str(path),framework='pt',device='cpu') as handle:return handle.metadata()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_mixed_reference_batches_keep_per_item_masks_and_gradients(tmp_path,method):
    equipped(tmp_path);data=dataset(tmp_path)
    data.items[0]['reference_images']+=data.items[1]['reference_images']
    data.items[1]['reference_images']=[];data.items[1]['caption']=''
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,cfg_uncond_drop_rate=0.,
        **(dict(condition_preprocessors=['canny']) if method=='controlnet' else {}))
    masks=[]
    def observe(module,args):masks.append(args[3].detach().clone())
    hook=trainer.transformer.register_forward_pre_hook(observe)
    try:run(trainer,data,total_steps=2,batch_size=2,multi_noise_timesteps=2,gradient_accumulation_steps=2)
    finally:hook.remove()
    assert masks and all(mask.shape[0]==2 for mask in masks)
    assert all(mask[0].sum()!=mask[1].sum() for mask in masks)
    assert trainer._optimizer_update_step==1
    assert trainer.optimizer.state or method=='relora' and trainer._moss_relora_history
    assert trainer.text_encoder.rope_deltas is None
    assert all(parameter.grad is None for parameter in trainer.text_encoder.visual.parameters())
