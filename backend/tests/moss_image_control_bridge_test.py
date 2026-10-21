"""Caption and Qwen branches carried by one native Control artifact."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from moss_image_control_training_test import owner as control_owner,dataset,train
from moss_image_frozen_caption_relora_test import source


def owner(root,folder,resume=None,*,qwen=False,algorithm='lora',decompose=False,extra=None,**constructor):
    config=dict(train_adapter=True,adapter_lr=.0007,
        train_text_encoder=qwen,text_encoder_lr=.0003,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        adapter_algorithm=algorithm,weight_decompose=decompose,gradient_checkpointing=True)
    config.update(extra or {})
    return control_owner(root,folder,resume,train_config=config,**constructor)


@pytest.mark.parametrize('profile',['native','residual','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_bridge_updates_exports_and_production_applies_once(tmp_path,profile,qwen,algorithm,decompose,*,packed=False):
    from PIL import Image
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source(tmp_path,profile,packed=packed)
    trainer=owner(tmp_path,tmp_path/'run',qwen=qwen,algorithm=algorithm,decompose=decompose)
    mutable={name for name,p in trainer.transformer.named_parameters() if p.requires_grad}
    frozen={name:value.clone() for name,value in trainer.transformer.state_dict().items() if name not in mutable}
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    groups=trainer.setup_trainable_parameters()
    assert {group['component'] for group in groups}==({'controlnet','adapter','text_encoder'} if qwen else {'controlnet','adapter'})
    assert all(group['lr']==.0007 for group in groups if group['component']=='adapter')
    train(trainer,dataset(tmp_path),total_steps=2)
    for name,value in frozen.items():assert torch.equal(value,trainer.transformer.state_dict()[name]),name
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if key.startswith('lora_unet_text_embedder__'))
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();assert metadata['moss_control_text']=='conditioning-adapters-v3'
        assert json.loads(metadata['moss_text_scope'])['train_adapter'] is True
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    state=deepcopy(parts['transformer'].state_dict())
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='bridge',source_type='diffusers',source=str(tmp_path/'base'))
    def generate(loras=None):
        request=params(width=64,height=64,steps=3,cfg_scale=1.,controlnet_images=[dict(model_path=str(checkpoint),image=Image.new('RGB',(32,32),(80,100,120)))],controlnets=[{}],loras=loras or [])
        trace=[];manager.generate_txt2img(request,step_callback=lambda i,t,v:trace.append(v.clone()))
        return trace,request['moss_image_actual']
    automatic,meta=generate()
    manual,manual_meta=generate([dict(path=str(checkpoint),apply_to_unet=True)])
    assert meta['control_text_adapters']==[dict(file=checkpoint.name,scope='global',strength=1.,format='conditioning-adapters-v3',
        components=['caption','qwen_language'] if qwen else ['caption'],stored_factor_dtypes=['F32'])]
    assert manual_meta['control_text_adapters']==[]
    assert all(torch.equal(a,b) for a,b in zip(automatic,manual))
    disabled,_=generate([dict(path=str(checkpoint),apply_to_unet=False,apply_to_text_encoder=False)])
    assert any(not torch.equal(a,b) for a,b in zip(automatic,disabled))
    for key,value in state.items():assert torch.equal(value,parts['transformer'].state_dict()[key]),key
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
def test_bridge_pending_accumulation_continues(tmp_path,profile,qwen):
    source(tmp_path,profile);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',qwen=qwen)
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=owner(tmp_path,folder,'latest',qwen=qwen);train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    from moss_image_schedule_free_test import same
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
def test_packed_bridge_and_qwen_keep_codes_and_generate(tmp_path,profile,qwen):
    test_bridge_updates_exports_and_production_applies_once(tmp_path,profile,qwen,'lora',False,packed=True)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
def test_frozen_bridge_inheritance_is_self_contained_and_continues(tmp_path,profile,qwen):
    source(tmp_path,profile);data=dataset(tmp_path)
    seed=owner(tmp_path,tmp_path/'seed',qwen=qwen);train(seed,data,total_steps=2)
    path=next(seed.output_dir.glob('*lllite_step_000002.safetensors'))
    def frozen(folder,resume=None):
        return control_owner(tmp_path,folder,resume,controlnet_pretrained_path=str(path),
            train_config=dict(train_adapter=False,train_text_encoder=False,gradient_checkpointing=True))
    baseline=frozen(tmp_path/'baseline'/'run');before=deepcopy(baseline.transformer.state_dict())
    assert baseline.adapter.frozen_text is not None and baseline.adapter.text_adapter is None
    assert all(not p.requires_grad for p in baseline.transformer.text_embedder.parameters())
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    train(baseline,data,**options)
    assert all(torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in before.items())
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    path.unlink();resumed=frozen(folder,'latest');train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_public_control_caption_create_edit_yaml_and_runner(tmp_path,monkeypatch,algorithm,decompose):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',algorithm=algorithm,decompose=decompose,
        extra_training_options=dict(train_adapter=True,adapter_lr=.0007,train_text_encoder=True,text_encoder_lr=.0003,lora_rank=2,lora_alpha=2,lora_dtype='fp32'),return_config=True)
    from core.models.moss_image.control_text import from_network
    from core.training.controlnet_trainer import ControlNetTrainer
    options=from_network(process['network'],config);control=process['network']['controlnet']
    trainer=ControlNetTrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        controlnet_type=control['type'],lllite_rank=control['lllite_rank'],lllite_conditioning_channels=control['lllite_conditioning_channels'],
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,text_encoder_lr=options['text_encoder_lr'],train_config=options)
    groups=trainer.setup_trainable_parameters()
    assert any(group['component']=='adapter' and group['lr']==.0007 for group in groups)
    train(trainer,dataset(tmp_path),total_steps=1)


def test_packed_caption_dora_refuses_before_load(tmp_path):
    from core.models.moss_image.training_options import preflight_training
    source(tmp_path,'native',packed=True)
    with pytest.raises(ValueError,match='caption DoRA requires floating'):
        preflight_training(dict(base_model_path=str(tmp_path/'base'),controlnet_type='lllite',
            train_adapter=True,weight_decompose=True),method='controlnet')


@pytest.mark.parametrize('policy',['ema','schedule_free'])
def test_caption_optimizer_ema_or_schedule_free_pending_resume(tmp_path,monkeypatch,policy):
    from core.training.optimizer_factory import OptimizerFactory
    from moss_image_schedule_free_test import optimizer,same
    source(tmp_path,'parent_hybrid');data=dataset(tmp_path)
    extra=dict(use_ema=True,ema_decay=.9,ema_update_every=1) if policy=='ema' else dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True)
    constructor={} if policy=='ema' else dict(optimizer_schedule_free=True)
    if policy=='schedule_free':
        original=OptimizerFactory.create_optimizer
        def factory(**kw):
            if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
            return optimizer(monkeypatch,kw['params'],betas=kw['betas'],warmup_steps=kw['warmup_steps'],stochastic_rounding=kw['stochastic_rounding'])
        monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    def make(folder,resume=None):return owner(tmp_path,folder,resume,qwen=True,extra=extra,**constructor)
    baseline=make(tmp_path/'baseline'/'run')
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        optimizer_type='adamw' if policy=='ema' else 'adamw8bit_ringbuffer')
    train(baseline,data,**options);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=make(folder,'latest');train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    if policy=='ema':
        assert baseline.ema_shadow and baseline._ema_step_counter==resumed._ema_step_counter==2
        assert any('text_embedder.' in key for key in baseline.ema_shadow)
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    else:
        from core.models.moss_image.schedule_free_export import evaluation_entry
        from core.models.moss_image.control import MossImageControl
        path=next(resumed.output_dir.glob('*lllite_step_000006.safetensors'));evaluation=evaluation_entry(path)
        MossImageControl.load(evaluation,resumed.transformer.config,topology=resumed.transformer._residual_unet_spec)
        from safetensors.torch import load_file
        y,x=load_file(str(path)),load_file(str(evaluation))
        assert any(not torch.equal(value,x[key]) for key,value in y.items() if key.startswith('lora_unet_text_embedder__'))


@pytest.mark.parametrize('damage',['missing_bridge','legacy_declaration','nonfinite','scope','unrelated'])
def test_invalid_caption_control_contract_refuses(tmp_path,damage):
    from safetensors.torch import save_file,load_file
    source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run',qwen=True);train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('*lllite_step_000001.safetensors'))
    if damage=='scope':
        with pytest.raises(ValueError,match='ownership|scope'):
            control_owner(tmp_path,tmp_path/'run','latest',train_config=dict(train_adapter=False,train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32'))
        return
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    tensors=load_file(str(path))
    if damage=='missing_bridge':tensors={key:value for key,value in tensors.items() if not key.startswith('lora_unet_text_embedder__')}
    elif damage=='legacy_declaration':metadata['moss_control_text']='language-adapters-v1'
    elif damage=='unrelated':tensors['lora_unet_layers__0__proj__img_q.lora_down.weight']=torch.zeros(2,16)
    else:next(value for key,value in tensors.items() if key.startswith('lora_unet_text_embedder__')).fill_(float('nan'))
    broken=tmp_path/'broken.safetensors';save_file(tensors,str(broken),metadata=metadata)
    from core.models.moss_image.control import MossImageControl
    with pytest.raises(ValueError,match='caption|adapter|finite|targets'):
        from core.models.moss_image.control_text import split
        split(tensors,metadata)
    with pytest.raises(ValueError,match='caption|adapter|finite|targets'):
        MossImageControl.load(broken,trainer.transformer.config)


@pytest.mark.parametrize('language',[False,True])
def test_frozen_visual_and_caption_install_one_execution_owner(tmp_path,monkeypatch,language):
    import moss_image_reference_training_test as live
    from moss_image_vision_adapters_test import owner as visual_owner,run
    from core.models.moss_image import vision_adapters as visual
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    seed=visual_owner(tmp_path,tmp_path/'seed','controlnet',language=language,train_adapter=True,adapter_lr=.0007,cfg_uncond_drop_rate=0.)
    run(seed,data,total_steps=2);path=next(seed.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.control_text import generation_configs
    _,receipts=generation_configs([dict(model_path=str(path),strength=1.)],[],lambda value:value)
    assert receipts[0]['components']==(['caption','qwen_language','qwen_visual'] if language else ['caption','qwen_visual'])
    assert receipts[0]['stored_factor_dtypes']==['F32']
    original=visual.install_generation;calls=[]
    def install(*args):calls.append(True);return original(*args)
    monkeypatch.setattr(visual,'install_generation',install)
    frozen=control_owner(tmp_path,tmp_path/'frozen',controlnet_pretrained_path=str(path),
        train_config=dict(train_adapter=False,train_image_encoder=False,train_text_encoder=False,
            use_reference_images=True,text_encoding_mode='onthefly_gpu',moss_image_max_sequence_length=128))
    assert len(calls)==1
    assert len(frozen.adapter.frozen_session._moss_visual_receipts)==1
    assert all(not p.requires_grad for p in frozen.transformer.text_embedder.parameters())
    before=deepcopy(frozen.transformer.state_dict());run(frozen,data,total_steps=2)
    assert all(torch.equal(value,frozen.transformer.state_dict()[key]) for key,value in before.items())
