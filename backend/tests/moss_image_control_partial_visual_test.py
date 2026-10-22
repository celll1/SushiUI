"""Reference-conditioned BF16 Control with per-component ownership."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import moss_image_reference_training_test as live
from moss_image_vision_adapters_test import run
from core.models.moss_image import control_conditioning as policy

SUBSETS=[('caption',),('qwen_language',),('qwen_visual',),('caption','qwen_language'),('caption','qwen_visual'),('qwen_language','qwen_visual')]


def source(root,profile,packed):
    live.equipped(root)
    from moss_image_vision_training_test import pack_dit
    pack_dit(root,packed=packed)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(root)
    if profile=='native':return
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from moss_image_local_refiner_grid_test import topology
    model=load_transformer(root/'base',dtype=torch.float32)
    restore_topology(model,topology(model,profile))
    folder=root/'base'/'transformer';path=folder/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    metadata.update(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    (folder/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')))
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)


def owner(root,folder,wanted,*,path=None,resume=None,algorithm='lora',decompose=False,extra=None):
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=17,train_adapter='caption' in wanted,train_text_encoder='qwen_language' in wanted,
        train_image_encoder='qwen_visual' in wanted,use_reference_images=True,text_encoding_mode='onthefly_gpu',
        latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,gradient_checkpointing=True,
        cfg_uncond_drop_rate=0.,image_encoder_lr=.0007,adapter_lr=.0007,lora_rank=2,lora_alpha=2,lora_dtype='bf16' if path else 'fp32',
        adapter_algorithm=algorithm,weight_decompose=decompose,bucket_strategy='resize')
    config.update(extra or {})
    return ControlNetTrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,controlnet_pretrained_path=str(path) if path else None,
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=True,
        resume_from_checkpoint=resume,train_config=config)


def seed(root,profile,packed,algorithm='lora',decompose=False):
    source(root,profile,packed)
    trainer=owner(root,root/'seed',policy.COMPONENTS,algorithm=algorithm,decompose=decompose)
    run(trainer,live.dataset(root),total_steps=2)
    return next(trainer.output_dir.glob('*step_000002.safetensors'))


def velocity(model,control,text,mask):
    from core.models.moss_image.vae_alignment import latent_geometry
    count=model.config.latent_channels*4*4;side=4*latent_geometry(model)[1]
    with torch.no_grad():
        return model(torch.linspace(-1,1,count).reshape(1,model.config.latent_channels,4,4).bfloat16(),torch.tensor([400.]),
            text,encoder_attention_mask=mask.unsqueeze(0) if mask.ndim==1 else mask,control=control,control_images=torch.linspace(0,1,3*side*side).reshape(1,3,side,side)).sample.detach()


def trained_prediction(trainer,data):
    trainer.transformer.eval();trainer.text_encoder.eval();trainer.controlnet.eval()
    text,mask=live.refs.encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=False)
    return text.detach(),mask,velocity(trainer.transformer,trainer.controlnet,text,mask)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('wanted',SUBSETS)
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_visual_partial_bf16_cold_prediction_and_ownership(tmp_path,profile,packed,wanted,algorithm,*,decompose=False):
    path=seed(tmp_path,profile,packed,algorithm,decompose);data=live.dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',wanted,path=path,algorithm=algorithm,decompose=decompose)
    states=trainer.adapter.conditioning_components
    assert set(states)==set(policy.COMPONENTS)
    groups=trainer.setup_trainable_parameters();ids={id(p) for group in groups for p in group['params']}
    for name,layer in trainer.adapter.text_layers.items():
        frozen=states[policy.component(name)]=='frozen'
        for p in layer.trainable_parameters():assert p.requires_grad!=frozen and (id(p) in ids)!=frozen and p.dtype==(torch.float32 if frozen else torch.bfloat16)
    frozen={target:{key:value.clone() for key,value in getattr(trainer,target).state_dict().items()
        if key not in {name for name,p in getattr(trainer,target).named_parameters() if p.requires_grad}}
        for target in ('transformer','text_encoder')}
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    run(trainer,data,total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    for part in wanted:assert any(not torch.equal(value,after[key]) for key,value in before.items() if policy.component(key)==part),part
    for target,values in frozen.items():
        for key,value in values.items():assert torch.equal(value,getattr(trainer,target).state_dict()[key]),key
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    from core.models.moss_image.control_text import split
    _,tensors=split(load_file(str(checkpoint)),metadata);assert policy.read(metadata,tensors)['components']==states
    original=load_file(str(path))
    for key,value in tensors.items():
        if states[policy.component(key)]=='frozen':assert torch.equal(value,original[key]) and value.dtype==original[key].dtype
    text,mask,expected=trained_prediction(trainer,data)
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.reference_processor import load
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16)
    saved={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    pointers={key:{name:p.data_ptr() for name,p in parts[key].named_parameters()} for key in saved}
    images,_=live.refs.load_images(data.items[0]['reference_images']);processor,_=load(parts)
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        parts['transformer'].eval();parts['text_encoder'].eval()
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=128,
            reference_images=[images],processor=processor)
        control=MossImageControl.load(checkpoint,parts['transformer'].config,topology=getattr(parts['transformer'],'_residual_unet_spec',None),codec_geometry=codec_contract(parts['transformer']))
        predicted=velocity(parts['transformer'],control,actual,actual_mask)
        (tmp_path/'prediction-comparison.json').write_text(json.dumps(dict(embedding=dict(max_absolute=(actual.float()-text.float()).abs().max().item()),
            velocity=dict(max_absolute=(predicted.float()-expected.float()).abs().max().item())),indent=2))
        assert torch.equal(mask,actual_mask[0])
        torch.testing.assert_close(actual,text,atol=0,rtol=0);torch.testing.assert_close(predicted,expected,atol=0,rtol=0)
    finally:session.release()
    for target,values in saved.items():
        for key,value in values.items():assert torch.equal(value,parts[target].state_dict()[key]),key
        assert pointers[target]=={name:p.data_ptr() for name,p in parts[target].named_parameters()}
    if algorithm=='lora' and not decompose and profile=='native':
        from moss_image_reference_generation_test import manager_for
        from moss_image_generation_backend_test import params
        from utils import image_utils
        request=params(width=32,height=32,steps=2,cfg_scale=1.,ref_images=images,
            moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]),
            controlnets=[dict(model_path=str(checkpoint),strength=1.)],controlnet_images=[dict(model_path=str(checkpoint),image=images[0])])
        result=manager_for(parts,tmp_path).generate_txt2img(request)[0]
        receipt=request['moss_image_actual']['control_text_adapters'][0]
        assert receipt['component_updates']==states and receipt['stored_factor_dtypes']==['BF16','F32']
        from PIL import Image
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
            filename=image_utils.save_image_with_metadata(result[0],request,output_filename='visual-partial.png')
        with Image.open(tmp_path/filename) as image:assert json.loads(image.info['moss_image_actual'])['control_text_adapters']==request['moss_image_actual']['control_text_adapters']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('wanted',SUBSETS)
def test_visual_partial_bf16_floating_dora(tmp_path,profile,wanted):
    test_visual_partial_bf16_cold_prediction_and_ownership(tmp_path,profile,False,wanted,'lora',decompose=True)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('wanted',[('caption',),('qwen_language',),('qwen_visual',)])
def test_visual_partial_bf16_pending_ema_continuation(tmp_path,profile,packed,wanted):
    from moss_image_schedule_free_test import same
    path=seed(tmp_path,profile,packed);data=live.dataset(tmp_path)
    def make(folder,resume=None):return owner(tmp_path,folder,wanted,path=path,resume=resume,extra=dict(use_ema=True,ema_decay=.9,ema_update_every=1))
    baseline=make(tmp_path/'baseline'/'run');options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    run(baseline,data,**options);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for p in baseline.output_dir.glob('*step_000002*'):shutil.copy2(p,folder/p.name)
    path.unlink();resumed=make(folder,'latest');run(resumed,data,'latest',**options)
    for target in ('transformer','text_encoder','controlnet'):
        for key,value in getattr(baseline,target).state_dict().items():assert torch.equal(value,getattr(resumed,target).state_dict()[key]),key
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():assert torch.equal(value,resumed.ema_shadow[key])
    layers=baseline.adapter.text_layers;ema_ids={id(p) for _,p in baseline._ema_param_order}
    for name,layer in layers.items():
        if baseline.adapter.conditioning_components[policy.component(name)]=='frozen':assert all(not p.requires_grad and id(p) not in ema_ids for p in layer.trainable_parameters())
    for a,b in zip(trained_prediction(baseline,data),trained_prediction(resumed,data)):assert torch.equal(a,b)


def test_conflicting_visual_control_generation_refuses_before_branch_install(tmp_path,monkeypatch):
    from core.models.moss_image import convrot_training
    from core.models.moss_image.loader import load_components
    from core.adapters.composite import CompositeAdapterLayer
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    path=seed(tmp_path,'native',True);data=live.dataset(tmp_path)
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    metadata[convrot_training.KEY]=json.dumps(dict(format=convrot_training.FORMAT,base_function='convrot_bf16',
        targets=sorted(convrot_training.packed(parts['transformer']))))
    conflicting=tmp_path/'conflicting.safetensors';save_file(load_file(str(path)),str(conflicting),metadata=metadata)
    images,_=live.refs.load_images(data.items[0]['reference_images'])
    request=params(width=32,height=32,steps=2,cfg_scale=1.,ref_images=images,
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]),
        controlnets=[dict(model_path=str(conflicting),strength=1.)],controlnet_images=[dict(model_path=str(conflicting),image=images[0])])
    before={target:deepcopy(parts[target].state_dict()) for target in ('transformer','text_encoder')}
    pointers={target:{name:p.data_ptr() for name,p in parts[target].named_parameters()} for target in before}
    monkeypatch.setattr(CompositeAdapterLayer,'attach',staticmethod(lambda *a,**k:pytest.fail('Conflicting request installed a branch')))
    with pytest.raises(ValueError,match='conflicting ConvRot base functions'):manager_for(parts,tmp_path).generate_txt2img(request)
    for target,values in before.items():
        for key,value in values.items():assert torch.equal(value,parts[target].state_dict()[key]),key
        assert pointers[target]=={name:p.data_ptr() for name,p in parts[target].named_parameters()}
    assert not torch.cuda.is_initialized()
