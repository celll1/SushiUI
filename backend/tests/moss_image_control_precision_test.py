"""BF16 Control conditioning keeps FP32 factors and exact cold predictions."""
from copy import deepcopy
import json
import pytest
import torch
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import dataset,train


def owner(root,folder,*,qwen=False,algorithm='lora',decompose=False,resume=None,extra=None,**constructor):
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=17,train_adapter=True,adapter_lr=.0007,
        train_text_encoder=qwen,lora_rank=2,lora_alpha=2,lora_dtype='fp32',adapter_algorithm=algorithm,
        weight_decompose=decompose,gradient_checkpointing=True,bucket_strategy='resize',
        guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    config.update(extra or {})
    return ControlNetTrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',
        controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,text_encoder_lr=.0003,
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=True,
        resume_from_checkpoint=resume,train_config=config,**constructor)


def prediction(model,text_encoder,tokenizer,control):
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.vae_alignment import latent_geometry
    model.eval();text_encoder.eval();control.eval()
    with torch.no_grad():
        text,mask=encode_prompts(text_encoder,tokenizer,['a cat'],device='cpu',max_sequence_length=128)
        count=model.config.latent_channels*4*4
        x=torch.linspace(-1,1,count).reshape(1,model.config.latent_channels,4,4).bfloat16()
        side=4*latent_geometry(model)[1]
        pixels=torch.linspace(0,1,3*side*side).reshape(1,3,side,side)
        value=model(x,torch.tensor([400.]),text,encoder_attention_mask=mask,control=control,control_images=pixels).sample
    return text.detach().clone(),value.detach().clone()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_bf16_conditioner_update_and_cold_prediction(tmp_path,profile,packed,qwen,algorithm,*,decompose=False):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.vae_alignment import codec_contract
    source(tmp_path,profile,packed=packed)
    trainer=owner(tmp_path,tmp_path/'run',qwen=qwen,algorithm=algorithm,decompose=decompose)
    mutable={name for name,p in trainer.transformer.named_parameters() if p.requires_grad}
    frozen={key:value.clone() for key,value in trainer.transformer.state_dict().items() if key not in mutable}
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    train(trainer,dataset(tmp_path),total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert all(value.dtype==torch.float32 and torch.isfinite(value).all() for value in after.values())
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if key.startswith('lora_unet_text_embedder__'))
    for key,value in frozen.items():assert torch.equal(value,trainer.transformer.state_dict()[key]),key
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    expected=prediction(trainer.transformer,trainer.text_encoder,trainer.tokenizer,trainer.controlnet)
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16)
    state={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        control=MossImageControl.load(checkpoint,parts['transformer'].config,topology=getattr(parts['transformer'],'_residual_unet_spec',None),codec_geometry=codec_contract(parts['transformer']))
        actual=prediction(parts['transformer'],parts['text_encoder'],parts['tokenizer'],control)
        metrics=[dict(max_absolute=(a.float()-b.float()).abs().max().item(),rms=(a.float()-b.float()).square().mean().sqrt().item()) for a,b in zip(actual,expected)]
        (tmp_path/'prediction-comparison.json').write_text(json.dumps(dict(embedding=metrics[0],velocity=metrics[1]),indent=2))
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
    finally:session.release()
    for target,values in state.items():
        for key,value in values.items():assert torch.equal(value,parts[target].state_dict()[key]),key
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='bf16-control',source_type='diffusers',source=str(tmp_path/'base'))
    request=params(width=64,height=64,steps=2,cfg_scale=1.,controlnet_images=[dict(model_path=str(checkpoint),image=Image.new('RGB',(64,64),(80,100,120)))],controlnets=[{}])
    images=manager.generate_txt2img(request)[0]
    receipt=request['moss_image_actual']['control_text_adapters'][0]
    assert receipt['format']=='conditioning-adapters-v3'
    assert receipt['components']==(['caption','qwen_language'] if qwen else ['caption'])
    assert receipt['stored_factor_dtypes']==['F32']
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
        filename=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='bf16-control.png')
    with Image.open(tmp_path/filename) as image:
        saved=json.loads(image.info['moss_image_actual'])
    assert saved['control_text_adapters']==request['moss_image_actual']['control_text_adapters']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('qwen',[False,True])
def test_bf16_floating_caption_dora_prediction(tmp_path,profile,qwen):
    test_bf16_conditioner_update_and_cold_prediction(tmp_path,profile,False,qwen,'lora',decompose=True)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('qwen',[False,True])
def test_bf16_pending_ema_and_previews_continue_exactly(tmp_path,profile,packed,qwen):
    import shutil
    from moss_image_schedule_free_test import same
    source(tmp_path,profile,packed=packed);data=dataset(tmp_path)
    def make(folder,resume=None):return owner(tmp_path,folder,qwen=qwen,resume=resume,extra=dict(use_ema=True,ema_decay=.9,ema_update_every=1))
    baseline=make(tmp_path/'baseline'/'run')
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        sample_every_n_steps=2,sample_seed=17,sample_width=64,sample_height=64,sample_steps=2,sample_guidance_scale=1.,
        sample_prompts=[dict(positive='a cat',condition_image_path=data.items[0]['reference_images'][0])])
    train(baseline,data,**options)
    assert {p.name for p in (baseline.output_dir/'samples').glob('*.webp')}=={f'step_{step:06d}_sample_0.webp' for step in (0,2,4,6)}
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=make(folder,'latest');train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():assert torch.equal(value,right.state_dict()[key]),key
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    from PIL import Image
    for step in (4,6):
        name=f'step_{step:06d}_sample_0.webp'
        with Image.open(baseline.output_dir/'samples'/name) as a,Image.open(resumed.output_dir/'samples'/name) as b:
            assert a.size==b.size and a.convert('RGB').tobytes()==b.convert('RGB').tobytes()
    assert baseline._ema_step_counter==resumed._ema_step_counter==2
    assert any('text_embedder.' in key for key in baseline.ema_shadow)
    for key,value in baseline.ema_shadow.items():assert torch.equal(value,resumed.ema_shadow[key]),key
    for a,b in zip(prediction(baseline.transformer,baseline.text_encoder,baseline.tokenizer,baseline.controlnet),
                   prediction(resumed.transformer,resumed.text_encoder,resumed.tokenizer,resumed.controlnet)):
        assert torch.equal(a,b)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('qwen',[False,True])
def test_bf16_caption_with_frozen_refiner_has_exact_cold_velocity(tmp_path,profile,packed,qwen,monkeypatch):
    from moss_image_fp8_frozen_refiner_test import source as refiner_source
    import sys
    module=sys.modules[__name__];original_owner=owner
    monkeypatch.setattr(module,'source',lambda root,profile,packed:refiner_source(root,profile,packed=packed))
    monkeypatch.setattr(module,'owner',lambda *a,**kw:original_owner(*a,**kw,extra=dict(latent_refiner='inherit')))
    test_bf16_conditioner_update_and_cold_prediction(tmp_path,profile,packed,qwen,'lora')
