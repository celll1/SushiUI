"""BF16 partial Control ownership on floating and decoded ConvRot bases."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from moss_image_control_precision_test import owner,prediction
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import dataset,train
from core.models.moss_image import control_conditioning as policy


def seed(root,profile,packed,algorithm='lora',decompose=False,factor_dtype='fp32'):
    source(root,profile,packed=packed)
    joint=owner(root,root/'seed',qwen=True,algorithm=algorithm,decompose=decompose,extra=dict(lora_dtype=factor_dtype))
    train(joint,dataset(root),total_steps=2)
    return next(joint.output_dir.glob('*lllite_step_000002.safetensors'))


def partial(root,folder,path,role,*,factor_dtype='bf16',algorithm='lora',decompose=False,resume=None,extra=None):
    return owner(root,folder,qwen=role=='qwen',algorithm=algorithm,decompose=decompose,resume=resume,
        controlnet_pretrained_path=str(path),extra=dict(train_adapter=role=='caption',lora_dtype=factor_dtype,**(extra or {})))


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['caption','qwen'])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
@pytest.mark.parametrize('source_factor_dtype',['fp32','bf16'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
def test_bf16_partial_update_and_exact_cold_velocity(tmp_path,profile,packed,role,factor_dtype,source_factor_dtype,algorithm,*,decompose=False):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.vae_alignment import codec_contract
    path=seed(tmp_path,profile,packed,algorithm,decompose,source_factor_dtype)
    trainer=partial(tmp_path,tmp_path/'run',path,role,factor_dtype=factor_dtype,algorithm=algorithm,decompose=decompose)
    states=trainer.adapter.conditioning_components
    groups=trainer.setup_trainable_parameters();ids={id(p) for group in groups for p in group['params']}
    for name,layer in trainer.adapter.text_layers.items():
        frozen=states[policy.component(name)]=='frozen'
        for p in layer.trainable_parameters():
            assert p.requires_grad!=frozen and (id(p) in ids)!=frozen
            assert p.dtype==({'fp32':torch.float32,'bf16':torch.bfloat16}[source_factor_dtype if frozen else factor_dtype])
    frozen={target:{key:value.clone() for key,value in getattr(trainer,target).state_dict().items()
        if key not in {name for name,p in getattr(trainer,target).named_parameters() if p.requires_grad}}
        for target in ('transformer','text_encoder')}
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    train(trainer,dataset(tmp_path),total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if states[policy.component(key)]=='trainable')
    for target,values in frozen.items():
        for key,value in values.items():assert torch.equal(value,getattr(trainer,target).state_dict()[key]),key
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    from core.models.moss_image.control_text import split
    _,tensors=split(load_file(str(checkpoint)),metadata);policy.read(metadata,tensors)
    original=load_file(str(path))
    for key,value in tensors.items():
        if states[policy.component(key)]=='frozen':assert torch.equal(value,original[key]) and value.dtype==original[key].dtype
    expected=prediction(trainer.transformer,trainer.text_encoder,trainer.tokenizer,trainer.controlnet)
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16)
    restored={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        control=MossImageControl.load(checkpoint,parts['transformer'].config,
            topology=getattr(parts['transformer'],'_residual_unet_spec',None),codec_geometry=codec_contract(parts['transformer']))
        actual=prediction(parts['transformer'],parts['text_encoder'],parts['tokenizer'],control)
        metrics=[dict(max_absolute=(a.float()-b.float()).abs().max().item()) for a,b in zip(actual,expected)]
        (tmp_path/'prediction-comparison.json').write_text(json.dumps(dict(embedding=metrics[0],velocity=metrics[1]),indent=2))
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
    finally:session.release()
    for target,values in restored.items():
        for key,value in values.items():assert torch.equal(value,parts[target].state_dict()[key]),key
    if algorithm=='lora' and not decompose and factor_dtype=='bf16':
        from PIL import Image
        from core.pipeline import DiffusionPipelineManager
        from moss_image_generation_backend_test import params
        from utils import image_utils
        manager=DiffusionPipelineManager();manager.device='cpu'
        manager._install_moss_image(parts,model_id='bf16-partial',source_type='diffusers',source=str(tmp_path/'base'))
        request=params(width=64,height=64,steps=2,cfg_scale=1.,controlnet_images=[dict(model_path=str(checkpoint),image=Image.new('RGB',(64,64),(80,100,120)))],controlnets=[{}])
        images=manager.generate_txt2img(request)[0];receipt=request['moss_image_actual']['control_text_adapters'][0]
        assert receipt['component_updates']==states and receipt['stored_factor_dtypes']==(['BF16','F32'] if source_factor_dtype=='fp32' else ['BF16'])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
            name=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='bf16-partial.png')
        with Image.open(tmp_path/name) as image:assert json.loads(image.info['moss_image_actual'])['control_text_adapters']==request['moss_image_actual']['control_text_adapters']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('role',['caption','qwen'])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
@pytest.mark.parametrize('source_factor_dtype',['fp32','bf16'])
def test_bf16_partial_floating_dora(tmp_path,profile,role,factor_dtype,source_factor_dtype):
    test_bf16_partial_update_and_exact_cold_velocity(tmp_path,profile,False,role,factor_dtype,source_factor_dtype,'lora',decompose=True)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['caption','qwen'])
def test_bf16_partial_pending_ema_previews_continue_without_seed(tmp_path,profile,packed,role):
    from moss_image_schedule_free_test import same
    from PIL import Image
    path=seed(tmp_path,profile,packed);data=dataset(tmp_path)
    def make(folder,resume=None):return partial(tmp_path,folder,path,role,resume=resume,extra=dict(use_ema=True,ema_decay=.9,ema_update_every=1))
    baseline=make(tmp_path/'baseline'/'run')
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        sample_every_n_steps=2,sample_seed=17,sample_width=64,sample_height=64,sample_steps=2,sample_guidance_scale=1.,
        sample_prompts=[dict(positive='a cat',condition_image_path=data.items[0]['reference_images'][0])])
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for p in baseline.output_dir.glob('*step_000002*'):shutil.copy2(p,folder/p.name)
    path.unlink();resumed=make(folder,'latest');train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():assert torch.equal(value,right.state_dict()[key]),key
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():
        assert torch.equal(value,resumed.ema_shadow[key])
        assert ('text_encoder.' not in key if role=='caption' else 'text_embedder.' not in key)
    assert baseline._ema_step_counter==resumed._ema_step_counter==2
    for step in (4,6):
        name=f'step_{step:06d}_sample_0.webp'
        with Image.open(baseline.output_dir/'samples'/name) as a,Image.open(resumed.output_dir/'samples'/name) as b:assert a.convert('RGB').tobytes()==b.convert('RGB').tobytes()
    for a,b in zip(prediction(baseline.transformer,baseline.text_encoder,baseline.tokenizer,baseline.controlnet),
                   prediction(resumed.transformer,resumed.text_encoder,resumed.tokenizer,resumed.controlnet)):
        assert torch.equal(a,b)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['caption','qwen'])
def test_bf16_partial_initializer_can_swap_mutable_component(tmp_path,monkeypatch,profile,packed,role):
    import sys
    path=seed(tmp_path,profile,packed)
    previous=partial(tmp_path,tmp_path/'previous',path,'qwen' if role=='caption' else 'caption')
    train(previous,dataset(tmp_path),total_steps=2)
    checkpoint=next(previous.output_dir.glob('*lllite_step_000002.safetensors'))
    monkeypatch.setattr(sys.modules[__name__],'seed',lambda *a,**k:checkpoint)
    test_bf16_partial_update_and_exact_cold_velocity(tmp_path,profile,packed,role,'fp32','bf16','lora')
