"""Refiner/NAG feature oracles and meaningful REPA gradient ownership."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from core.models.moss_image.local_refiner import validate_options
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from moss_image_native_test import CONFIG
from moss_image_local_refiner_test import codec,unpack,pack
from moss_image_local_refiner_grid_test import equip,topology


@pytest.mark.parametrize('kind',['native','residual','gated','parent','hybrid','parent_hybrid','hybrid_recompute'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_nag_refiner_uses_actual_positive_restored_features(kind,dtype):
    torch.manual_seed(31)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(dtype).eval()
    if kind!='native':restore_topology(model,topology(model,kind))
    image=torch.randn(2,8,4,6,dtype=dtype);text=torch.randn(2,5,16,dtype=dtype)
    negative=torch.randn(2,7,16,dtype=dtype);times=torch.tensor([200.,700.])
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    negmask=torch.tensor([[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],dtype=torch.bool)
    nag=dict(negative=negative,mask=negmask,options=dict(scale=5.,tau=3.5,alpha=.25))
    captured=[]
    hook=model.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0][:1]))
    with torch.no_grad():base=model(image,times,text,mask,nag=nag).sample
    hook.remove()
    branch=equip(model,read_vae_declaration(native_metadata(codec())));branch.eval()
    model.local_refiner_training_mode='joint'
    with torch.no_grad():
        torch.testing.assert_close(model(image,times,text,mask,nag=nag).sample,base,atol=0,rtol=0)
        branch.out.weight.normal_(std=.01)
        hidden=torch.cat([value.reshape(1,4,6,CONFIG['dim']) for value in captured])
        expected=pack(branch.predict(unpack(image),unpack(base),hidden,(times/1000).reshape(2,1)))
        actual=model(image,times,text,mask,nag=nag).sample
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert not torch.equal(actual,base)
        clean=model(image,times,text,mask).sample
        poisoned=negative.clone();poisoned[~negmask]=9000
        positive=text.clone();positive[~mask]=-9000
        changed=model(image,times,positive,mask,nag=dict(nag,negative=poisoned)).sample
        torch.testing.assert_close(changed,actual,atol=0,rtol=0)
        torch.testing.assert_close(model(image,times,text,mask).sample,clean,atol=0,rtol=0)


@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('mode',['joint','base_only'])
def test_repa_and_refiner_full_gradients_match_independent_oracle(tmp_path,checkpointing,mode):
    from moss_image_repa_test import test_native_loss_and_all_gradients_match_independent_image_token_oracle
    test_native_loss_and_all_gradients_match_independent_image_token_oracle(tmp_path,checkpointing,refiner=True,refiner_mode=mode)


@pytest.mark.parametrize('mode',['joint','base_only'])
def test_repa_mode_is_explicitly_supported(mode):
    validate_options(dict(training_method='full_finetune',bundle_vae=True,repa_enable=True,latent_refiner_training_mode=mode))


def test_refiner_only_repa_and_train_time_nag_fail_without_silent_freezing():
    from core.models.moss_image.local_refiner import prepare_training
    from core.models.moss_image.repa import capture
    from moss_image_native_test import inputs
    model=MOSSImageTransformer(**CONFIG)
    equip(model,read_vae_declaration(native_metadata(codec())))
    model.local_refiner_training_mode='refiner_only';prepare_training(model)
    with pytest.raises(ValueError,match='joint/base_only'):
        with capture(model,2,True):model(*inputs(batch=2))
    with pytest.raises(ValueError,match='inference/preview'):
        model(*inputs(batch=2),nag={})
    with pytest.raises(ValueError,match='joint/base_only'):
        validate_options(dict(training_method='full_finetune',bundle_vae=True,repa_enable=True,latent_refiner_training_mode='refiner_only'))


@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,3,1),(2,4,8,2)])
def test_shared_refiner_repa_optimizer_continuation(tmp_path,monkeypatch,mnt,gas,total,step):
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from moss_image_local_refiner_training_test import OPTIONS
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    from safetensors.torch import load_file
    stub_teacher(monkeypatch)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',mnt,gas,total,step,
        regularization_options=REPA,refiner_options=OPTIONS)
    baseline=next((tmp_path/'baseline/run').glob(f'*step_{total:06d}.repa.safetensors'))
    resumed=next((tmp_path/'resumed/run').glob(f'*step_{total:06d}.repa.safetensors'))
    for key,value in load_file(str(baseline)).items():torch.testing.assert_close(load_file(str(resumed))[key],value,atol=1e-6,rtol=1e-6)


def test_public_refiner_repa_nag_create_edit_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from moss_image_repa_test import OPTIONS as REPA
    from moss_image_local_refiner_training_test import OPTIONS
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        extra_training_options={**OPTIONS,**REPA},preview_guidance=dict(sample_nag_enable=True,sample_nag_scale=4.,sample_nag_negative_prompt='blur'))


@pytest.mark.parametrize('mode',['joint','base_only','refiner_only'])
def test_actual_repa_nag_png_and_manual_preview_preserve_ownership(tmp_path,monkeypatch,mode):
    import json
    from PIL import Image
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_local_refiner_training_test import owner,train
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    stub_teacher(monkeypatch)
    repa=REPA if mode!='refiner_only' else {}
    source=owner(tmp_path,monkeypatch,'joint' if mode=='base_only' else mode,**repa)
    sample=dict(sample_every_n_steps=1,sample_image_format='png',sample_prompts=[dict(positive='a cat')],
        sample_width=32,sample_height=32,sample_steps=2,sample_guidance_scale=3.,
        sample_nag_enable=True,sample_nag_scale=4.,sample_nag_sigma_end=0.,sample_nag_negative_prompt='blur')
    if mode=='base_only':
        train(source,tmp_path,total=1)
        trainer=FullParameterTrainer(model_path=str(source.output_dir/'run_step_000001.safetensors'),
            output_dir=str(tmp_path/'base_only'),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
            mixed_precision=False,attention_backend='native',train_config=dict(seed=17,bundle_vae=True,
                latent_refiner='inherit',latent_refiner_training_mode=mode,latent_encoding_mode='swap_onthefly',
                text_encoding_mode='swap_onthefly',**repa))
    else:trainer=source
    initial={key:value.clone() for key,value in trainer.transformer.state_dict().items()}
    projector=deepcopy(trainer.repa_projector.state_dict()) if mode!='refiner_only' else None
    train(trainer,tmp_path,total=2,**sample)
    changed={key for key,value in trainer.transformer.state_dict().items() if not torch.equal(value,initial[key])}
    assert bool({key for key in changed if key.startswith('latent_detail_refiner.')})==(mode!='base_only')
    assert bool({key for key in changed if not key.startswith('latent_detail_refiner.')})==(mode!='refiner_only')
    if projector is not None:
        assert any(not torch.equal(value,trainer.repa_projector.state_dict()[key]) for key,value in projector.items())
        assert list(trainer.output_dir.glob('*.repa.safetensors'))
    paths=list(trainer.output_dir.rglob('*.png'));assert paths
    for path in paths:
        with Image.open(path) as image:
            actual=json.loads(image.text['moss_image_sampling_actual'])
            assert actual['nag']['paired_evaluations']>0
    modes=[(child,child.training) for module in (trainer.transformer,trainer.text_encoder,trainer.vae) for child in module.modules()]
    rng=torch.get_rng_state().clone()
    from core.training.arch.base_arch import SampleContext
    from core.models.moss_image.training_sampling import generate_sample
    args=SampleContext(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17,
        nag_enable=True,nag_scale=4.,nag_sigma_end=0.,nag_negative_prompt='blur')
    image=generate_sample(trainer,args)
    assert image._moss_sampling_actual['nag']['paired_evaluations']>0
    assert torch.equal(rng,torch.get_rng_state()) and all(child.training==value for child,value in modes)
    def cancel(*args):raise RuntimeError('cancel preview')
    with pytest.raises(RuntimeError,match='cancel preview'):
        args.step_progress_callback=cancel
        generate_sample(trainer,args)
    assert torch.equal(rng,torch.get_rng_state()) and all(child.training==value for child,value in modes)


def test_inherited_refiner_only_repa_is_refused_before_component_load(tmp_path):
    from moss_image_local_refiner_test import saved
    from core.training.local_refiner import preflight_config
    _,path,_,_=saved(tmp_path,mode='refiner_only')
    with pytest.raises(ValueError,match='joint/base_only'):
        preflight_config(dict(bundle_vae=True,repa_enable=True,latent_refiner='inherit'),str(path),method='full_finetune')
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.repa import capture
    from moss_image_native_test import inputs
    restored=load_transformer(path,dtype=torch.float32)
    with pytest.raises(ValueError,match='joint/base_only'):
        with capture(restored,2,True):restored(*inputs(batch=2))


@pytest.mark.parametrize('method',['lora','full','relora','controlnet'])
def test_real_shared_training_updates_repa_projector_in_every_method(tmp_path,monkeypatch,method):
    from moss_image_loader_test import saved_components
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from moss_image_control_training_test import dataset,train
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    stub_teacher(monkeypatch);saved_components(tmp_path)
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bucket_strategy='resize',controlnet_type='lllite',
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',**REPA))
    if method=='full':trainer=FullParameterTrainer(**options)
    elif method=='relora':trainer=ReLoRATrainer(**options,lora_rank=2,lora_alpha=2,relora_merge_every=1,restart_warmup_steps=0)
    elif method=='controlnet':trainer=ControlNetTrainer(**options,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    else:trainer=LoRATrainer(**options,lora_rank=2,lora_alpha=2)
    initial={key:value.clone() for key,value in trainer.repa_projector.state_dict().items()}
    calls=[];original=trainer.arch.train_step
    def step(owner,ctx):
        assert ctx.repa_pixels is not None and ctx.repa_pixels.shape[1]==3
        calls.append(tuple(ctx.repa_pixels.shape))
        return original(owner,ctx)
    monkeypatch.setattr(trainer.arch,'train_step',step)
    train(trainer,dataset(tmp_path),total_steps=2)
    assert calls
    assert any(not torch.equal(value,trainer.repa_projector.state_dict()[key]) for key,value in initial.items())
    assert list(trainer.output_dir.glob('*.repa.safetensors'))
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in trainer.repa_encoder.parameters())
    from core.training.checkpoint_runtime import RUNTIME_KEY,queue_runtime
    payload=torch.load(next(trainer.output_dir.glob('*_optimizer.pt')),map_location='cpu',weights_only=True)
    transport='moss-control-resized-canvas-v1' if method=='controlnet' else 'moss-shared-pixels-v1'
    assert payload[RUNTIME_KEY]['recipe']['repa_pixel_transport']==transport
    payload[RUNTIME_KEY]['recipe'].pop('repa_pixel_transport')
    if not payload[RUNTIME_KEY]['recipe']:payload[RUNTIME_KEY]['recipe']=None
    with pytest.raises(ValueError,match='runtime recipe differs'):queue_runtime(trainer,payload)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('kind',['residual','parent_hybrid'])
def test_swapped_refiner_nag_generation_uses_restored_codec(tmp_path,monkeypatch,scale,channels,kind):
    from moss_image_local_refiner_grid_test import test_actual_swap_refiner_train_export_and_resume
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    test_actual_swap_refiner_train_export_and_resume(tmp_path,monkeypatch,scale,channels,kind)
    path=tmp_path/'run'/'run_step_000002.safetensors'
    components=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='refined-swap',source_type='checkpoint',source=str(path))
    baseline,_,_=manager.generate_txt2img(params(width=64,height=32,cfg_scale=3.))
    values=params(width=64,height=32,cfg_scale=3.,nag_enable=True,nag_scale=4.,nag_sigma_end=0.,nag_negative_prompt='blur')
    images,_,_=manager.generate_txt2img(values)
    assert images[0].size==(64,32) and images[0].tobytes()!=baseline[0].tobytes()
    assert values['moss_image_actual']['sampling']['nag']['paired_evaluations']>0
    after,_,_=manager.generate_txt2img(params(width=64,height=32,cfg_scale=3.))
    assert after[0].tobytes()==baseline[0].tobytes()


def test_disabled_repa_preserves_existing_training_runtime_recipe():
    from types import SimpleNamespace
    from core.training.arch.moss_image import MossImageArchHandler
    from core.models.moss_image.training_depth import recipe
    for config in ({},{'repa_enable':False},{'blockskip_enable':True,'blockskip_front':1,'blockskip_back':1}):
        assert MossImageArchHandler().training_runtime_recipe(SimpleNamespace(config=config,transformer=torch.nn.Identity()))==recipe(config)
