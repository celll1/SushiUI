"""Optimized Full artifacts feed actual workers and subsequent adapter training."""
from pathlib import Path
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from core.models.moss_image import execution,convrot_training as policy
from moss_image_full_convrot_test import owner,source


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
def test_public_worker_uses_full_refiner_only_convrot(tmp_path,monkeypatch,mode):
    from moss_image_convrot_cpu_backend import cpu_backend
    import moss_image_online_runner_test as worker
    cpu_backend(monkeypatch);root=tmp_path/'optimized-source';root.mkdir();source(root,'native')
    original=worker.public
    def public(*args,**kwargs):
        kwargs['model_path_override']=str(root/'base')
        return original(*args,**kwargs)
    monkeypatch.setattr(worker,'public',public)
    instances=worker.test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,'full_finetune',True,'priority',return_instances=True,
        extra_options=dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16',gradient_checkpointing=True,
            latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,dit_rewiring_mode='inherit'))
    assert len(instances)==1;trainer=instances[0]
    assert trainer.moss_convrot_report['mode']==mode and trainer._optimizer_update_step==2
    assert execution.receipt(trainer.transformer)['policy']=='convrot_bf16'
    assert getattr(trainer.transformer,'_moss_convrot_cache',None) is None
    assert all(not p.requires_grad for name,p in trainer.transformer.named_parameters() if not name.startswith('latent_detail_refiner.'))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_full_optimized_source_auto_adapter_training_and_generation(tmp_path,monkeypatch,method,profile):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_control_training_test import dataset,train
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import component,make_session
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl,MossControlStack
    from core.models.moss_image.control_global import bind
    from core.models.moss_image.convrot_control import install_generation
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.vae_alignment import codec_contract
    cpu_backend(monkeypatch);source(tmp_path,profile)
    full=owner(tmp_path,tmp_path/'full-run','prefetch_bf16',profile=profile)
    path=full.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors');policy.release_cache(full.transformer,'cpu')
    config=dict(training_method=method,seed=17,optimizer='adamw',qwen_convrot_training_forward='auto',gradient_checkpointing=True,
        latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',gradient_accumulation_steps=3,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    common=dict(model_path=str(path),output_dir=str(tmp_path/'adapter'/'run'),device='cpu',weight_dtype='bf16',training_dtype='bf16',
        vae_dtype='fp32',mixed_precision=False,train_config=config)
    if method=='lora':trainer=LoRATrainer(**common,lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    else:trainer=ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    assert trainer.moss_convrot_report['record']['base_function']=='convrot_bf16'
    before=deepcopy(trainer.transformer.latent_detail_refiner.state_dict());items=dataset(tmp_path)
    train(trainer,items,total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    for key,value in before.items():assert torch.equal(value,trainer.transformer.latent_detail_refiner.state_dict()[key])
    artifact=next(p for p in trainer.output_dir.glob('*000006.safetensors') if '_ema_' not in p.name)
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:assert policy.read_record(handle.metadata())['base_function']=='convrot_bf16'
    parts=load_components(path,torch_dtype=torch.bfloat16);model=parts['transformer'].eval()
    session=make_session(str,lambda *a:None);part=component(model);control=None;restore=lambda:None
    if method=='lora':load_session(session,[dict(path=str(artifact))],model,part)
    else:
        load_session(session,[],model,part)
        module=MossImageControl.load(artifact,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval();bind(module,model)
        control=MossControlStack([dict(control=module,strength=1.,start=0,end=1000,weights={},global_weight=1.)])
        restore=install_generation(session,[],model,control,part)
    try:
        trainer.transformer.eval()
        if method=='controlnet':trainer.controlnet.eval()
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        x=torch.randn(1,8,4,4);time=torch.tensor([400.]);pixels=torch.rand(1,3,64,64)
        with torch.no_grad():
            expected=trainer.transformer(x,time,text,mask,**(dict(control=trainer.controlnet,control_images=pixels) if control is not None else {})).sample
            actual=model(x,time,text,mask,**(dict(control=control,control_images=[pixels]) if control is not None else {})).sample
        torch.testing.assert_close(actual,expected,atol=.003,rtol=.003)
    finally:restore();session.release()


@pytest.mark.parametrize('mode',['joint','base_only'])
def test_optimized_full_source_refuses_mutable_ownership_before_loading(tmp_path,monkeypatch,mode):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.training_options import preflight_training
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','transient_bf16')
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors')
    with pytest.raises(ValueError,match='refiner_only'):
        preflight_training(dict(base_model_path=str(path),training_method='full_finetune',latent_refiner='inherit',
            latent_refiner_training_mode=mode,bundle_vae=True,weight_dtype='bf16',training_dtype='bf16'),method='full_finetune')


@pytest.mark.parametrize('damage',['format','targets','compute','force','fused','owner','mode','missing'])
def test_saved_full_source_execution_guard_before_layers(tmp_path,monkeypatch,damage):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.model import load_transformer
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','prefetch_bf16')
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors');policy.release_cache(trainer.transformer,'cpu')
    model=load_transformer(path,dtype=torch.bfloat16).requires_grad_(False).eval();model.local_refiner_training_mode='refiner_only'
    model.latent_detail_refiner.requires_grad_(True);calls=[];hook=model.layers[0].register_forward_pre_hook(lambda *_:calls.append(1))
    args=(torch.zeros(1,8,4,4),torch.tensor([400.]),torch.zeros(1,5,256,dtype=torch.bfloat16))
    try:
        with torch.no_grad():assert torch.isfinite(model(*args).sample).all()
        assert calls;calls.clear();child=next(iter(policy.packed(model).values()))
        if damage=='format':model._moss_dit_execution['format']='other'
        elif damage=='targets':model._moss_dit_execution['targets'].pop()
        elif damage=='compute':child.compute_dtype=torch.float32
        elif damage=='force':child._force_dequant=True
        elif damage=='fused':child._frozen_training_fused=False
        elif damage=='owner':next(p for name,p in model.named_parameters() if not name.startswith('latent_detail_refiner.')).requires_grad_(True)
        elif damage=='mode':model.local_refiner_training_mode='joint'
        else:del model._moss_dit_execution
        with pytest.raises(ValueError,match='MOSS'):model(*args)
        assert not calls
    finally:hook.remove()


def test_saved_kernel_enforces_activation_dtype_and_dequant_override_clears_guard(tmp_path,monkeypatch):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.model import load_transformer
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','transient_bf16')
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors')
    model=load_transformer(path,dtype=torch.bfloat16);child=next(iter(policy.packed(model).values()))
    with pytest.raises(ValueError,match='BF16 activations'):child(torch.zeros(1,child.in_features))
    decoded=owner(tmp_path,tmp_path/'decoded','dequant',model_path=path,inherit=True)
    child=next(iter(policy.packed(decoded.transformer).values()))
    assert torch.isfinite(child(torch.zeros(1,child.in_features))).all()
    assert execution.receipt(decoded.transformer)['policy']=='decoded_weight'


def test_optimized_full_pipeline_png_metadata_and_cancel(tmp_path,monkeypatch):
    import json
    from PIL import Image
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','prefetch_bf16')
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors');policy.release_cache(trainer.transformer,'cpu')
    parts=load_components(path,torch_dtype=torch.bfloat16);model=parts['transformer'];before=deepcopy(model.state_dict())
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='safetensors',source=str(path))
    request=params(width=64,height=64,steps=2,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert request['moss_image_actual']['checkpoint_execution']['format']==execution.OPTIMIZED_FORMAT
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    filename=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='full.png')
    with Image.open(tmp_path/filename) as saved:assert json.loads(saved.info['moss_image_actual'])['checkpoint_execution']['policy']=='convrot_bf16'
    def cancel(*a):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_txt2img(params(width=64,height=64,steps=2,cfg_scale=1.),progress_callback=cancel)
    for key,value in model.state_dict().items():torch.testing.assert_close(value,before[key],atol=0,rtol=0)
    assert execution.metadata_for(model) and not torch.cuda.is_initialized()



def test_failed_training_admission_preserves_saved_activation_guard(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.model import load_transformer
    configure=policy.configure_training
    cpu_backend(monkeypatch);source(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run','transient_bf16')
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors');model=load_transformer(path,dtype=torch.bfloat16)
    handles=list(model._moss_saved_convrot_activation_hooks)
    invalid=SimpleNamespace(transformer=model,config=dict(training_method='lora',qwen_convrot_training_forward='cached_bf16',
        weight_dtype='bf16',training_dtype='bf16'),device='cpu',weight_dtype=torch.bfloat16,training_dtype=torch.bfloat16)
    with pytest.raises(ValueError,match='CUDA'):configure(invalid)
    assert model._moss_saved_convrot_activation_hooks==handles and execution.metadata_for(model)
    child=next(iter(policy.packed(model).values()))
    with pytest.raises(ValueError,match='BF16 activations'):child(torch.zeros(1,child.in_features))


@pytest.mark.parametrize('fails',[False,True])
def test_full_train_finally_releases_prefetch(monkeypatch,fails):
    from types import SimpleNamespace
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.base_trainer import BaseTrainer
    from core.models.moss_image import optimizer_groups
    from moss_image_convrot_training_test import model
    trainer=FullParameterTrainer.__new__(FullParameterTrainer);trainer.is_moss_image=True;trainer.transformer=model();events=[]
    cache=SimpleNamespace(stream=SimpleNamespace(synchronize=lambda:events.append('sync')))
    trainer.transformer._moss_convrot_cache=cache;trainer.transformer.layers[0].q._frozen_training_prefetch_cache=cache
    monkeypatch.setattr(optimizer_groups,'close',lambda t:events.append('close'))
    def run(*a,**k):
        if fails:raise RuntimeError('training failed')
        return 'done'
    monkeypatch.setattr(BaseTrainer,'train',run)
    if fails:
        with pytest.raises(RuntimeError,match='training failed'):trainer.train()
    else:assert trainer.train()=='done'
    assert events==['close','sync'] and trainer.transformer._moss_convrot_cache is None
