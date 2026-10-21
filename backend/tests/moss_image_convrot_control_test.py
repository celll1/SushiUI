"""Control ConvRot arithmetic, continuation and reversible generation on CPU substitutes."""
from copy import deepcopy
from pathlib import Path
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import convrot_training as policy,convrot_control as replay
from core.models.moss_image.control import MossImageControl,MossControlStack
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.topology_adapter import load_session
from moss_image_native_io_training_test import compare_state

MODES=('dequant','transient_bf16','cached_bf16','prefetch_bf16')


def source(root,profile,refiner):
    if refiner:
        from moss_image_packed_frozen_refiner_adapter_test import source as equipped
        return equipped(root,profile)
    from moss_image_frozen_caption_relora_test import source as bare
    bare(root,profile,packed=True)


def owner(root,folder,mode,*,refiner=False,text=False,partitioned=False,blocks=0,resume=None,pretrained=None):
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(training_method='controlnet',seed=17,optimizer='adamw',qwen_convrot_training_forward=mode,
        gradient_checkpointing=True,gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=1,
        dit_rewiring_mode='inherit',latent_refiner='inherit' if refiner else 'off',latent_refiner_training_mode='base_only',
        dit_partition_training_enabled=partitioned,dit_partition_fixed_count=2,blocks_to_swap=blocks,block_swap_h2d_only=bool(blocks),
        block_swap_ring_size=1,lora_rank=2,lora_alpha=2,lora_dtype='fp32',text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    return ControlNetTrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',controlnet_type='lllite',
        lllite_rank=2,lllite_conditioning_channels=4,train_text_encoder=text,blocks_to_swap=blocks,
        weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=False,
        resume_from_checkpoint=resume,controlnet_pretrained_path=pretrained,train_config=config)


def stack(module,start=0,end=1000,strength=1.):
    return MossControlStack([dict(control=module,strength=strength,start=start,end=end,weights={},global_weight=1.)])


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('refiner',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_actual_control_pending_ema_preview_cold_generation(tmp_path,monkeypatch,mode,profile,refiner,partitioned,*,blocks=0,corrupt=False):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    caches=cpu_backend(monkeypatch)
    if blocks:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    source(tmp_path,profile,refiner);items=dataset(tmp_path)
    settings=dict(refiner=refiner,text=profile=='parent_hybrid',partitioned=partitioned,blocks=blocks)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',mode,**settings)
    initial=deepcopy(baseline.transformer.state_dict())
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],
        text_encoding_mode='onthefly_gpu',sample_every_n_steps=2,sample_prompts=[dict(positive='a cat',condition_image_path=items.items[0]['reference_images'][0])],
        sample_steps=1,sample_width=64,sample_height=64,sample_guidance_scale=1.,sample_image_format='png')
    train(baseline,items,**args)
    assert list(baseline.output_dir.glob('samples/*.png'))
    compare_state(initial,baseline.transformer.state_dict())
    record=baseline.moss_convrot_report['record'];assert baseline.controlnet._moss_convrot_record==record
    checkpoint=next(p for p in baseline.output_dir.glob('*000002.safetensors') if '_ema_' not in p.name)
    artifact=next(p for p in baseline.output_dir.glob('*000006.safetensors') if '_ema_' not in p.name)
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:assert policy.read_record(handle.metadata())==record
    state=torch.load(next(baseline.output_dir.glob('*000002_optimizer.pt')),map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert state['gradients'] and state['recipe']['convrot_base_forward'][policy.KEY]
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*000002*'):shutil.copy2(file,folder/file.name)
    if corrupt:
        target=folder/checkpoint.name
        with safe_open(str(target),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        changed=policy.read_record(metadata);changed['base_function']='convrot_bf16' if mode=='dequant' else 'dequantized'
        metadata[policy.KEY]=json.dumps(changed);save_file(load_file(str(target)),str(target),metadata=metadata)
        with pytest.raises(ValueError,match='base-forward'):owner(tmp_path,folder,mode,resume='latest',**settings)
        if caches:assert caches[-1].syncs>0
        return
    resumed=owner(tmp_path,folder,mode,resume='latest',**settings);train(resumed,items,'latest',**args)
    compare_state(baseline.controlnet.state_dict(),resumed.controlnet.state_dict())
    compare_state(baseline.text_encoder.state_dict(),resumed.text_encoder.state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    compare_state(baseline.ema_shadow,resumed.ema_shadow)
    assert resumed.lr_scheduler.last_epoch==baseline.lr_scheduler.last_epoch
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.vae_alignment import codec_contract
    from core.models.moss_image.control_global import bind
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16);model=parts['transformer'].eval()
    loaded=MossImageControl.load(artifact,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval();bind(loaded,model)
    selected=stack(loaded);session=make_session(str,lambda *a:None);components=[component(model),text_component(parts['text_encoder'])]
    files=load_session(session,[dict(path=str(artifact),apply_to_unet=False)] if settings['text'] else [],model,components[0],components[1:])
    restore=replay.install_generation(session,files,model,selected,components[0]);selected.set_step(4,8)
    try:
        baseline.transformer.eval();baseline.text_encoder.eval();baseline.controlnet.eval();parts['text_encoder'].eval()
        text,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        actual,amask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        x=torch.randn(1,8,4,4);t=torch.tensor([400.]);pixels=torch.rand(1,3,64,64)
        with torch.no_grad():
            expected=baseline.transformer(x,t,text,mask,control=baseline.controlnet,control_images=pixels).sample
            result=model(x,t,actual,amask,control=selected,control_images=[pixels]).sample
        torch.testing.assert_close(result,expected,atol=.003,rtol=.003)
        assert policy.describe(model)['declared_adapters']
    finally:restore();session.unload(components)
    assert not getattr(loaded,'_moss_convrot_bound',None)
    if mode=='prefetch_bf16':assert caches and all(cache.peak<=cache.limit for cache in caches)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_transient_control_h2d_streaming(tmp_path,monkeypatch,profile):
    test_actual_control_pending_ema_preview_cold_generation(tmp_path,monkeypatch,'transient_bf16',profile,True,True,blocks=3)


@pytest.mark.parametrize('mode',MODES)
def test_changed_control_base_function_refuses_before_resume(tmp_path,monkeypatch,mode):
    test_actual_control_pending_ema_preview_cold_generation(tmp_path,monkeypatch,mode,'native',True,False,corrupt=True)


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
@pytest.mark.parametrize('refiner',[False,True])
def test_control_windows_zero_cleanup_and_required_registration(tmp_path,monkeypatch,function,refiner):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.vae_alignment import codec_contract
    from core.models.moss_image.control_global import bind
    from core.adapters.composite import CompositeAdapterLayer
    cpu_backend(monkeypatch);source(tmp_path,'native',refiner);model=load_transformer(tmp_path/'base',dtype=torch.bfloat16).eval()
    module=MossImageControl(model.config,rank=2,conditioning_channels=4,codec_geometry=codec_contract(model)).eval()
    with torch.no_grad():
        for p in module.parameters():p.normal_(std=.03)
    module._moss_convrot_record=dict(format=policy.FORMAT,base_function=function,targets=sorted(policy.packed(model)))
    if refiner:
        from core.models.moss_image.frozen_refiner import declaration
        module._moss_frozen_refiner_record=declaration(model)
    path=tmp_path/'control.safetensors';module.save(path);loaded=MossImageControl.load(path,model.config,codec_geometry=codec_contract(model)).eval();bind(loaded,model)
    selected=stack(loaded,250,750);selected.set_step(4,10)
    args=(torch.randn(1,8,4,4),torch.tensor([400.]),torch.randn(1,5,256,dtype=torch.bfloat16));pixels=torch.rand(1,3,64,64)
    before=deepcopy(model.state_dict());session=make_session(str,lambda *a:None);part=component(model)
    load_session(session,[],model,part)
    with torch.no_grad():
        native=model(*args).sample
        with pytest.raises(ValueError,match='registered'):model(*args,control=selected,control_images=[pixels])
    restore=replay.install_generation(session,[],model,selected,part)
    try:
        with torch.no_grad():
            assert torch.isfinite(model(*args,control=selected,control_images=[pixels]).sample).all()
            for step in (0,8,9):
                selected.set_step(step,10);torch.testing.assert_close(model(*args,control=selected,control_images=[pixels]).sample,native,atol=0,rtol=0)
            selected.set_step(4,10);selected.entries[0]['strength']=0
            torch.testing.assert_close(model(*args,control=selected,control_images=[pixels]).sample,native,atol=0,rtol=0)
    finally:restore();session.release()
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    compare_state(before,model.state_dict())


@pytest.mark.parametrize('mode',MODES)
def test_public_control_convrot_create_edit_yaml(tmp_path,monkeypatch,mode):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native',True)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='inherit',qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16'))


def generation_fixture(tmp_path,monkeypatch,function='convrot_bf16'):
    from moss_image_convrot_cpu_backend import cpu_backend
    from core.models.moss_image.model import load_transformer
    cpu_backend(monkeypatch);source(tmp_path,'native',False);model=load_transformer(tmp_path/'base',dtype=torch.bfloat16).eval()
    module=MossImageControl(model.config,rank=2,conditioning_channels=4).eval()
    module._moss_convrot_record=dict(format=policy.FORMAT,base_function=function,targets=sorted(policy.packed(model)))
    session=make_session(str,lambda *a:None);part=component(model);load_session(session,[],model,part)
    return model,module,session,part


@pytest.mark.parametrize('conflict',['control','native_control','native_adapter','declared_adapter','fp8_control','fp8_adapter','fp8_base'])
def test_conflicting_base_functions_refuse_before_mutation(tmp_path,monkeypatch,conflict):
    from types import SimpleNamespace
    from core.adapters.composite import CompositeAdapterLayer
    model,module,session,part=generation_fixture(tmp_path,monkeypatch,'dequantized');files=[];selected=stack(module)
    if conflict.startswith('fp8_'):
        from moss_image_fp8_base_test import trainer_and_source
        from core.models.moss_image.fp8_base import KEY
        trained,_=trainer_and_source();record=trained._moss_fp8_record
        if conflict=='fp8_control':module._moss_fp8_record=record
        elif conflict=='fp8_base':model._moss_fp8_generation=[object()]
        else:files=[SimpleNamespace(metadata={KEY:json.dumps(record)},name='fp8-adapter',branch_name='fp8')]
    elif conflict in ('control','native_control'):
        other=deepcopy(module)
        other._moss_convrot_record=None if conflict=='native_control' else dict(module._moss_convrot_record,base_function='convrot_bf16')
        selected=MossControlStack([dict(control=m,strength=1.,start=0,end=1000,weights={},global_weight=1.) for m in (module,other)])
    else:
        record=dict(module._moss_convrot_record,base_function='convrot_bf16')
        files=[SimpleNamespace(metadata={} if conflict=='native_adapter' else {policy.KEY:json.dumps(record)},name='adapter',branch_name='adapter')]
    try:
        with pytest.raises(ValueError,match='conflicting'):replay.install_generation(session,files,model,selected,part)
        assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
        assert policy.describe(model) is None and getattr(module,'_moss_convrot_bound',None) is None
    finally:session.release()


@pytest.mark.parametrize('damage',['missing','function','targets','malformed'])
def test_registered_control_drift_refuses_before_layers(tmp_path,monkeypatch,damage):
    model,module,session,part=generation_fixture(tmp_path,monkeypatch);selected=stack(module)
    restore=replay.install_generation(session,[],model,selected,part);calls=[]
    hook=model.layers[0].register_forward_pre_hook(lambda *_:calls.append(1))
    args=(torch.zeros(1,8,4,4),torch.tensor([400.]),torch.zeros(1,5,256,dtype=torch.bfloat16));pixels=torch.zeros(1,3,64,64)
    try:
        with torch.no_grad():assert torch.isfinite(model(*args,control=selected,control_images=[pixels]).sample).all()
        assert calls;calls.clear()
        if damage=='missing':del module._moss_convrot_record
        elif damage=='function':module._moss_convrot_record['base_function']='dequantized'
        elif damage=='targets':module._moss_convrot_record['targets'].pop()
        else:module._moss_convrot_record=object()
        with pytest.raises(ValueError,match='ConvRot'):model(*args,control=selected,control_images=[pixels])
        assert not calls
    finally:hook.remove();restore();session.release()


def test_registration_failure_rolls_back_and_can_retry(tmp_path,monkeypatch):
    from core.adapters.composite import CompositeAdapterLayer
    model,module,session,part=generation_fixture(tmp_path,monkeypatch);selected=stack(module)
    original=session.own_cleanup
    def fail(*a):raise RuntimeError('cleanup registration failed')
    session.own_cleanup=fail
    with pytest.raises(RuntimeError,match='registration'):replay.install_generation(session,[],model,selected,part)
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    assert policy.describe(model) is None and getattr(module,'_moss_convrot_bound',None) is None
    session.own_cleanup=original;restore=replay.install_generation(session,[],model,selected,part)
    restore();session.release()


def test_matching_lora_requests_survive_control_cleanup(tmp_path,monkeypatch):
    from moss_image_convrot_generation_test import artifact
    from core.adapters.composite import CompositeAdapterLayer
    model,module,session,part=generation_fixture(tmp_path,monkeypatch)
    path,_,_=artifact(tmp_path,model,'convrot_bf16')
    files=load_session(session,[dict(path=str(path))],model,part);before=len(model._moss_convrot_generation)
    selected=stack(module);restore=replay.install_generation(session,files,model,selected,part)
    assert len(model._moss_convrot_generation)>before
    restore();assert len(model._moss_convrot_generation)==before
    assert any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    session.release();assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())


@pytest.mark.parametrize('fails',[False,True])
def test_control_train_finally_releases_prefetch(monkeypatch,fails):
    from types import SimpleNamespace
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.training.base_trainer import BaseTrainer
    from core.models.moss_image import optimizer_groups
    from moss_image_convrot_training_test import model
    trainer=ControlNetTrainer.__new__(ControlNetTrainer);trainer.is_moss_image=True;trainer.transformer=model();events=[]
    cache=SimpleNamespace(stream=SimpleNamespace(synchronize=lambda:events.append('sync')))
    trainer.transformer._moss_convrot_cache=cache
    trainer.transformer.layers[0].q._frozen_training_prefetch_cache=cache
    monkeypatch.setattr(optimizer_groups,'close',lambda t:events.append('close'))
    def run(*a,**k):
        if fails:raise RuntimeError('training failed')
        return 'done'
    monkeypatch.setattr(BaseTrainer,'train',run)
    if fails:
        with pytest.raises(RuntimeError,match='training failed'):trainer.train()
    else:assert trainer.train()=='done'
    assert events==['close','sync'] and trainer.transformer._moss_convrot_cache is None


@pytest.mark.parametrize('damage',['format','function','targets','record_type','nonjson'])
def test_control_save_rejects_malformed_execution_before_publish(tmp_path,monkeypatch,damage):
    model,module,session,part=generation_fixture(tmp_path,monkeypatch)
    if damage=='format':module._moss_convrot_record['format']='other'
    elif damage=='function':module._moss_convrot_record['base_function']='other'
    elif damage=='targets':module._moss_convrot_record['targets']=[]
    elif damage=='record_type':module._moss_convrot_record=[]
    else:module._moss_convrot_record=object()
    target=tmp_path/'invalid.safetensors'
    try:
        with pytest.raises(ValueError):module.save(target)
        assert not target.exists() and not target.with_name(target.name+'.tmp').exists()
    finally:session.release()


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
@pytest.mark.parametrize('refiner',[False,True])
def test_production_pipeline_png_cancel_and_full_restore(tmp_path,monkeypatch,function,refiner):
    import numpy as np
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.vae_alignment import codec_contract
    from core.adapters.composite import CompositeAdapterLayer
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_generation_backend_test import params
    from utils import image_utils
    cpu_backend(monkeypatch);source(tmp_path,'native',refiner)
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16);model=parts['transformer']
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    before=deepcopy(model.state_dict())
    module=MossImageControl(model.config,rank=2,conditioning_channels=4,codec_geometry=codec_contract(model))
    module._moss_convrot_record=dict(format=policy.FORMAT,base_function=function,targets=sorted(policy.packed(model)))
    if refiner:
        from core.models.moss_image.frozen_refiner import declaration
        module._moss_frozen_refiner_record=declaration(model)
    with torch.no_grad():
        for p in module.parameters():p.normal_(std=.03)
    path=tmp_path/'pipeline-control.safetensors';module.save(path)
    image=Image.new('RGB',(64,64),(40,180,90))
    def values(strength=.7):
        return params(width=64,height=64,steps=4,cfg_scale=1.,controlnets=[{}],
            controlnet_images=[dict(model_path=str(path),strength=strength,start_step=250,end_step=1000,image=image)])
    plain,_,_=manager.generate_txt2img(params(width=64,height=64,steps=4,cfg_scale=1.))
    off,_,_=manager.generate_txt2img(values(0.))
    assert np.array_equal(np.asarray(off[0]),np.asarray(plain[0]))
    request=values();images,_,_=manager.generate_txt2img(request)
    actual=request['moss_image_actual'];record=actual['controls'][0]['convrot_base_forward']
    assert record['base_function']==function
    assert actual['sampling']['convrot_base_forward']['declared_adapters'][0]['base_function']==function
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='control.png')
    with Image.open(tmp_path/name) as saved:assert json.loads(saved.info['moss_image_actual'])['controls'][0]['convrot_base_forward']==record
    def cancel(*args):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_txt2img(values(),progress_callback=cancel)
    assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    assert not getattr(model,'_moss_convrot_generation',[])
    compare_state(before,model.state_dict())


@pytest.mark.parametrize('mode',MODES)
def test_weights_only_seed_and_seed_free_normal_resume(tmp_path,monkeypatch,mode):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_control_training_test import dataset,train
    from core.models.moss_image.frozen_refiner import metadata as refiner_metadata
    from core.models.moss_image.control_initialization import ATTR,KEY
    cpu_backend(monkeypatch);source(tmp_path,'native',True);items=dataset(tmp_path)
    seed=owner(tmp_path,tmp_path/'seed-run',mode,refiner=True)
    with torch.no_grad():
        for p in seed.controlnet.parameters():p.normal_(std=.03)
    path=tmp_path/'seed_control_step_000003.safetensors'
    seed.controlnet.save(path,step=3,epoch=1,extra_metadata=refiner_metadata(seed))
    baseline=owner(tmp_path,tmp_path/'initialized'/'run',mode,refiner=True,pretrained=str(path))
    compare_state(seed.controlnet.state_dict(),baseline.controlnet.state_dict())
    assert getattr(baseline.adapter,ATTR)['source_step']==3
    args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64])
    train(baseline,items,**args)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*000002*'):shutil.copy2(file,folder/file.name)
    path.rename(tmp_path/'retained_seed_payload.safetensors')
    resumed=owner(tmp_path,folder,mode,refiner=True,resume='latest');train(resumed,items,'latest',**args)
    compare_state(baseline.controlnet.state_dict(),resumed.controlnet.state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert getattr(resumed.adapter,ATTR)==getattr(baseline.adapter,ATTR)
    with safe_open(str(next(resumed.output_dir.glob('*000006.safetensors'))),framework='pt',device='cpu') as handle:
        assert KEY in handle.metadata() and policy.read_record(handle.metadata())==resumed.controlnet._moss_convrot_record
    policy.release_cache(seed.transformer,'cpu')


@pytest.mark.parametrize('first_closes_first',[False,True])
def test_nested_control_registration_cleanup_order(tmp_path,monkeypatch,first_closes_first):
    from core.adapters.composite import CompositeAdapterLayer
    model,module,session,part=generation_fixture(tmp_path,monkeypatch);selected=stack(module)
    first=replay.install_generation(session,[],model,selected,part);second=replay.install_generation(session,[],model,selected,part)
    if first_closes_first:first();replay.validate_base(model,selected);second()
    else:second();replay.validate_base(model,selected);first()
    session.release();assert not any(isinstance(m,CompositeAdapterLayer) for m in model.modules())
    assert getattr(module,'_moss_convrot_bound',None) is None and not getattr(model,'_moss_convrot_generation',[])


def test_fp8_convrot_dual_header_refuses_before_weights(tmp_path,monkeypatch):
    import safetensors.torch
    from core.models.moss_image import fp8_base
    from moss_image_fp8_base_test import trainer_and_source
    model,module,session,part=generation_fixture(tmp_path,monkeypatch)
    path=tmp_path/'valid-control.safetensors';module.save(path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    trainer,_=trainer_and_source();metadata.update(fp8_base.metadata(trainer.transformer))
    save_file(load_file(str(path)),str(path),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('Invalid header loaded tensors')
    monkeypatch.setattr(safetensors.torch,'load_file',forbidden)
    try:
        with pytest.raises(ValueError,match='cannot combine'):MossImageControl.load(path,model.config)
    finally:session.release()
