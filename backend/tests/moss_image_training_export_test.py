"""CPU MOSS Full inference export preserves resumable sources and artifact semantics."""
import asyncio,json,threading
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open
from moss_image_relora_materialization_test import source
from moss_image_full_text_test import owner,dataset,train
from core.training.moss_full_export import export_moss_full_checkpoint,inventory
from api import training_export_job as job


def digest_tree(root):
    from core.models.moss_image.conversion import sha256_file
    return {path.relative_to(root).as_posix():sha256_file(path) for path in root.rglob('*') if path.is_file()}


def checkpoint(tmp_path,*,text_only=False,parent=False,precision='fp32',sharded=False,monkeypatch=None):
    import core.models.common.quantized_export as export
    source(tmp_path,parent=parent,text_packed=False)
    trainer=owner(tmp_path,tmp_path/'run',joint=not text_only,output_dtype=precision,full_finetune_dequantize_int8_base=True)
    if sharded:monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    train(trainer,dataset(tmp_path),total_steps=1)
    paths=list(trainer.output_dir.glob('run_step_000001.safetensors*'))
    path=next(path for path in paths if path.name.endswith(('.safetensors','.index.json')))
    return path,trainer


@pytest.mark.parametrize('text_only,parent,precision,sharded',[(False,False,'fp32',False),(False,True,'bf16',True),(True,False,'fp32',False)])
def test_export_reload_generation_and_source_retention(tmp_path,monkeypatch,text_only,parent,precision,sharded):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import receipt
    from core.models.moss_image.conversion import eligible_linears
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    path,trainer=checkpoint(tmp_path,text_only=text_only,parent=parent,precision=precision,sharded=sharded,monkeypatch=monkeypatch)
    root=path.parent;before=digest_tree(root)
    result=job.export_run(1801,'run',root)
    assert result['state']=='completed' and not job.job_is_running(1801)
    target=Path(result['path']);assert target.is_file()
    assert all(digest_tree(root)[name]==value for name,value in before.items())
    original=load_components(path,torch_dtype=torch.float32);loaded=load_components(target,torch_dtype=torch.float32)
    from core.models.common.single_file_format import read_metadata
    saved=read_metadata(str(path))
    assert loaded['provenance']==dict(kind='training_export',format='int8_convrot',source=path.name,step=saved['step'],epoch=saved['epoch'])
    assert getattr(loaded['transformer'],'_residual_unet_spec',None)==getattr(original['transformer'],'_residual_unet_spec',None)
    assert receipt(loaded['transformer'])==receipt(original['transformer'])
    for key,value in original['text_encoder'].state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[key])
    old=original['transformer'].state_dict();new=loaded['transformer'].state_dict()
    for name in eligible_linears(trainer.transformer.config):
        key=name+'.weight'
        if old[key].dtype==torch.int8:
            for suffix in ('.weight','.weight_scale','.comfy_quant'):assert torch.equal(old[name+suffix],new[name+suffix])
        else:
            recovered=torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(new[key],new[name+'.weight_scale'].reshape(-1,1),256,0)
            assert (recovered-old[key]).norm()/old[key].norm().clamp_min(1e-12)<.05
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='full-export',source_type='safetensors',source=str(target))
    request=params(steps=2,cfg_scale=1.)
    assert manager.generate_txt2img(request)[0]
    assert request['moss_image_actual']['provenance']==loaded['provenance']
    assert job.start_export(1801,'run',root)==result
    with pytest.raises(FileExistsError):export_moss_full_checkpoint(path,root)
    assert job.export_run(1801,'run',root,overwrite=True)['state']=='completed'


@pytest.mark.parametrize('failure',['conversion','publication'])
def test_export_failure_preserves_old_export_and_training_source(tmp_path,monkeypatch,failure):
    import core.training.moss_full_export as module
    path,_=checkpoint(tmp_path);root=path.parent
    published=export_moss_full_checkpoint(path,root);before=digest_tree(published.parent)
    original={name:value for name,value in digest_tree(root).items() if not name.startswith('exports/')}
    if failure=='conversion':
        monkeypatch.setattr(module,'rotate_and_quantize',lambda *a,**k:(_ for _ in ()).throw(OSError('injected conversion')))
    else:
        replace=module.os.replace
        def fail(source_path,target):
            if Path(source_path).name=='artifact' and Path(target)==published.parent:raise OSError('injected publication')
            return replace(source_path,target)
        monkeypatch.setattr(module.os,'replace',fail)
    with pytest.raises(OSError,match='injected'):job.export_run(1802,'run',root,overwrite=True)
    assert job.export_status(root,1802)['state']=='failed' and not job.job_is_running(1802)
    assert digest_tree(published.parent)==before
    assert {name:value for name,value in digest_tree(root).items() if not name.startswith('exports/')}==original
    assert not (root/'exports/.int8_convrot_previous').exists()
    assert not list((root/'exports').glob('.moss_int8_convrot_*'))


def test_public_create_edit_yaml_and_manual_export(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    from api import routes
    path,trainer=checkpoint(tmp_path)
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'full_finetune',return_config=True,
        model_path_override=str(tmp_path/'base'),extra_training_options=dict(training_export_format='int8_convrot'))
    assert process['train']['training_export_format']=='int8_convrot'
    run=SimpleNamespace(id=1803,run_name='run',output_dir=str(path.parent),training_method='full_finetune',base_model_path=str(tmp_path/'base'),status='completed')
    db=SimpleNamespace(query=lambda *a:SimpleNamespace(filter=lambda *a:SimpleNamespace(first=lambda:run)))
    monkeypatch.setattr(routes.training_process_manager,'is_live',lambda _:False)
    threads=[];native=threading.Thread
    def start(*args,**kwargs):
        value=native(*args,**kwargs);threads.append(value);return value
    monkeypatch.setattr(job.threading,'Thread',start)
    assert asyncio.run(routes.start_training_export(run.id,routes.TrainingExportRequest(),db))['state']=='queued'
    threads[0].join(30);assert not threads[0].is_alive()
    assert job.export_status(path.parent,run.id)['state']=='completed'


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_non_full_export_refused_before_loading(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(training_export_format='int8_convrot'),method=method)


@pytest.mark.parametrize('damage',['marker','scale','map','full_metadata'])
def test_malformed_source_cannot_publish(tmp_path,damage):
    path,_=checkpoint(tmp_path,text_only=True)
    values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    if damage=='marker':values[next(key for key in values if key.endswith('.comfy_quant'))]=torch.tensor([0],dtype=torch.uint8)
    elif damage=='scale':values[next(key for key in values if key.endswith('.weight_scale'))].zero_()
    elif damage=='full_metadata':metadata.pop('moss_full_dequantized_from_int8')
    else:
        path=path.with_name('bad.safetensors.index.json')
        path.write_text(json.dumps(dict(metadata=metadata,weight_map={'weight':'../escape.safetensors'})),encoding='utf-8')
    if damage!='map':save_file(values,str(path),metadata=metadata)
    with pytest.raises((ValueError,RuntimeError)):export_moss_full_checkpoint(path,path.parent)
    assert not (path.parent/'exports/int8_convrot').exists()


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid'])
def test_equipped_export_preserves_extra_payload_and_bundled_codec(tmp_path,profile):
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.loader import load_components
    source(tmp_path,text_packed=False)
    file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    model=load_transformer(file,dtype=torch.float32);restore_topology(model,topology(model,profile))
    save_file(model.state_dict(),str(file),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',joint=True,full_finetune_dequantize_int8_base=True,bundle_vae=True)
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('run_step_000001.safetensors'))
    target=export_moss_full_checkpoint(path,path.parent)
    loaded=load_components(target,torch_dtype=torch.float32)
    assert loaded['transformer']._residual_unet_spec==trainer.transformer._residual_unet_spec
    original=load_file(str(path));converted=load_file(str(target))
    for key,value in original.items():
        if key.startswith(('rewiring_modules.','rewiring_preservation.','vae.')):assert torch.equal(value,converted[key])
    assert loaded['codec_identity'] is not None


def test_external_packed_text_conditioner_is_retained(tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    source(tmp_path)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        train_unet=True,train_text_encoder=False,weight_dtype='fp32',training_dtype='fp32',output_dtype='fp32',
        mixed_precision=False,vae_dtype='fp32',train_config=dict(seed=17,full_finetune_dequantize_int8_base=True))
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('run_step_000001.safetensors'));target=export_moss_full_checkpoint(path,path.parent)
    loaded=load_components(target,torch_dtype=torch.float32)
    assert loaded['full_text_record'] is None
    assert any(key.endswith('.comfy_quant') for key in loaded['text_encoder'].state_dict())
    for key,value in trainer.text_encoder.state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[key])


@pytest.mark.parametrize('profile',['native','gated','parent','hybrid','parent_hybrid'])
def test_refiner_export_uses_declared_decoded_execution(tmp_path,profile):
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.loader import load_components
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source(tmp_path,text_packed=False)
    if profile!='native':
        file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        model=load_transformer(file,dtype=torch.float32);restore_topology(model,topology(model,profile))
        save_file(model.state_dict(),str(file),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',joint=True,full_finetune_dequantize_int8_base=True,
        latent_refiner='attach',latent_refiner_width=6,bundle_vae=True)
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('run_step_000001.safetensors'));target=export_moss_full_checkpoint(path,path.parent)
    loaded=load_components(target,torch_dtype=torch.float32)
    model=loaded['transformer'];dense=load_components(target,torch_dtype=torch.float32)['transformer']
    assert materialize_convrot_linears(dense,torch.float32)>0
    dense.__dict__.pop('_moss_dit_execution',None)
    x=torch.ones(1,8,2,2);time=torch.tensor([400.]);text=torch.ones(1,3,256)
    with torch.no_grad():
        actual=model(x,time,text).sample;expected=dense(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    for key,value in trainer.transformer.latent_detail_refiner.state_dict().items():assert torch.equal(value,model.latent_detail_refiner.state_dict()[key])
    with pytest.raises(ValueError,match='refiner'):model(x,time,text)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='refiner-export',source_type='safetensors',source=str(target))
    request=params(width=64,height=32,steps=2,cfg_scale=1.)
    assert manager.generate_txt2img(request)[0]
    assert request['moss_image_actual']['checkpoint_execution']['policy']=='decoded_weight'


@pytest.mark.parametrize('prefix',['layers.','text_encoder.'])
def test_incomplete_full_source_is_refused(tmp_path,prefix):
    path,_=checkpoint(tmp_path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));values.pop(next(key for key in values if key.startswith(prefix)))
    save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='incomplete'):export_moss_full_checkpoint(path,path.parent)
    assert not (path.parent/'exports/int8_convrot').exists()


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_full_text_and_refiner_can_continue_then_export(tmp_path,mode):
    import shutil
    source(tmp_path,text_packed=False)
    settings=dict(joint=True,full_finetune_dequantize_int8_base=True,latent_refiner='attach',latent_refiner_width=6,bundle_vae=True,latent_refiner_training_mode=mode,checkpointing=True)
    if mode=='base_only':
        initial=owner(tmp_path,tmp_path/'initial'/'run',**dict(settings,latent_refiner_training_mode='joint'))
        train(initial,dataset(tmp_path),total_steps=1)
        settings['model_path']=next(initial.output_dir.glob('run_step_000001.safetensors'))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',**settings)
    observed=[];check=baseline.transformer._should_checkpoint_block
    def observe(index):
        result=check(index)
        if getattr(baseline.transformer,'_moss_refiner_conditioning_grad',False):observed.append(result)
        return result
    baseline.transformer._should_checkpoint_block=observe
    before={name:deepcopy(getattr(baseline,name).state_dict()) for name in ('transformer','text_encoder')}
    data=dataset(tmp_path);train(baseline,data,total_steps=3)
    if mode=='refiner_only':assert observed and all(observed) and not baseline.transformer._moss_refiner_conditioning_grad
    assert any(not torch.equal(value,baseline.text_encoder.state_dict()[key]) for key,value in before['text_encoder'].items())
    changed={key for key,value in before['transformer'].items() if not torch.equal(value,baseline.transformer.state_dict()[key])}
    assert any(key.startswith('latent_detail_refiner.') for key in changed)==(mode!='base_only')
    assert any(not key.startswith('latent_detail_refiner.') for key in changed)==(mode!='refiner_only')
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000001*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,resume='latest',**settings);train(resumed,data,'latest',total_steps=3)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)
    assert export_moss_full_checkpoint(next(destination.glob('run_step_000003.safetensors')),destination).is_file()


@pytest.mark.parametrize('value',[None,[],True,'fp8'])
def test_invalid_export_config_is_refused(value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='training_export_format'):preflight_training(dict(training_export_format=value),method='full_finetune')
