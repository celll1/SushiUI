"""Real decoded exports, preserved components and fresh mutable MOSS training."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
import torch
from safetensors import safe_open
from core.models.moss_image import materialization as conversion,execution,convrot_training as policy
from core.models.moss_image.loader import load_components
from moss_image_full_convrot_test import source,owner
from moss_image_convrot_cpu_backend import cpu_backend


def prepared(root,monkeypatch,profile='native',mode='prefetch_bf16'):
    cpu_backend(monkeypatch);source(root,profile);trainer=owner(root,root/'original'/'run',mode,profile=profile)
    path=Path(trainer.adapter.save_checkpoint(0,0,root/'full.safetensors'))
    policy.release_cache(trainer.transformer,'cpu')
    return path


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('sharded',[False,True])
def test_all_projection_values_and_generation_match_decoded_oracle(tmp_path,monkeypatch,profile,mode,sharded):
    path=prepared(tmp_path,monkeypatch,profile,mode)
    from core.training.moss_full_export import inventory
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    from core.models.common.single_file_format import read_metadata
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    before={p.name:conversion._digest(p,lambda:None) for p in tmp_path.glob('full*')}
    if sharded:
        import core.models.common.quantized_export as storage
        monkeypatch.setattr(storage,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    result,report=conversion.export_checkpoint(path,tmp_path/'floating')
    assert result.name.endswith('.index.json') is sharded
    headers,locations,packed=inventory(path);new_headers,new_locations,new_packed=inventory(result)
    assert not new_packed
    removed={name+suffix for name in packed for suffix in ('.weight_scale','.comfy_quant')}
    assert set(new_headers)==set(headers)-removed
    for key in new_headers:
        with safe_open(str(locations[key]),framework='pt',device='cpu') as f:expected=f.get_tensor(key)
        name=key.removesuffix('.weight') if key.endswith('.weight') else None
        if name in packed:
            with safe_open(str(locations[name+'.weight_scale']),framework='pt',device='cpu') as f:scale=f.get_tensor(name+'.weight_scale')
            expected=dequantize_int8_convrot_weight(expected,scale.reshape(-1,1),256)
        with safe_open(str(new_locations[key]),framework='pt',device='cpu') as f:actual=f.get_tensor(key)
        assert actual.dtype==expected.dtype
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert before=={p.name:conversion._digest(p,lambda:None) for p in tmp_path.glob('full*')}
    assert report==conversion.summary(read_metadata(str(result)))
    assert execution.KEY not in read_metadata(str(result)) and policy.KEY not in read_metadata(str(result))
    parts=load_components(result,torch_dtype=torch.float32);reference=load_components(path,torch_dtype=torch.bfloat16)['transformer']
    assert materialize_convrot_linears(reference,torch.float32)>0
    reference.float().eval();reference.__dict__.pop('_moss_dit_execution',None)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(reference)
    x=torch.randn(1,8,4,4);time=torch.tensor([400.]);text=torch.randn(1,4,256)
    with torch.no_grad():torch.testing.assert_close(parts['transformer'](x,time,text).sample,reference(x,time,text).sample,atol=1e-6,rtol=1e-6)
    assert parts['provenance']['weight_materialization']==report
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='converted',source_type='safetensors',source=str(result))
    assert manager.generate_txt2img(params(width=64,height=64,steps=2,cfg_scale=1.))[0]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['cancel_write','cancel_verify','write_error','source_changed'])
def test_cancellation_and_failure_leave_no_published_or_staged_output(tmp_path,monkeypatch,failure):
    path=prepared(tmp_path,monkeypatch);phase={'value':''}
    def progress(value):
        phase['value']=value['phase']
        if failure=='source_changed' and value['phase']=='source_verification':
            sidecar=path.with_name(path.name+'.components.json');sidecar.write_text(sidecar.read_text()+'\n')
    def check():
        if failure=='cancel_write' and phase['value']=='writing' or failure=='cancel_verify' and phase['value']=='source_verification':raise conversion.Cancelled('cancel')
    if failure=='write_error':
        import core.models.common.quantized_export as storage
        original=storage.ShardWriter.add;calls=[]
        def add(self,key,value):
            original(self,key,value);calls.append(key)
            if len(calls)==4:raise OSError('injected disk failure')
        monkeypatch.setattr(storage.ShardWriter,'add',add)
    with pytest.raises((conversion.Cancelled,OSError,ValueError)):conversion.export_checkpoint(path,tmp_path/'output',cancel_check=check,progress=progress)
    assert not (tmp_path/'output').exists() and not list(tmp_path.glob('.moss-materialize-*'))
    assert path.is_file()


def train_owner(path,folder,method,*,resume=None):
    config=dict(training_method=method,seed=237,optimizer='adamw',gradient_checkpointing=True,latent_refiner='inherit',
        latent_refiner_training_mode='joint' if method=='full_finetune' else 'base_only',bundle_vae=True,
        dit_rewiring_mode='inherit',use_ema=True,ema_decay=.7,ema_update_every=1,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    common=dict(model_path=str(path),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_config=config,resume_from_checkpoint=resume)
    if method=='full_finetune':
        from core.training.full_parameter_trainer import FullParameterTrainer
        return FullParameterTrainer(**common)
    from core.training.relora_trainer import ReLoRATrainer
    return ReLoRATrainer(**common,lora_rank=2,lora_alpha=2,lora_dtype='fp32',relora_merge_every=2)


@pytest.mark.parametrize('method',['full_finetune','relora'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_converted_source_actual_mutable_update_and_pending_resume(tmp_path,monkeypatch,method,profile):
    from moss_image_control_training_test import dataset,train
    from moss_image_native_io_training_test import compare_state
    path=prepared(tmp_path,monkeypatch,profile);converted,report=conversion.export_checkpoint(path,tmp_path/'floating')
    baseline=train_owner(converted,tmp_path/'baseline'/'run',method)
    before=deepcopy(baseline.transformer.state_dict());items=dataset(tmp_path)
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    train(baseline,items,**options)
    assert any(not torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in before.items() if key.startswith('layers.'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*000002*'):shutil.copy2(file,folder/file.name)
    resumed=train_owner(converted,folder,method,resume='latest');train(resumed,items,'latest',**options)
    compare_state(baseline.transformer.state_dict(),resumed.transformer.state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());compare_state(baseline.ema_shadow,resumed.ema_shadow)
    if method=='full_finetune':
        artifact=next(p for p in baseline.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        assert load_components(artifact,torch_dtype=torch.float32)['provenance']['weight_materialization']==report
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('sharded',[False,True])
def test_bundled_packed_qwen_and_visual_components_survive(tmp_path,monkeypatch,sharded):
    from moss_image_vision_training_test import live,owner as visual_owner,pack_dit
    from moss_image_text_training_test import pack_text
    from core.training.moss_full_export import inventory
    from core.models.moss_image.full_text import read_record,EXECUTION
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from PIL import Image
    cpu_backend(monkeypatch);live.equipped(tmp_path);pack_text(tmp_path);pack_dit(tmp_path)
    trainer=visual_owner(tmp_path,tmp_path/'run',joint=True,dtype='bf16',cfg_uncond_drop_rate=0.,train_adapter=False,
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
        qwen_convrot_training_forward='prefetch_bf16')
    if sharded:
        import core.models.common.quantized_export as storage
        monkeypatch.setattr(storage,'DEFAULT_EXPORT_SHARD_BYTES',350000)
        path=trainer.adapter.write_checkpoint(0,0,tmp_path/'source.safetensors')
    else:path=trainer.adapter.save_checkpoint(0,0,tmp_path/'source.safetensors')
    policy.release_cache(trainer.transformer,'cpu')
    assert read_record(path)['execution']
    result,report=conversion.export_checkpoint(path,tmp_path/'floating');assert not inventory(result)[2]
    record=read_record(result);assert record and record['execution'] is None
    parts=load_components(result,torch_dtype=torch.float32)
    assert any(name.startswith('text_encoder.language_model.') for name in report['targets'])
    for key,value in trainer.text_encoder.visual.state_dict().items():
        torch.testing.assert_close(parts['text_encoder'].visual.state_dict()[key],value.float() if value.is_floating_point() else value,atol=0,rtol=0,check_dtype=False)
    with Image.open(live.dataset(tmp_path).items[0]['reference_images'][0]) as image:reference=image.convert('RGB')
    request=params(width=32,height=32,steps=2,cfg_scale=1.,ref_images=[reference],moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    images=manager_for(parts,tmp_path).generate_txt2img(request)[0]
    assert images and request['moss_image_actual']['provenance']['weight_materialization']==report
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('bad',[None,{},dict(format='future'),dict(format=conversion.FORMAT,targets=[]),['bad'],True])
def test_malformed_materialization_receipt_refuses_before_tensor_io(tmp_path,monkeypatch,bad):
    from safetensors.torch import load_file,save_file
    from core.models.moss_image import model as module
    path=prepared(tmp_path,monkeypatch);result,_=conversion.export_checkpoint(path,tmp_path/'floating')
    with safe_open(str(result),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    metadata[conversion.KEY]=json.dumps(bad)
    target=tmp_path/'malformed.safetensors';save_file(load_file(str(result)),str(target),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('Malformed materialization history read tensor payloads')
    monkeypatch.setattr(module,'read_weight_state',forbidden)
    with pytest.raises(ValueError,match='materialization receipt'):module.load_transformer(target)


def test_existing_output_and_already_floating_source_are_not_overwritten(tmp_path,monkeypatch):
    path=prepared(tmp_path,monkeypatch);result,_=conversion.export_checkpoint(path,tmp_path/'floating')
    marker=tmp_path/'existing';marker.mkdir();(marker/'keep.txt').write_text('retain')
    with pytest.raises(ValueError):conversion.export_checkpoint(path,marker)
    assert (marker/'keep.txt').read_text()=='retain'
    with pytest.raises(ValueError,match='requires packed'):conversion.export_checkpoint(result,tmp_path/'second')
    assert not (tmp_path/'second').exists()



def test_generation_png_preserves_materialization_lineage(tmp_path,monkeypatch):
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    path=prepared(tmp_path,monkeypatch);result,report=conversion.export_checkpoint(path,tmp_path/'floating')
    parts=load_components(result,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='converted',source_type='safetensors',source=str(result))
    request=params(width=64,height=64,steps=2,cfg_scale=1.)
    images=manager.generate_txt2img(request)[0]
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    filename=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='converted.png')
    with Image.open(tmp_path/filename) as image:
        actual=json.loads(image.info['moss_image_actual'])
    assert actual['provenance']['weight_materialization']==report
    assert actual['checkpoint_execution']['policy']=='native'
