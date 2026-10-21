"""Real Schedule-Free x becomes a new base while exact resumable y stays intact."""
from pathlib import Path
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import materialization as conversion,schedule_free_export as sf_export,schedule_free as sf
from core.models.moss_image import materialization_schedule_free as selection
from core.models.common.single_file_format import read_metadata,read_state_dict
from core.models.moss_image.loader import load_components
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import dataset,train
from moss_image_schedule_free_test import optimizer


def prepared(root,monkeypatch,kind='floating',profile='native',sharded=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    source(root,profile,packed=kind in ('convrot','materialized'))
    trainer=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'run'),device='cpu',train_text_encoder=True,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=73,optimizer='adamw',train_adapter=False,gradient_checkpointing=True,
            fp8_base_dtype=kind if kind.startswith('fp8_') else None,full_finetune_dequantize_int8_base=kind in ('convrot','materialized'),
            latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='joint' if kind=='materialized' else 'refiner_only',bundle_vae=True,
            text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly'))
    train(trainer,dataset(root),total_steps=1,save_every_n_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    trainer.optimizer=optimizer(monkeypatch,trainer.optimizer.param_groups)
    trainer.optimizer_schedule_free=True;trainer.config.update(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True)
    sf.initialize(trainer)
    for group in trainer.optimizer.param_groups:group['lr']=.01
    for index in range(3):
        for group in trainer.optimizer.param_groups:
            for param in group['params']:param.grad=torch.sin(torch.arange(param.numel()).reshape(param.shape)+index).to(param)
        trainer.optimizer.step()
    if sharded:
        import core.models.common.quantized_export as storage
        monkeypatch.setattr(storage,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    trainer.save_checkpoint(3,0)
    trainer.save_optimizer_state(3)
    trainer.save_training_state(3,0,0)
    from api.training_export_job import latest_complete_checkpoint
    y=latest_complete_checkpoint(root/'run','run');x=sf_export.evaluation_entry(y)
    return trainer,y,x


def snapshots(folder):
    return {path.relative_to(folder).as_posix():conversion._digest(path,lambda:None) for path in folder.rglob('*') if path.is_file()}


@pytest.mark.parametrize('kind',['floating','convrot','fp8_e4m3fn','fp8_e5m2'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('direct',[False,True])
def test_x_selection_values_source_retention_and_generation(tmp_path,monkeypatch,kind,profile,sharded,direct):
    from core.training.moss_full_export import inventory
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    from core.models.moss_image.fp8_full import SCALES
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    trainer,y,x=prepared(tmp_path,monkeypatch,kind,profile,sharded)
    before=snapshots(y.parent);y_values,_=read_state_dict(str(y));x_values,_=read_state_dict(str(x))
    witnesses=[key for key,value in x_values.items() if value.is_floating_point() and not torch.equal(value,y_values[key])]
    assert witnesses
    result,report=conversion.export_checkpoint(x if direct else y,tmp_path/'floating')
    metadata=read_metadata(str(result));assert sf_export.KEY not in metadata
    assert report['format']==selection.FORMAT and report['optimizer']=='fresh-run-required'
    assert json.loads(report['source_execution'][selection.SELECTION])['requested_weight_mode']==('evaluation_x' if direct else 'training_y')
    assert 'training--'+y.name in report['sources'] and 'evaluation--'+x.name in report['sources']
    assert 'evaluation--evaluation.json' in report['sources']
    headers,locations,packed=inventory(x);new_headers,new_locations,new_packed=inventory(result)
    assert not new_packed and not any(key.startswith(SCALES) for key in new_headers)
    removed={name+suffix for name in packed for suffix in ('.weight_scale','.comfy_quant')}|{key for key in headers if key.startswith(SCALES)}
    assert set(new_headers)==set(headers)-removed
    for key in new_headers:
        expected=x_values[key];name=key.removesuffix('.weight') if key.endswith('.weight') else None
        if name in packed:expected=dequantize_int8_convrot_weight(expected,x_values[name+'.weight_scale'].reshape(-1,1),256)
        with safe_open(str(new_locations[key]),framework='pt',device='cpu') as f:actual=f.get_tensor(key)
        assert actual.dtype==expected.dtype;torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert all(key in new_headers for key in witnesses)
    assert before==snapshots(y.parent)
    parts=load_components(result,torch_dtype=torch.float32)
    assert parts['provenance']['weight_materialization']==report
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='sf-new-base',source_type='safetensors',source=str(result))
    request=params(width=64,height=64,steps=2,cfg_scale=1.)
    assert manager.generate_txt2img(request)[0]
    assert request['moss_image_actual']['provenance']['weight_materialization']==report
    assert trainer.optimizer.train_mode is True and not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['manifest','policy','step','config','shape','training_identity','int8_history'])
def test_wrong_or_incomplete_evaluation_refuses_before_staging(tmp_path,monkeypatch,damage):
    _,y,x=prepared(tmp_path,monkeypatch)
    manifest=x.parent/'evaluation.json'
    if damage=='manifest':manifest.write_text('{}')
    else:
        values=load_file(str(x));metadata=read_metadata(str(x));record=sf_export.read_record(metadata)
        if damage=='policy':record['policy']['optimizer_beta1']=.123
        elif damage=='step':metadata['step']='999'
        elif damage=='config':metadata['moss_image_config']=json.dumps(dict(json.loads(metadata['moss_image_config']),dim=999))
        elif damage=='int8_history':metadata['moss_full_dequantized_from_int8']='true'
        elif damage=='shape':key=next(key for key in values if key.endswith('.weight'));values[key]=values[key][:1]
        else:record['training_checkpoint']='other_step_000003.safetensors'
        metadata[sf_export.KEY]=json.dumps(record);save_file(values,str(x),metadata=metadata)
        document=json.loads(manifest.read_text());document['files'][x.name]=x.stat().st_size;manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='Schedule-Free'):conversion.export_checkpoint(y,tmp_path/'output')
    assert not (tmp_path/'output').exists() and not list(tmp_path.glob('.moss-materialize-*'))


@pytest.mark.parametrize('target',['training','evaluation','manifest','extra_file'])
def test_source_changes_during_write_prevent_publication(tmp_path,monkeypatch,target):
    _,y,x=prepared(tmp_path,monkeypatch)
    def progress(value):
        if value['phase']!='source_verification':return
        path=y.with_name(y.name+'.components.json') if target=='training' else x.with_name(x.name+'.components.json') if target=='evaluation' else x.parent/'evaluation.json'
        if target=='extra_file':(x.parent/'extra.json').write_text('{}')
        else:path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError):conversion.export_checkpoint(y,tmp_path/'output',progress=progress)
    assert not (tmp_path/'output').exists() and not list(tmp_path.glob('.moss-materialize-*'))


@pytest.mark.parametrize('kind',['floating','fp8_e4m3fn'])
@pytest.mark.parametrize('method',['full_finetune','relora'])
def test_new_base_updates_and_pending_ema_resume(tmp_path,monkeypatch,kind,method):
    from moss_image_materialization_test import train_owner
    from moss_image_native_io_training_test import compare_state
    _,y,_=prepared(tmp_path,monkeypatch,kind,'parent_hybrid')
    result,report=conversion.export_checkpoint(y,tmp_path/'floating')
    baseline=train_owner(result,tmp_path/'baseline'/'run',method);before=deepcopy(baseline.transformer.state_dict())
    data=dataset(tmp_path);options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    train(baseline,data,**options)
    assert any(not torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in before.items() if key.startswith('layers.'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*000002*'):shutil.copy2(path,folder/path.name)
    resumed=train_owner(result,folder,method,resume='latest');train(resumed,data,'latest',**options)
    compare_state(baseline.transformer.state_dict(),resumed.transformer.state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());compare_state(baseline.ema_shadow,resumed.ema_shadow)
    assert not baseline.optimizer_schedule_free and not resumed.optimizer_schedule_free
    if method=='full_finetune':
        saved=next(p for p in baseline.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        assert load_components(saved,torch_dtype=torch.float32)['provenance']['weight_materialization']==report
    assert not torch.cuda.is_initialized()



def test_output_inside_evaluation_bundle_is_refused_without_writing(tmp_path,monkeypatch):
    _,y,x=prepared(tmp_path,monkeypatch);before=snapshots(y.parent)
    with pytest.raises(ValueError,match='outside the evaluation bundle'):conversion.export_checkpoint(y,x.parent/'new-model')
    assert before==snapshots(y.parent)


@pytest.mark.parametrize('kind',['floating','convrot','fp8_e4m3fn','fp8_e5m2'])
def test_selected_x_and_new_base_bf16_predictions_match(tmp_path,monkeypatch,kind):
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    _,y,x=prepared(tmp_path,monkeypatch,kind,'parent_hybrid')
    result,_=conversion.export_checkpoint(y,tmp_path/'floating')
    reference=load_components(x,torch_dtype=torch.bfloat16)['transformer']
    if kind=='convrot':
        materialize_convrot_linears(reference,torch.float32);reference.bfloat16()
    actual=load_components(result,torch_dtype=torch.bfloat16)['transformer']
    args=(torch.randn(1,8,4,4,dtype=torch.bfloat16),torch.tensor([400.]),torch.randn(1,4,256,dtype=torch.bfloat16))
    with torch.no_grad():torch.testing.assert_close(actual(*args).sample,reference(*args).sample,atol=.003,rtol=.003)
    assert all(p.dtype==torch.float32 for p in actual.latent_detail_refiner.parameters())
    assert not torch.cuda.is_initialized()


def test_v3_png_contains_x_selection_and_no_active_schedule_free_policy(tmp_path,monkeypatch):
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    _,y,_=prepared(tmp_path,monkeypatch)
    result,report=conversion.export_checkpoint(y,tmp_path/'floating');parts=load_components(result,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='sf-new-base',source_type='safetensors',source=str(result))
    request=params(width=64,height=64,steps=2,cfg_scale=1.);images=manager.generate_txt2img(request)[0]
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    filename=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='selected-x.png')
    with Image.open(tmp_path/filename) as image:actual=json.loads(image.info['moss_image_actual'])
    assert actual['provenance']['weight_materialization']==report and 'schedule_free' not in actual['provenance']


@pytest.mark.parametrize('damage',['hash','selection','policy','pair'])
def test_invalid_v3_history_refuses_before_payload_io(tmp_path,monkeypatch,damage):
    from core.models.moss_image import model as module
    _,y,_=prepared(tmp_path,monkeypatch);result,_=conversion.export_checkpoint(y,tmp_path/'floating')
    metadata=read_metadata(str(result));record=conversion.summary(metadata)
    if damage=='hash':record['sources'].pop('evaluation--evaluation.json')
    elif damage=='selection':record['source_execution'][selection.SELECTION]='{}'
    elif damage=='policy':record['source_execution'].pop(selection.TRAINING)
    else:
        original=json.loads(record['source_execution'][selection.TRAINING]);original['checkpoint_pair']='0'*32
        record['source_execution'][selection.TRAINING]=json.dumps(original)
    metadata[conversion.KEY]=json.dumps(record)
    broken=tmp_path/'broken.safetensors';save_file(load_file(str(result)),str(broken),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('Invalid v3 receipt read tensor payloads')
    monkeypatch.setattr(module,'read_weight_state',forbidden)
    with pytest.raises(ValueError,match='Schedule-Free materialization receipt'):module.load_transformer(broken)


@pytest.mark.parametrize('kind',['floating','fp8_e4m3fn'])
def test_actual_worker_selects_evaluation_and_preserves_parent_rng(tmp_path,monkeypatch,api,kind):
    import asyncio
    from moss_image_materialization_api_test import wait
    request,_=api;_,y,_=prepared(tmp_path,monkeypatch,kind,sharded=True)
    before=snapshots(y.parent);rng=torch.get_rng_state().clone()
    async def exercise():
        started=await request('POST','/training/runs/1810/materialize',json=dict(checkpoint=y.name))
        assert started.status_code==202,started.text
        result=await wait(request);assert result['state']=='completed',result
        assert result['cuda_initialized'] is False
        return result
    result=asyncio.run(exercise())
    assert before=={key:value for key,value in snapshots(y.parent).items() if not key.startswith('exports/')}
    assert torch.equal(rng,torch.get_rng_state())
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['provenance']['weight_materialization']['format']==selection.FORMAT
    assert not torch.cuda.is_initialized()


from moss_image_materialization_api_test import api



def test_true_int8_history_survives_real_owned_materialization_and_sf_export(tmp_path,monkeypatch):
    _,y,x=prepared(tmp_path,monkeypatch,'materialized')
    assert read_metadata(str(y))['moss_full_dequantized_from_int8']=='true'
    assert read_metadata(str(x))['moss_full_dequantized_from_int8']=='true'
    result,report=conversion.export_checkpoint(y,tmp_path/'floating')
    assert read_metadata(str(result))['moss_full_dequantized_from_int8']=='true'
    assert report['format']==selection.FORMAT
    assert not torch.cuda.is_initialized()
