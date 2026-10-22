"""FP8 materialization retains decoded functions and enables fresh mutable ownership."""
from copy import deepcopy
import json,shutil
from pathlib import Path
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import materialization as conversion,fp8_base as fp8,fp8_full as full
from core.models.moss_image.loader import load_components
from core.models.common.single_file_format import read_metadata
from core.training.moss_full_export import inventory
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import dataset,train


def prepared(root,monkeypatch,kind='fp8_e4m3fn',profile='native',*,sharded=False,actual_train=False,folder='source'):
    from core.training.full_parameter_trainer import FullParameterTrainer
    source(root,profile,packed=False)
    trainer=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/folder),device='cpu',train_text_encoder=True,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=73,optimizer='adamw',train_adapter=False,fp8_base_dtype=kind,gradient_checkpointing=True,
            latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
            text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly'))
    if sharded:
        import core.models.common.quantized_export as storage
        monkeypatch.setattr(storage,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    if actual_train:
        train(trainer,dataset(root),total_steps=1,save_every_n_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
        from api.training_export_job import latest_complete_checkpoint
        path=latest_complete_checkpoint(root/folder,folder)
    else:path=trainer.adapter.save_checkpoint(0,0,root/folder/'full.safetensors')
    assert trainer._moss_fp8_record['targets']
    return trainer,Path(path)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('sharded',[False,True])
def test_source_decoded_values_predictions_and_png_lineage(tmp_path,monkeypatch,kind,profile,sharded):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from PIL import Image
    from utils import image_utils
    trainer,path=prepared(tmp_path,monkeypatch,kind,profile,sharded=sharded)
    headers,locations,_=inventory(path);before={p.name:conversion._digest(p,lambda:None) for p in path.parent.iterdir() if p.is_file()}
    result,report=conversion.export_checkpoint(path,tmp_path/'floating')
    metadata=read_metadata(str(result));new_headers,new_locations,packed=inventory(result)
    assert not packed and full.KEY not in metadata and fp8.KEY not in metadata
    assert report['format']==conversion.FP8_FORMAT
    assert metadata['moss_full_dequantized_from_int8']==read_metadata(str(path))['moss_full_dequantized_from_int8']
    targets=trainer._moss_fp8_record['targets']
    assert set(report['targets'])==set(targets)
    assert set(new_headers)==set(headers)-{full.SCALES+name for name in targets}
    for key in new_headers:
        with safe_open(str(locations[key]),framework='pt',device='cpu') as f:expected=f.get_tensor(key)
        with safe_open(str(new_locations[key]),framework='pt',device='cpu') as f:actual=f.get_tensor(key)
        assert actual.dtype==expected.dtype
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert before=={p.name:conversion._digest(p,lambda:None) for p in path.parent.iterdir() if p.is_file()}
    parts=load_components(result,torch_dtype=torch.float32);original=load_components(path,torch_dtype=torch.float32)
    assert not any(isinstance(m,fp8.FrozenFP8Linear) for m in parts['transformer'].modules())
    x=torch.randn(1,8,4,4);time=torch.tensor([400.]);text=torch.randn(1,4,256)
    with torch.no_grad():torch.testing.assert_close(parts['transformer'](x,time,text).sample,original['transformer'](x,time,text).sample,atol=1e-6,rtol=1e-6)
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='fp8-materialized',source_type='safetensors',source=str(result))
    request=params(width=64,height=64,steps=2,cfg_scale=1.)
    images=manager.generate_txt2img(request)[0]
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    filename=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='fp8.png')
    with Image.open(tmp_path/filename) as image:assert json.loads(image.info['moss_image_actual'])['provenance']['weight_materialization']==report
    assert conversion.summary(metadata)==report and not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['scale_missing','scale_bad','weight','bias','declaration','orphan','ownership'])
def test_invalid_fp8_source_refuses_before_output(tmp_path,monkeypatch,damage):
    _,path=prepared(tmp_path,monkeypatch)
    values=load_file(str(path));metadata=read_metadata(str(path));record=full.record(metadata);target=next(iter(record['targets']))
    if damage=='scale_missing':values.pop(full.SCALES+target)
    elif damage=='scale_bad':values[full.SCALES+target].zero_()
    elif damage=='weight':values[target+'.weight']+=.01
    elif damage=='bias':values[target+'.bias']=torch.ones(values[target+'.weight'].shape[0])
    elif damage=='declaration':metadata.pop(full.KEY)
    elif damage=='orphan':metadata.pop(full.KEY);metadata.pop(fp8.KEY)
    else:
        record['float_targets'].append(target);metadata[fp8.KEY]=json.dumps(record)
    broken=tmp_path/'broken.safetensors';save_file(values,str(broken),metadata=metadata)
    shutil.copy2(path.with_name(path.name+'.components.json'),broken.with_name(broken.name+'.components.json'))
    with pytest.raises(ValueError,match='FP8'):conversion.export_checkpoint(broken,tmp_path/'output')
    assert not (tmp_path/'output').exists() and not list(tmp_path.glob('.moss-materialize-*'))


@pytest.mark.parametrize('method',['full_finetune','relora'])
@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_fresh_full_and_relora_update_body_and_continue_pending_state(tmp_path,monkeypatch,method,kind,profile):
    from moss_image_materialization_test import train_owner
    from moss_image_native_io_training_test import compare_state
    _,path=prepared(tmp_path,monkeypatch,kind,profile)
    result,report=conversion.export_checkpoint(path,tmp_path/'floating')
    baseline=train_owner(result,tmp_path/'baseline'/'run',method);before=deepcopy(baseline.transformer.state_dict())
    items=dataset(tmp_path);options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    train(baseline,items,**options)
    assert any(not torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in before.items() if key.startswith('layers.'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*000002*'):shutil.copy2(file,folder/file.name)
    resumed=train_owner(result,folder,method,resume='latest');train(resumed,items,'latest',**options)
    compare_state(baseline.transformer.state_dict(),resumed.transformer.state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict());compare_state(baseline.ema_shadow,resumed.ema_shadow)
    if method=='full_finetune':
        saved=next(p for p in baseline.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        assert load_components(saved,torch_dtype=torch.float32)['provenance']['weight_materialization']==report
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_fp8_dit_and_packed_bundled_qwen_decode_together(tmp_path,monkeypatch,kind):
    from moss_image_vision_training_test import live,owner as visual_owner,pack_dit
    from moss_image_text_training_test import pack_text
    from core.models.moss_image.full_text import read_record
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from PIL import Image
    live.equipped(tmp_path);pack_text(tmp_path);pack_dit(tmp_path,packed=False)
    trainer=visual_owner(tmp_path,tmp_path/'source',joint=True,cfg_uncond_drop_rate=0.,train_adapter=False,
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,fp8_base_dtype=kind)
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'source'/'full.safetensors')
    assert read_record(path)['execution']
    result,report=conversion.export_checkpoint(path,tmp_path/'floating')
    assert read_record(result)['execution'] is None and not inventory(result)[2]
    assert any(name.startswith('text_encoder.language_model.') for name in report['targets'])
    assert any(name.startswith('layers.') for name in report['targets'])
    assert read_metadata(str(result))['moss_full_dequantized_from_int8']=='true'
    parts=load_components(result,torch_dtype=torch.float32)
    with Image.open(live.dataset(tmp_path).items[0]['reference_images'][0]) as image:reference=image.convert('RGB')
    request=params(width=32,height=32,steps=2,cfg_scale=1.,ref_images=[reference],moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    assert manager_for(parts,tmp_path).generate_txt2img(request)[0]
    assert request['moss_image_actual']['provenance']['weight_materialization']==report
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_actual_api_worker_decodes_fp8_full_source(tmp_path,monkeypatch,api,kind):
    import asyncio
    from moss_image_materialization_api_test import wait
    request,_=api;_,path=prepared(tmp_path,monkeypatch,kind,sharded=True,actual_train=True,folder='run')
    before={p.name:conversion._digest(p,lambda:None) for p in path.parent.iterdir() if p.is_file()}
    rng=torch.get_rng_state().clone()
    async def exercise():
        started=await request('POST','/training/runs/1810/materialize',json=dict(checkpoint=path.name))
        assert started.status_code==202,started.text
        value=await wait(request);assert value['state']=='completed',value
        assert value['cuda_initialized'] is False
        return value
    result=asyncio.run(exercise())
    assert before=={p.name:conversion._digest(p,lambda:None) for p in path.parent.iterdir() if p.is_file()}
    assert torch.equal(rng,torch.get_rng_state())
    assert load_components(result['path'],torch_dtype=torch.float32)['provenance']['weight_materialization']['format']==conversion.FP8_FORMAT
    assert not torch.cuda.is_initialized()


from moss_image_materialization_api_test import api


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_materialized_and_fp8_sources_match_bf16_compute(tmp_path,monkeypatch,kind,profile):
    _,path=prepared(tmp_path,monkeypatch,kind,profile)
    result,_=conversion.export_checkpoint(path,tmp_path/'floating')
    reference=load_components(path,torch_dtype=torch.bfloat16)['transformer']
    actual=load_components(result,torch_dtype=torch.bfloat16)['transformer']
    x=torch.randn(1,8,4,4,dtype=torch.bfloat16);time=torch.tensor([400.]);text=torch.randn(1,4,256,dtype=torch.bfloat16)
    with torch.no_grad():torch.testing.assert_close(actual(x,time,text).sample,reference(x,time,text).sample,atol=.003,rtol=.003)
    assert all(p.dtype==torch.float32 for p in actual.latent_detail_refiner.parameters())
    assert not torch.cuda.is_initialized()
