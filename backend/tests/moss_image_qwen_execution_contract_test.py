"""Bundled Qwen keeps its decoded contract independent of optimized DiT execution."""
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.models.moss_image import full_text,execution
from moss_image_vision_training_test import live,owner
from moss_image_text_training_test import pack_text


@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('precision',['fp32','bf16'])
@pytest.mark.parametrize('optimized_qwen',[False,True])
def test_qwen_execution_is_independent_of_dit_format(tmp_path,monkeypatch,sharded,precision,optimized_qwen):
    live.equipped(tmp_path);pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',dtype=precision,cfg_uncond_drop_rate=0.)
    if sharded:
        import core.models.common.quantized_export as writer
        monkeypatch.setattr(writer,'DEFAULT_EXPORT_SHARD_BYTES',350000)
        source=trainer.adapter.write_checkpoint(0,0,tmp_path/'split')
    else:source=trainer.adapter.save_checkpoint(0,0,tmp_path/'full.safetensors')
    from pathlib import Path
    source=Path(source)
    if sharded:
        document=json.loads(source.read_text(encoding='utf-8'));metadata=document['metadata']
    else:
        with safe_open(str(source),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    declaration=json.loads(metadata[full_text.EXECUTION])
    assert declaration['format']==execution.FORMAT
    if optimized_qwen:
        declaration['format']=execution.OPTIMIZED_FORMAT
        metadata[full_text.EXECUTION]=json.dumps(declaration)
        if sharded:
            source.write_text(json.dumps(document),encoding='utf-8')
        else:save_file(load_file(str(source)),str(tmp_path/'bad.safetensors'),metadata=metadata);source=tmp_path/'bad.safetensors'
        import core.models.moss_image.model as model_module
        def forbidden(*a,**k):raise AssertionError('Invalid Qwen declaration read tensor payloads')
        monkeypatch.setattr(model_module,'read_weight_state',forbidden)
        with pytest.raises(ValueError,match='packed Qwen requires decoded-weight execution'):full_text.read_record(source)
    else:
        record=full_text.read_record(source)
        dtype=torch.float32 if precision=='fp32' else torch.bfloat16
        loaded=full_text.load_encoder(record,dtype)
        packed=full_text.packed_language(loaded)
        assert packed and all(layer._force_dequant for layer in packed.values())
        for name,value in trainer.text_encoder.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name],value,atol=0,rtol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
def test_optimized_dit_and_decoded_qwen_train_reload_and_generate(tmp_path,monkeypatch,sharded,mode):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_vision_training_test import pack_dit,run
    from core.models.moss_image.loader import load_components
    from core.models.moss_image import convrot_training as policy
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from PIL import Image
    cpu_backend(monkeypatch);live.equipped(tmp_path);pack_text(tmp_path);pack_dit(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',joint=True,dtype='bf16',cfg_uncond_drop_rate=0.,train_adapter=False,
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
        qwen_convrot_training_forward=mode)
    before={key:value.clone() for key,value in trainer.text_encoder.state_dict().items() if key.startswith('language_model.')}
    data=live.dataset(tmp_path);run(trainer,data,total_steps=2)
    assert all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())
    if sharded:
        import core.models.common.quantized_export as writer
        monkeypatch.setattr(writer,'DEFAULT_EXPORT_SHARD_BYTES',350000)
        source=trainer.adapter.write_checkpoint(2,0,tmp_path/'split')
    else:source=trainer.adapter.save_checkpoint(2,0,tmp_path/'full.safetensors')
    policy.release_cache(trainer.transformer,'cpu')
    record=full_text.read_record(source)
    assert record['execution']['format']==execution.FORMAT
    loaded=load_components(source,torch_dtype=torch.bfloat16)
    assert execution.receipt(loaded['transformer'])['format']==execution.OPTIMIZED_FORMAT
    assert all(child._force_dequant for child in full_text.packed_language(loaded['text_encoder']).values())
    for key,value in trainer.text_encoder.state_dict().items():
        torch.testing.assert_close(loaded['text_encoder'].state_dict()[key],value,atol=0,rtol=0)
    with Image.open(data.items[0]['reference_images'][0]) as image:reference=image.convert('RGB')
    request=params(width=32,height=32,steps=2,cfg_scale=1.,ref_images=[reference],
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    images=manager_for(loaded,tmp_path).generate_txt2img(request)[0]
    assert images and images[0].size==(32,32)
    assert request['moss_image_actual']['checkpoint_execution']['policy']=='convrot_bf16'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['joint','base_only','refiner_only','transient_bf16','cached_bf16','prefetch_bf16'])
def test_visual_refiner_pending_gradients_and_ema_continue(tmp_path,monkeypatch,mode):
    import shutil
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_vision_training_test import pack_dit,run
    from moss_image_native_io_training_test import compare_state
    optimized=mode.endswith('_bf16');cpu_backend(monkeypatch)
    live.equipped(tmp_path);pack_text(tmp_path);pack_dit(tmp_path,packed=optimized)
    options=dict(joint=True,dtype='bf16',cfg_uncond_drop_rate=0.,train_adapter=False,use_ema=True,
        latent_refiner_width=6,latent_refiner_training_mode='refiner_only' if optimized else mode,bundle_vae=True,
        qwen_convrot_training_forward=mode if optimized else 'auto')
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',latent_refiner='attach',**options)
    assert all(name in dict(baseline.transformer.named_parameters()) for group in baseline.local_refiner_parameter_recipe for name in group['names'])
    visual=[p for p in baseline.text_encoder.visual.parameters() if p.requires_grad];before=[p.detach().clone() for p in visual]
    data=live.dataset(tmp_path);steps=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=1)
    run(baseline,data,**steps)
    assert any(not torch.equal(p,value) for p,value in zip(visual,before))
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,destination/path.name)
    checkpoint=next(path for path in destination.glob('*step_000002.safetensors') if '_ema_' not in path.name)
    resumed=owner(tmp_path,destination,model_path=checkpoint,resume='latest',latent_refiner='inherit',**options)
    run(resumed,data,'latest',**steps)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    for name in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,name).state_dict(),getattr(resumed,name).state_dict())
    compare_state(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    compare_state(baseline.ema_shadow,resumed.ema_shadow)
    assert any('visual.' in name for name in baseline.ema_shadow)
    assert not torch.cuda.is_initialized()
