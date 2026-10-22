"""Malformed live ownership must fail before native layers, with CUDA untouched."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import frozen_refiner as policy,fp8_base as fp8
from moss_image_refiner_cache_test import equipped
from moss_image_frozen_swap_integration_test import cpu_setup


BINDING_DAMAGE=('missing_mode','missing_manifest','null_manifest','nonjson_manifest',
    'record_type','record_format','record_missing_hash','record_bad_hash','record_extra')
FP8_DAMAGE=('entry_type','missing_function','function_type','missing_shape','shape_type',
    'shape_short','shape_bool','shape_negative','float_target_type','dtype_type','target_key_type')


def corrupt_binding(model,damage):
    record=getattr(model,policy.ATTR)
    if damage=='missing_mode':del model.local_refiner_training_mode
    elif damage=='missing_manifest':del model.local_refiner_manifest
    elif damage=='null_manifest':model.local_refiner_manifest=None
    elif damage=='nonjson_manifest':model.local_refiner_manifest={'entries':object()}
    elif damage=='record_type':setattr(model,policy.ATTR,[])
    elif damage=='record_format':record['format']='other'
    elif damage=='record_missing_hash':del record['manifest_sha256']
    elif damage=='record_bad_hash':record['weights_sha256']=None
    elif damage=='record_extra':record['extra']=True
    else:raise AssertionError(damage)


def corrupt_fp8(model,damage):
    record=model._moss_fp8_record;path=next(iter(record['targets']));entry=record['targets'][path]
    if damage=='entry_type':record['targets'][path]=None
    elif damage=='missing_function':del entry['function']
    elif damage=='function_type':entry['function']=[]
    elif damage=='missing_shape':del entry['function']['shape']
    elif damage=='shape_type':entry['function']['shape']=None
    elif damage=='shape_short':entry['function']['shape']=[2]
    elif damage=='shape_bool':entry['function']['shape']=[True,2]
    elif damage=='shape_negative':entry['function']['shape']=[-1,2]
    elif damage=='float_target_type':record['float_targets']=[None]
    elif damage=='dtype_type':record['dtype']=[]
    elif damage=='target_key_type':record['targets'][None]=record['targets'].pop(path)
    else:raise AssertionError(damage)


def check_before_layers(monkeypatch,profile,storage,streamed,damage,mutate):
    from core.models.moss_image.block_offload import setup_training_block_swap
    cpu_setup(monkeypatch);model=equipped(profile).requires_grad_(False)
    config=dict(training_method='lora',latent_refiner='inherit',blocks_to_swap=3 if streamed else 0,block_swap_h2d_only=True)
    trainer=SimpleNamespace(transformer=model,config=config,blocks_to_swap=config['blocks_to_swap'],device='cuda',
        weight_dtype=torch.float32,gradient_checkpointing=True,use_pinned_memory=False,block_swap_ring_size=1,
        block_swap_h2d_only=True,layer_offload_conductor=None)
    policy.configure(trainer)
    if storage is not None:
        config['fp8_base_dtype']=storage;fp8.configure_training(trainer)
    model.train();calls=[];conductor=None
    if streamed:
        setup_training_block_swap(trainer);conductor=trainer.layer_offload_conductor
    hook=model.layers[0].register_forward_pre_hook(lambda *_:calls.append(True))
    args=(torch.zeros(1,8,4,4),torch.tensor([400.]),torch.zeros(1,5,16))
    try:
        with torch.no_grad():assert torch.isfinite(model(*args).sample).all()
        assert calls
        if conductor is not None:conductor.flush()
        calls.clear();mutate(model,damage)
        with pytest.raises(ValueError,match='frozen-refiner|FP8'):model(*args)
        assert not calls
        assert not torch.cuda.is_initialized()
    finally:
        hook.remove()
        if conductor is not None:conductor.cleanup()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('streamed',[False,True])
@pytest.mark.parametrize('damage',BINDING_DAMAGE)
def test_malformed_binding_refuses_before_layers(monkeypatch,profile,streamed,damage):
    check_before_layers(monkeypatch,profile,None,streamed,damage,corrupt_binding)


@pytest.mark.parametrize('storage',fp8.DTYPES)
@pytest.mark.parametrize('streamed',[False,True])
@pytest.mark.parametrize('damage',FP8_DAMAGE)
def test_malformed_fp8_refuses_before_layers(monkeypatch,storage,streamed,damage):
    check_before_layers(monkeypatch,'parent_hybrid',storage,streamed,damage,corrupt_fp8)
