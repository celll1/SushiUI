"""CPU metadata/dispatch/lifecycle proofs; physical CUDA acceptance is separate."""
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from core.models.moss_image import convrot_training as policy
from core.models.common.convrot_int8_linear import ConvRotInt8Linear


def model():
    value=nn.Module();value.layers=nn.ModuleList([nn.Module()])
    value.layers[0].q=ConvRotInt8Linear(256,8,False,torch.bfloat16,convrot_groupsize=256,marker_numel=1,device='cpu')
    value.text_embedder=nn.Module();value.text_embedder.blocks=nn.ModuleList([])
    return value


def owner(mode,**extra):
    return SimpleNamespace(config=dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16',training_method='lora'),
        transformer=model(),device='cuda',weight_dtype=torch.bfloat16,training_dtype=torch.bfloat16,**extra)


@pytest.mark.parametrize('field,value',[('qwen_convrot_training_forward','bad'),('qwen_convrot_backward_cache_blocks',True),
 ('qwen_convrot_backward_cache_blocks',0),('qwen_convrot_backward_cache_blocks',9),('qwen_convrot_backward_prefetch_depth',True),
 ('qwen_convrot_backward_prefetch_depth',-1),('qwen_convrot_backward_prefetch_depth',2)])
def test_invalid_settings_refuse_before_devices(field,value):
    with pytest.raises(ValueError):policy.settings({field:value},'lora')


@pytest.mark.parametrize('method',['full_finetune','relora','controlnet'])
@pytest.mark.parametrize('mode',['dequant','transient_bf16','cached_bf16','prefetch_bf16'])
def test_non_lora_override_refuses(method,mode):
    with pytest.raises(ValueError,match='LoRA'):policy.settings({'qwen_convrot_training_forward':mode},method)


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('damage',['cpu','fp32','dense','weight_dtype'])
def test_optimized_incompatibility_refuses_before_move(mode,damage):
    trainer=owner(mode)
    if damage=='cpu':trainer.device='cpu'
    if damage=='fp32':trainer.training_dtype=torch.float32
    if damage=='weight_dtype':trainer.weight_dtype=torch.float32
    if damage=='dense':trainer.transformer.layers[0].q=nn.Linear(256,8)
    trainer.transformer.to=lambda **kw:pytest.fail('Invalid optimized request moved the model')
    with pytest.raises(ValueError):policy.configure_training(trainer)


@pytest.mark.parametrize('mode',['cached_bf16','prefetch_bf16'])
def test_backward_caches_refuse_block_swap(mode):
    with pytest.raises(ValueError,match='Block Swap'):
        policy.settings(dict(qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16',blocks_to_swap=1),'lora')


@pytest.mark.parametrize('mode',['auto','dequant'])
def test_auto_is_unchanged_and_dequant_is_explicit(mode):
    trainer=owner(mode);trainer.device='cpu';layer=trainer.transformer.layers[0].q
    layer._force_dequant=False;layer._frozen_training_fused=True
    policy.configure_training(trainer)
    assert layer._force_dequant==(mode=='dequant') and layer._frozen_training_fused
    record=policy.read_record(policy.checkpoint_metadata(trainer))
    assert (record is None)==(mode=='auto')
    if record is not None:assert record['base_function']=='dequantized' and record['targets']==['layers.0.q']


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
def test_configure_dispatches_shared_engine_and_canonical_groups(monkeypatch,mode):
    from core.models.common import quantized_frozen_training as shared
    trainer=owner(mode);calls=[];cache=SimpleNamespace(stream=SimpleNamespace(synchronize=lambda:calls.append('sync')))
    trainer.transformer.to=lambda **kwargs:calls.append(('move',kwargs))
    def enable(module,**kwargs):
        calls.append((mode,kwargs))
        child=module.layers[0].q;child._frozen_training_fused=True
        if mode=='transient_bf16':return 1
        if mode=='cached_bf16':return 1,4096
        child._frozen_training_prefetch_cache=cache
        return 1,2048,cache
    name={'transient_bf16':'enable_frozen_training_fused','cached_bf16':'enable_frozen_training_cached_backward','prefetch_bf16':'enable_frozen_training_prefetch_backward'}[mode]
    monkeypatch.setattr(shared,name,enable)
    report=policy.configure_training(trainer)
    assert calls[0]==('move',{'device':'cuda'})
    assert report['record']['base_function']=='convrot_bf16' and not trainer.transformer.layers[0].q._force_dequant
    if mode=='prefetch_bf16':
        assert calls[1][1]['block_groups']==('text_embedder.blocks','layers')
        policy.release_cache(trainer.transformer,'cpu')
        assert calls[-1]=='sync' and trainer.transformer._moss_convrot_cache is None
        assert trainer.transformer.layers[0].q._frozen_training_prefetch_cache is None
        policy._ensure_prefetch(trainer.transformer,())
        assert trainer.transformer._moss_convrot_cache is cache
        policy.release_cache(trainer.transformer,'cpu')
        with torch.no_grad():policy._ensure_prefetch(trainer.transformer,())
        assert trainer.transformer._moss_convrot_cache is None
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
def test_resume_and_generation_base_function_contract(function):
    native=model();record=dict(format=policy.FORMAT,base_function=function,targets=['layers.0.q'])
    metadata={policy.KEY:json.dumps(record)};trainer=SimpleNamespace(moss_convrot_report=dict(record=record))
    policy.validate_resume(trainer,metadata)
    with pytest.raises(ValueError,match='base-forward'):policy.validate_resume(trainer,{})
    with pytest.raises(ValueError,match='base-forward'):policy.validate_resume(SimpleNamespace(moss_convrot_report=None),metadata)
    policy.validate_generation([SimpleNamespace(metadata=metadata)],native)
    native.layers[0].q=nn.Linear(256,8)
    with pytest.raises(ValueError,match='targets'):policy.validate_generation([SimpleNamespace(metadata=metadata)],native)


@pytest.mark.parametrize('damage',['json','format','function','empty','duplicate','bad_path'])
def test_malformed_record_refuses(damage):
    record=dict(format=policy.FORMAT,base_function='convrot_bf16',targets=['layers.0.q'])
    if damage=='format':record['format']='other'
    if damage=='function':record['base_function']='other'
    if damage=='empty':record['targets']=[]
    if damage=='duplicate':record['targets']*=2
    if damage=='bad_path':record['targets']=['layers..q']
    with pytest.raises(ValueError):policy.read_record({policy.KEY:'[' if damage=='json' else json.dumps(record)})


def test_conflicting_functions_refuse_and_receipt_clears():
    native=model()
    def file(function):return SimpleNamespace(metadata={policy.KEY:json.dumps(dict(format=policy.FORMAT,base_function=function,targets=['layers.0.q']))})
    with pytest.raises(ValueError,match='conflicting'):policy.validate_generation([file('dequantized'),file('convrot_bf16')],native)
    assert policy.describe(native) is None
    native._moss_convrot_generation=[dict(record=dict(base_function='dequantized',targets=['layers.0.q']),artifact='adapter')]
    assert policy.describe(native)['declared_adapters'][0]['target_count']==1
    native._moss_convrot_generation=[];assert policy.describe(native) is None

@pytest.mark.parametrize('fails',[False,True])
def test_training_finally_releases_prefetch(monkeypatch,fails):
    from core.training.lora_trainer import LoRATrainer
    from core.training.base_trainer import BaseTrainer
    trainer=LoRATrainer.__new__(LoRATrainer)
    trainer.is_moss_image=True;trainer.resume_from_checkpoint=None
    trainer.transformer=model();trainer._load_resume_adapter=lambda requested:None
    events=[];cache=SimpleNamespace(stream=SimpleNamespace(synchronize=lambda:events.append('sync')))
    trainer.transformer._moss_convrot_cache=cache
    trainer.transformer.layers[0].q._frozen_training_prefetch_cache=cache
    def train(*args,**kwargs):
        if fails:raise RuntimeError('training failed')
        return 'done'
    monkeypatch.setattr(BaseTrainer,'train',train)
    if fails:
        with pytest.raises(RuntimeError,match='training failed'):trainer.train()
    else:assert trainer.train()=='done'
    assert events==['sync']
    assert trainer.transformer._moss_convrot_cache is None
    assert trainer.transformer.layers[0].q._frozen_training_prefetch_cache is None
