"""Portable SigLIP2 checkpoints preserve pixels, features and trained header state."""
from copy import deepcopy
import json
import hashlib
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor,Siglip2ImageProcessor,Siglip2VisionModel,Siglip2VisionConfig
from core import vision_encoder as wrapper
from core.models.common.vision_processor_artifact import KEY,metadata,describe,restore


def fixture(root,monkeypatch,portable=True):
    config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,
        patch_size=2,num_channels=3,num_patches=16,attention_dropout=0.,layer_norm_eps=1e-6,hidden_act='gelu_pytorch_tanh')
    monkeypatch.setitem(wrapper._KNOWN_CONFIGS,32,dict(config,processor_repo='local-only-test',model_type='siglip2_vision_model'))
    model=Siglip2VisionModel(Siglip2VisionConfig(**config))
    processor=Siglip2ImageProcessor(patch_size=2,max_num_patches=16)
    path=root/'vision.safetensors'
    save_file(model.state_dict(),str(path),metadata=metadata(processor,2) if portable else {})
    return path,processor


def test_portable_reload_never_fetches_and_matches_processor_and_features(tmp_path,monkeypatch):
    path,processor=fixture(tmp_path,monkeypatch)
    def forbidden(*args,**kwargs):pytest.fail('Portable checkpoint attempted remote/cache processor lookup')
    monkeypatch.setattr(AutoProcessor,'from_pretrained',forbidden)
    vision=wrapper.SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
    images=[Image.new('RGB',(8,6),'red'),Image.new('RGB',(6,8),'blue')]
    original=processor(images=images,return_tensors='pt');restored=vision.processor(images=images,return_tensors='pt')
    assert original.keys()==restored.keys()
    for key,value in original.items():torch.testing.assert_close(value,restored[key],atol=0,rtol=0)
    before=vision.encode(images,target_dim=64,dtype=torch.float32)[0].detach()
    assert before.shape==(1,33,64)
    output=tmp_path/'roundtrip.safetensors'
    save_file(vision.state_dict_for_save(),str(output),metadata=vision.artifact_metadata())
    loaded=wrapper.SigLIP2VisionEncoderWrapper(str(output),local_files_only=True)
    actual,negative=loaded.encode(images,target_dim=64,dtype=torch.float32)
    torch.testing.assert_close(actual,before,atol=0,rtol=0)
    assert not torch.count_nonzero(negative)
    assert describe(loaded.processor,2)==describe(processor,2)
    assert not torch.cuda.is_initialized()


def test_trained_backbone_and_header_are_portable(tmp_path,monkeypatch):
    path,processor=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    vision=wrapper.SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
    images=[Image.new('RGB',(8,8),'green')]
    baseline=vision.header_token.detach().clone()
    optimizer=torch.optim.SGD(vision.parameters(),lr=.01)
    output,_=vision.encode(images,target_dim=64,dtype=torch.float32,with_grad=True)
    output.square().mean().add(output.mean()).backward();optimizer.step()
    assert not torch.equal(vision.header_token,baseline)
    expected=vision.encode(images,target_dim=64,dtype=torch.float32)[0].detach()
    target=tmp_path/'trained.safetensors';save_file(vision.state_dict_for_save(),str(target),metadata=vision.artifact_metadata())
    loaded=wrapper.SigLIP2VisionEncoderWrapper(str(target),local_files_only=True)
    torch.testing.assert_close(loaded.encode(images,target_dim=64,dtype=torch.float32)[0],expected,atol=0,rtol=0)


@pytest.mark.parametrize('damage',['checksum','class','geometry','budget','json','oversized'])
def test_invalid_portable_processor_refuses_without_fallback(tmp_path,monkeypatch,damage):
    path,processor=fixture(tmp_path,monkeypatch)
    values=metadata(processor,2)
    if damage=='json':values[KEY]='{'
    elif damage=='oversized':values[KEY]=' '*70000
    else:
        value=json.loads(values[KEY])
        if damage=='checksum':value['sha256']='0'*64
        elif damage=='class':value['class_name']='AutoProcessor'
        elif damage=='geometry':value['config']['patch_size']=16
        else:value['config']['max_num_patches']=0
        if damage!='checksum':
            body={key:part for key,part in value.items() if key!='sha256'}
            value['sha256']=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        values[KEY]=json.dumps(value)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('invalid record fell back'))
    with pytest.raises(ValueError):restore(values,2)


def test_local_only_legacy_lookup_never_falls_back(tmp_path,monkeypatch):
    path,_=fixture(tmp_path,monkeypatch,portable=False);calls=[]
    def missing(*args,**kwargs):calls.append((args,kwargs));raise OSError('cache absent')
    monkeypatch.setattr(AutoProcessor,'from_pretrained',missing)
    with pytest.raises(ValueError,match='local SigLIP2 processor'):
        wrapper.SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
    assert calls==[(('local-only-test',),dict(local_files_only=True))]


def test_legacy_default_keeps_existing_processor_lookup(tmp_path,monkeypatch):
    path,processor=fixture(tmp_path,monkeypatch,portable=False);calls=[]
    def cached(*args,**kwargs):calls.append((args,kwargs));return processor
    monkeypatch.setattr(AutoProcessor,'from_pretrained',cached)
    loaded=wrapper.SigLIP2VisionEncoderWrapper(str(path))
    assert loaded.processor is processor and calls==[(('local-only-test',),{})]

def test_embedded_prefix_isolated_from_primary_model_tensors(tmp_path,monkeypatch):
    path,processor=fixture(tmp_path,monkeypatch)
    from safetensors.torch import load_file
    prefix='text_encoder.__moss_external_vision__.'
    state={prefix+key:value for key,value in load_file(str(path)).items()}
    state['transformer.unrelated.weight']=torch.ones(3,3)
    source=tmp_path/'primary.safetensors';save_file(state,str(source),metadata=metadata(processor,2))
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    vision=wrapper.SigLIP2VisionEncoderWrapper(str(source),local_files_only=True,state_prefix=prefix)
    assert vision.hidden_size==32
    assert not any(name.startswith('transformer.') for name in vision.state_dict_for_save())
    with pytest.raises(ValueError,match='declared prefix'):
        wrapper.SigLIP2VisionEncoderWrapper(str(source),local_files_only=True,state_prefix='missing.')


def test_shared_vision_checkpoint_embeds_processor(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from core.training.base_trainer import BaseTrainer
    from safetensors import safe_open
    path,processor=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    vision=wrapper.SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
    owner=SimpleNamespace(vision_encoder=vision,output_dir=tmp_path,run_name='test',log_prefix='test')
    BaseTrainer._save_vision_encoder_checkpoint(owner,3,0)
    saved=tmp_path/'test_vision_encoder_step_000003.safetensors'
    with safe_open(str(saved),framework='pt',device='cpu') as handle:
        values=handle.metadata();assert KEY in values and values['step']=='3'
    loaded=wrapper.SigLIP2VisionEncoderWrapper(str(saved),local_files_only=True)
    assert describe(loaded.processor,2)==describe(processor,2)

def test_sharded_embedded_prefix_and_index_ownership(tmp_path,monkeypatch):
    from core.models.common.quantized_export import ShardWriter
    from safetensors.torch import load_file
    path,processor=fixture(tmp_path,monkeypatch)
    prefix='text_encoder.__moss_external_vision__.'
    writer=ShardWriter(str(tmp_path/'primary.safetensors'),metadata(processor,2),10000)
    writer.add('transformer.unrelated.weight',torch.ones(100,100))
    for key,value in load_file(str(path)).items():writer.add(prefix+key,value)
    entry=writer.close()
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    loaded=wrapper.SigLIP2VisionEncoderWrapper(entry,local_files_only=True,state_prefix=prefix)
    assert loaded.hidden_size==32
    value=json.loads(open(entry,encoding='utf-8').read())
    key=next(key for key in value['weight_map'] if key.startswith(prefix))
    value['weight_map'][key]='../outside.safetensors'
    bad=tmp_path/'bad.safetensors.index.json';bad.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='local basenames'):
        wrapper.SigLIP2VisionEncoderWrapper(str(bad),local_files_only=True,state_prefix=prefix)

def test_duplicate_processor_metadata_keys_refuse(tmp_path,monkeypatch):
    _,processor=fixture(tmp_path,monkeypatch)
    values=metadata(processor,2)
    values[KEY]=values[KEY].replace('{','{"format":"duplicate",',1)
    with pytest.raises(ValueError):restore(values,2)