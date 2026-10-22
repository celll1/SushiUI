"""Selective Qwen Vision loading with unchanged real native decoder ownership."""
import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import load_file,save_file
from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_reference_encoder_test import references
from iris_3b_encoder_override_test import owner
from core.models.iris_3b.loader import save_model,load_components
from core.models.iris_3b.generation_references import ensure_reference_encoder
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder


def source(tmp_path):
    model,cfg,reference=fixture(tmp_path)
    path=save_model(model,cfg,tmp_path/'native.safetensors')
    instance=owner();instance.iris_3b_components=load_components(path,dtype=torch.float32)
    return instance,reference,Path(cfg.text_encoder.pretrained)


def layout(root,kind):
    state=load_file(str(root/'model.safetensors'))
    if kind=='single':return
    (root/'model.safetensors').unlink()
    if kind in ['bin','legacy_bin']:
        torch.save(state,root/'pytorch_model.bin',_use_new_zipfile_serialization=kind=='bin');return
    vision={key:value for key,value in state.items() if key.startswith('model.visual.')}
    language={key:value for key,value in state.items() if not key.startswith('model.visual.')}
    suffix='safetensors' if kind=='sharded' else 'bin'
    write=save_file if suffix=='safetensors' else torch.save
    write(vision,str(root/('vision.'+suffix)));write(language,str(root/('language.'+suffix)))
    mapping={key:'vision.'+suffix for key in vision}|{key:'language.'+suffix for key in language}
    name='model.safetensors.index.json' if suffix=='safetensors' else 'pytorch_model.bin.index.json'
    (root/name).write_text(json.dumps({'weight_map':mapping}),encoding='utf-8')
    # A loaded native decoder must not require its source shards again.
    (root/('language.'+suffix)).unlink()


@pytest.mark.parametrize('kind',['single','sharded','bin','sharded_bin','legacy_bin'])
def test_real_selective_source_exact_vision_conditioning_no_language_reload(tmp_path,monkeypatch,kind):
    instance,oracle,root=source(tmp_path);layout(root,kind)
    old=instance.iris_3b_components['text_encoder'];before=old.encode(['red fox'])
    from transformers import Qwen3VLForConditionalGeneration,Qwen3VLTextModel
    monkeypatch.setattr(Qwen3VLForConditionalGeneration,'from_pretrained',lambda *a,**k:pytest.fail('full Qwen reload'))
    original=Qwen3VLTextModel.__init__;meta=[]
    def constructor(self,*a,**k):
        original(self,*a,**k)
        assert all(p.is_meta for p in self.parameters())
        meta.append(sum(p.numel() for p in self.parameters()))
    monkeypatch.setattr(Qwen3VLTextModel,'__init__',constructor)
    from core.models.iris_3b import reference_source
    safe=reference_source.safe_open;reads=[]
    class Handle:
        def __init__(self,*a,**k):self.context=safe(*a,**k)
        def __enter__(self):self.handle=self.context.__enter__();return self
        def __exit__(self,*a):return self.context.__exit__(*a)
        def keys(self):return self.handle.keys()
        def get_slice(self,key):return self.handle.get_slice(key)
        def get_tensor(self,key):
            assert key.startswith('model.visual.');reads.append(key);return self.handle.get_tensor(key)
    monkeypatch.setattr(reference_source,'safe_open',Handle)
    rng=torch.get_rng_state().clone();loaded=ensure_reference_encoder(instance)
    assert torch.equal(rng,torch.get_rng_state())
    assert meta and loaded.decoder is old.decoder
    assert not any(p.is_meta for p in loaded.reference_model.parameters())
    assert not any(b.is_meta for b in loaded.reference_model.buffers())
    torch.testing.assert_close(loaded.encode(['red fox']).embeddings,before.embeddings,rtol=0,atol=0)
    for key,value in oracle.vision.state_dict().items():assert torch.equal(value,loaded.vision.state_dict()[key])
    images=[image.convert('RGB') for image in references()]
    expected=oracle.encode(['red fox'],[images]);actual=loaded.encode(['red fox'],[images])
    torch.testing.assert_close(actual.embeddings,expected.embeddings,rtol=0,atol=0)
    assert torch.equal(actual.mask,expected.mask)
    if kind in ['single','sharded']:assert len(reads)==len(loaded.vision.state_dict())
    assert loaded.reference_model.training is False and loaded.vision.training is False
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('bad',['missing','extra','nan','shape','context','decoder','processor','path'])
def test_malformed_source_refuses_without_live_owner_mutation(tmp_path,bad):
    instance,oracle,root=source(tmp_path)
    old=dict(instance.iris_3b_components);cfg=old['config'].text_encoder
    decoder=old['text_encoder'].decoder;weights={key:value.clone() for key,value in decoder.state_dict().items()}
    if bad in ['context','decoder','processor']:
        if bad=='processor':
            from transformers import AutoProcessor
            processor=AutoProcessor.from_pretrained(root,local_files_only=True)
            processor.image_processor.patch_size=3;processor.save_pretrained(root)
        else:
            path=root/'config.json';data=json.loads(path.read_text(encoding='utf-8'))
            if bad=='context':data['text_config']['max_position_embeddings']=1
            else:data['text_config']['intermediate_size']+=32
            path.write_text(json.dumps(data),encoding='utf-8')
    elif bad=='path':
        layout(root,'sharded');path=root/'model.safetensors.index.json'
        data=json.loads(path.read_text(encoding='utf-8'));key=next(k for k in data['weight_map'] if k.startswith('model.visual.'))
        data['weight_map'][key]='../outside.safetensors';path.write_text(json.dumps(data),encoding='utf-8')
    else:
        path=root/'model.safetensors';state=load_file(str(path));key=next(k for k in state if k.startswith('model.visual.'))
        if bad=='missing':del state[key]
        if bad=='extra':state['model.visual.extra']=torch.ones(1)
        if bad=='nan':state[key].fill_(float('nan'))
        if bad=='shape':state[key]=state[key].flatten()[:1]
        save_file(state,str(path))
    with pytest.raises(ValueError):ensure_reference_encoder(instance)
    assert all(instance.iris_3b_components[key] is value for key,value in old.items())
    assert old['config'].text_encoder is cfg
    assert decoder.training is False and all(not p.requires_grad for p in decoder.parameters())
    for key,value in weights.items():assert torch.equal(value,decoder.state_dict()[key])


@pytest.mark.parametrize('dtype',['float16','bfloat16'])
def test_half_precision_vision_and_nonpersistent_buffers_match_full_loader(tmp_path,dtype):
    from dataclasses import replace
    model,cfg,_=fixture(tmp_path)
    cfg.text_encoder=replace(cfg.text_encoder,dtype=dtype)
    oracle=IrisReferenceTextEncoder(cfg.text_encoder,max_reference_tokens=8)
    path=save_model(model,cfg,tmp_path/'native.safetensors')
    instance=owner();instance.iris_3b_components=load_components(path,dtype=getattr(torch,dtype))
    old=instance.iris_3b_components['text_encoder']
    loaded=IrisReferenceTextEncoder.from_native(old,max_reference_tokens=8)
    assert loaded.decoder is old.decoder
    for key,value in oracle.vision.state_dict().items():
        assert torch.equal(value,loaded.vision.state_dict()[key])
    buffers=dict(loaded.vision.named_buffers())
    for key,value in oracle.vision.named_buffers():
        assert value.dtype==buffers[key].dtype
        assert torch.equal(value,buffers[key])
    images=[image.convert('RGB') for image in references()]
    actual=loaded.encode(['red fox'],[images]);expected=oracle.encode(['red fox'],[images])
    torch.testing.assert_close(actual.embeddings,expected.embeddings,rtol=0,atol=0)
    assert torch.equal(actual.mask,expected.mask)
