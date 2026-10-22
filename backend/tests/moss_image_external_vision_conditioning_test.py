"""SigLIP2 prefixes reach the real frozen MOSS loss with per-row routing."""
import pytest
import torch
from PIL import Image
from transformers import AutoProcessor
from core.vision_encoder import SigLIP2VisionEncoderWrapper
from core.models.moss_image.external_vision import encode_reference_prompts
from core.models.moss_image.conditioning import encode_prompts
from moss_image_vision_conditioning_test import setup
from vision_encoder_portable_processor_test import fixture as vision_fixture


def fixture(root,monkeypatch):
    parts,_=setup(root)
    path,_=vision_fixture(root,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    vision=SigLIP2VisionEncoderWrapper(str(path),local_files_only=True)
    parts['transformer'].requires_grad_(False).eval()
    parts['text_encoder'].requires_grad_(True)
    return parts,vision


def image():return Image.new('RGB',(8,8),'red')


def gradient_total(parameters):return sum(float(parameter.grad.abs().sum()) for parameter in parameters if parameter.grad is not None)


@pytest.mark.parametrize('text,visual,routing',[(True,True,False),(True,True,True),(True,False,False),(False,True,False)])
def test_external_prefix_gradients_through_frozen_moss(tmp_path,monkeypatch,text,visual,routing):
    parts,vision=fixture(tmp_path,monkeypatch)
    features,mask=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],[[image()]],vision,
        device='cpu',max_sequence_length=64,train_text_encoder=text,train_vision_encoder=visual,gradient_routing=routing)
    prediction=parts['transformer'](torch.randn(1,8,2,2),torch.tensor([500.]),features,mask).sample
    prediction.square().mean().backward()
    assert (gradient_total(parts['text_encoder'].parameters())>0)==(text and not routing)
    assert (gradient_total(vision.parameters())>0)==visual
    assert all(parameter.grad is None for parameter in parts['transformer'].parameters())
    assert not torch.cuda.is_initialized()


def test_mixed_rows_route_only_reference_qwen_gradients(tmp_path,monkeypatch):
    parts,vision=fixture(tmp_path,monkeypatch)
    features,mask=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['a cat','cat'],[[image()],[]],vision,
        device='cpu',max_sequence_length=64,train_text_encoder=True,train_vision_encoder=True,gradient_routing=True)
    assert mask[0].sum()>mask[1].sum()
    prediction=parts['transformer'](torch.randn(2,8,2,2),torch.tensor([300.,600.]),features,mask).sample
    parameters=tuple(parts['text_encoder'].parameters())
    first=torch.autograd.grad(prediction[0].square().mean(),parameters,allow_unused=True,retain_graph=True)
    second=torch.autograd.grad(prediction[1].square().mean(),parameters,allow_unused=True)
    assert all(value is None or not torch.count_nonzero(value) for value in first)
    assert any(value is not None and torch.count_nonzero(value) for value in second)


def test_null_discards_all_external_tokens_and_matches_empty_caption(tmp_path,monkeypatch):
    parts,vision=fixture(tmp_path,monkeypatch)
    actual,mask=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],[[image()]],vision,
        device='cpu',max_sequence_length=64,drop_mask=[True],train_text_encoder=False,train_vision_encoder=True)
    expected,expected_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],[''],device='cpu',max_sequence_length=64)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    torch.testing.assert_close(mask,expected_mask,atol=0,rtol=0)
    assert not actual.requires_grad


def test_frozen_header_and_heterogeneous_modes_are_preserved(tmp_path,monkeypatch):
    parts,vision=fixture(tmp_path,monkeypatch)
    vision.model.train();vision.model.encoder.layers[0].eval()
    modes=[(module,module.training) for module in vision.model.modules()]
    features,_=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['cat'],[[image()]],vision,
        device='cpu',max_sequence_length=64)
    assert not features.requires_grad and all(module.training==mode for module,mode in modes)


def test_explicit_reconstruction_zeros_caption_features(tmp_path,monkeypatch):
    parts,vision=fixture(tmp_path,monkeypatch)
    features,mask=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],[[image()]],vision,
        device='cpu',max_sequence_length=64,reconstruction_mask=[True])
    assert not torch.count_nonzero(features[:,:-17])
    assert mask.all() and features.shape[1]>17
    with pytest.raises(ValueError,match='explicit reference'):
        encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['cat'],[[]],vision,
            device='cpu',max_sequence_length=64,reconstruction_mask=[True])


def test_reference_budget_refuses_before_encoding(tmp_path,monkeypatch):
    parts,vision=fixture(tmp_path,monkeypatch)
    import core.models.moss_image.external_vision as external
    monkeypatch.setattr(external,'encode_prompts',lambda *a,**k:pytest.fail('budget exceeded before native encode'))
    with pytest.raises(ValueError,match='token budget'):
        encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],['cat'],[[image(),image()]],vision,
            device='cpu',max_sequence_length=32)

@pytest.mark.parametrize('sharded',[False,True])
def test_owned_external_vision_payload_reload(tmp_path,monkeypatch,sharded):
    import hashlib
    from safetensors.torch import save_file
    from core.models.moss_image.external_vision import artifact_payload,load_payload
    parts,vision=fixture(tmp_path,monkeypatch)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=hashlib.sha256(b'source').hexdigest())
    state['video_embedder.unrelated']=torch.ones(2)
    if sharded:
        from core.models.common.quantized_export import ShardWriter
        writer=ShardWriter(str(tmp_path/'primary.safetensors'),metadata,10000)
        for key,value in state.items():writer.add(key,value)
        source=writer.close()
    else:
        source=tmp_path/'primary.safetensors';save_file(state,str(source),metadata=metadata)
    restored=load_payload(source,target_dim=256)
    args=(parts['text_encoder'],parts['tokenizer'],['a cat'],[[image()]])
    expected=encode_reference_prompts(*args,vision,device='cpu',max_sequence_length=64)[0]
    actual=encode_reference_prompts(*args,restored,device='cpu',max_sequence_length=64)[0]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    with pytest.raises(ValueError,match='identity or target width'):load_payload(source,target_dim=512)


@pytest.mark.parametrize('damage',['weights','processor','record'])
def test_owned_external_vision_payload_tamper_refuses(tmp_path,monkeypatch,damage):
    import json
    from safetensors.torch import save_file
    from core.models.moss_image.external_vision import PREFIX,KEY,artifact_payload,load_payload
    parts,vision=fixture(tmp_path,monkeypatch)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256='1'*64)
    if damage=='weights':state[PREFIX+'header_token'].add_(1)
    elif damage=='processor':
        record=json.loads(metadata[KEY]);record['processor_sha256']='0'*64;metadata[KEY]=json.dumps(record)
    else:metadata[KEY]='{}'
    source=tmp_path/'bad.safetensors';save_file(state,str(source),metadata=metadata)
    with pytest.raises(ValueError):load_payload(source,target_dim=256)

@pytest.mark.parametrize('failure',[None,'cancel','budget','vision'])
def test_external_timeline_profiles_and_cleanup(tmp_path,monkeypatch,failure):
    from core.models.moss_image.conditioning_timeline import ConditioningTimeline
    parts,vision=fixture(tmp_path,monkeypatch)
    encoder=parts['text_encoder']
    class Session:
        step=0
        def set_step(self,index,total):self.step=index
        def execution_signature(self,components):return self.step%2
    session=Session()
    calls=[];original=vision.encode
    def encode(*args,**kwargs):
        calls.append(1)
        if failure=='vision':raise RuntimeError('vision failed')
        return original(*args,**kwargs)
    monkeypatch.setattr(vision,'encode',encode)
    def cancel():
        if failure=='cancel' and session.step==1:raise RuntimeError('cancelled')
    prompts={'positive':['cat','a cat'],'negative':['','a'],'nag_negative':['a','']}
    references={'positive':[[image()],[]]}
    options=dict(steps=4,te_device='cpu',device='cpu',max_sequence_length=16 if failure=='budget' else 64,
        cancel=cancel,references=references,vision_encoder=vision)
    if failure:
        with pytest.raises((RuntimeError,ValueError)):
            ConditioningTimeline(session,encoder,parts['tokenizer'],prompts,**options)
    else:
        timeline=ConditioningTimeline(session,encoder,parts['tokenizer'],prompts,**options)
        assert len(calls)==2 and timeline.receipt()['step_profiles']==[0,1,0,1]
        for index in range(4):
            rows=timeline(index,4)
            for role,text in prompts.items():
                if role=='positive':
                    expected,mask=encode_reference_prompts(encoder,parts['tokenizer'],text,references[role],vision,
                        device='cpu',max_sequence_length=64)
                else:
                    expected,mask=encode_prompts(encoder,parts['tokenizer'],text,device='cpu',max_sequence_length=64)
                torch.testing.assert_close(rows[role],expected,atol=0,rtol=0)
                assert torch.equal(rows[role+'_mask'],mask) and not rows[role].requires_grad
        assert timeline.receipt()['reference_images']=={'positive':[1,0]}
    assert session.step==0 and torch.device(vision.device).type=='cpu'
    assert all(parameter.device.type=='cpu' for parameter in encoder.parameters())
    assert all(parameter.grad is None for parameter in vision.parameters())


def test_external_timeline_rejects_ambiguous_provider(tmp_path,monkeypatch):
    from core.models.moss_image.conditioning_timeline import ConditioningTimeline
    parts,vision=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='one reference encoder'):
        ConditioningTimeline(None,parts['text_encoder'],parts['tokenizer'],{'positive':['cat']},
            steps=1,te_device='cpu',device='cpu',max_sequence_length=64,cancel=lambda:None,
            references={'positive':[[image()]]},vision_encoder=vision,processor=object())


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_external_timeline_matches_actual_qwen_adapter_windows(tmp_path,monkeypatch,algorithm,decompose):
    from copy import deepcopy
    from moss_image_text_timeline_test import trained
    from core.models.moss_image.conditioning_timeline import ConditioningTimeline
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    parts,path=trained(tmp_path,algorithm,decompose)
    source,_=vision_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    vision=SigLIP2VisionEncoderWrapper(str(source),local_files_only=True)
    encoder=parts['text_encoder'];before=deepcopy(encoder.state_dict())
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path),step_range=[250,500])],
        parts['transformer'],component(parts['transformer']),[text_component(encoder)])
    try:
        prompts={'positive':['cat'],'negative':['']}
        timeline=ConditioningTimeline(session,encoder,parts['tokenizer'],prompts,steps=4,
            te_device='cpu',device='cpu',max_sequence_length=64,cancel=lambda:None,
            references={'positive':[[image()]]},vision_encoder=vision)
        assert timeline.receipt()['step_profiles']==[0,1,1,0]
        assert not torch.equal(timeline(0,4)['positive'],timeline(1,4)['positive'])
        for index in range(4):
            session.set_step(index,4)
            expected,mask=encode_reference_prompts(encoder,parts['tokenizer'],['cat'],[[image()]],vision,
                device='cpu',max_sequence_length=64)
            rows=timeline(index,4)
            torch.testing.assert_close(rows['positive'],expected,atol=0,rtol=0)
            assert torch.equal(rows['positive_mask'],mask)
            negative,mask=encode_prompts(encoder,parts['tokenizer'],[''],device='cpu',max_sequence_length=64)
            torch.testing.assert_close(rows['negative'],negative,atol=0,rtol=0)
    finally:session.release()
    assert all(torch.equal(value,encoder.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('damage',['record','processor','metadata_type'])
def test_external_shard_index_cannot_disagree_with_payload(tmp_path,monkeypatch,damage):
    import json
    from core.models.common.quantized_export import ShardWriter
    from core.models.common.vision_processor_artifact import KEY as PROCESSOR
    from core.models.moss_image.external_vision import artifact_payload,load_payload,KEY
    _,vision=fixture(tmp_path,monkeypatch)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256='1'*64)
    writer=ShardWriter(str(tmp_path/'primary.safetensors'),metadata,10000)
    for key,value in state.items():writer.add(key,value)
    entry=writer.close();data=json.loads(open(entry,encoding='utf-8').read())
    if damage=='metadata_type':data['metadata']=[]
    else:data['metadata'][KEY if damage=='record' else PROCESSOR]='{}'
    from pathlib import Path
    Path(entry).write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='index'):load_payload(entry,target_dim=256)


def test_external_payload_rechecks_hydrated_weights(tmp_path,monkeypatch):
    from safetensors.torch import save_file
    from core.models.moss_image.external_vision import artifact_payload,load_payload
    import core.vision_encoder as module
    _,vision=fixture(tmp_path,monkeypatch)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256='1'*64)
    path=tmp_path/'primary.safetensors';save_file(state,str(path),metadata=metadata)
    original=module.SigLIP2VisionEncoderWrapper
    def changed(*args,**kwargs):
        result=original(*args,**kwargs)
        with torch.no_grad():result.header_token.add_(1)
        return result
    monkeypatch.setattr(module,'SigLIP2VisionEncoderWrapper',changed)
    with pytest.raises(ValueError,match='changed during loading'):load_payload(path,target_dim=256)
