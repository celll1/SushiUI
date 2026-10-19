"""Bounded pixel residency and immutable preflight for CPU IO calibration."""
import hashlib
import json
import weakref
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from core.models.moss_image import conditioning, native_io_calibration as calibration


def plan(tmp_path):
    cases=[]
    for index,color in enumerate(('red','green','blue','yellow')):
        name=f'{index}.png'
        Image.new('RGB',(32,32),color).save(tmp_path/name)
        cases.append(dict(image=name,prompt=f'image {index}',split='train' if index<2 else 'validation'))
    value=dict(version=1,seed=93,width=32,height=32,max_sequence_length=12,sigmas=[0.,.3,1.],cases=cases)
    path=tmp_path/'plan.json';path.write_text(json.dumps(value),encoding='utf-8')
    return path,value


def encoders(monkeypatch):
    monkeypatch.setattr(conditioning,'codec_stride',lambda vae:16)
    monkeypatch.setattr(conditioning,'encode_images',lambda vae,pixels,**kw:pixels[:,:,::4,::4].clone())
    def prompt(encoder,tokenizer,prompts,**kwargs):
        return torch.full((1,2,4),float(prompts[0].split()[-1])),torch.ones(1,2,dtype=torch.bool)
    monkeypatch.setattr(conditioning,'encode_prompts',prompt)
    return dict(vae=SimpleNamespace(),text_encoder=None,tokenizer=None)


def test_pixel_residency_is_one_image_and_cases_keep_exact_rng_domain(tmp_path,monkeypatch):
    manifest,value=plan(tmp_path);parts=encoders(monkeypatch)
    original=calibration._manifest_pixels;live=[];reads=[]
    def observe(path,width,height):
        assert not any(reference() is not None for reference in live)
        result=original(path,width,height)
        live.append(weakref.ref(result[0]));reads.append(path.name)
        return result
    monkeypatch.setattr(calibration,'_manifest_pixels',observe)
    rng=torch.get_rng_state().clone()
    training,validation,receipt=calibration.prepare_cases(parts,manifest)
    assert torch.equal(torch.get_rng_state(),rng)
    assert reads==[item['image'] for item in value['cases']]*2
    assert all(reference() is None for reference in live)
    assert receipt['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert len(training)==len(validation)==6
    for item,record in zip(value['cases'],receipt['cases']):
        pixels,digest,identity=original(tmp_path/item['image'],32,32)
        assert (digest,identity)==(record['source_sha256'],record['pixel_sha256'])
        clean=pixels[:,:,::4,::4].clone()
        index=int(item['prompt'].split()[-1]);split=training if index<2 else validation
        for offset,sigma in enumerate(value['sigmas']):
            case=split[(index%2)*len(value['sigmas'])+offset]
            domain=f'moss-plain-io-calibration-v1:93:{identity}:{float(sigma).hex()}'
            seed=int.from_bytes(hashlib.sha256(domain.encode()).digest()[:8],'big')%(2**63)
            noise=torch.randn(clean.shape,generator=torch.Generator('cpu').manual_seed(seed))
            torch.testing.assert_close(case['state'],clean*(1-sigma)+noise*sigma,rtol=0,atol=0)
            torch.testing.assert_close(case['timestep'],torch.tensor([sigma*1000]),rtol=0,atol=0)
            assert (case['text']==index).all() and case['mask'].all()


@pytest.mark.parametrize('mutation',['pixels','same_pixels_new_bytes'])
def test_changed_source_rejected_before_encoding(tmp_path,monkeypatch,mutation):
    manifest,_=plan(tmp_path);parts=encoders(monkeypatch);calls=[]
    def forbidden(*args,**kwargs):
        calls.append(True);raise AssertionError('Changed source reached encoder')
    monkeypatch.setattr(conditioning,'encode_images',forbidden)
    def progress(event):
        if event['phase']=='encoding' and event['current']==0:
            path=tmp_path/'0.png'
            if mutation=='pixels':Image.new('RGB',(32,32),'black').save(path)
            else:path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='changed after validation'):
        calibration.prepare_cases(parts,manifest,progress=progress)
    assert not calls


def test_change_to_later_source_during_encoding_is_detected(tmp_path,monkeypatch):
    manifest,_=plan(tmp_path);parts=encoders(monkeypatch);original=conditioning.encode_images;calls=[]
    def mutate(vae,pixels,**kwargs):
        calls.append(True)
        Image.new('RGB',(32,32),'black').save(tmp_path/'1.png')
        return original(vae,pixels,**kwargs)
    monkeypatch.setattr(conditioning,'encode_images',mutate)
    with pytest.raises(ValueError,match='changed after validation'):calibration.prepare_cases(parts,manifest)
    assert len(calls)==1


def test_cancel_between_sigmas_stops_before_next_noise_allocation(tmp_path,monkeypatch):
    manifest,_=plan(tmp_path);parts=encoders(monkeypatch);draws=[];original=torch.randn
    class Cancelled(Exception):pass
    def draw(*args,**kwargs):
        draws.append(True);return original(*args,**kwargs)
    def cancel():
        if draws:raise Cancelled
    monkeypatch.setattr(torch,'randn',draw)
    with pytest.raises(Cancelled):calibration.prepare_cases(parts,manifest,cancel_check=cancel)
    assert len(draws)==1
