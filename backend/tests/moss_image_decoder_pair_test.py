"""Independent byte/provenance verification precedes decoder publication."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from core.models.moss_image import decoder_rebind as rebind
from core.models.moss_image.decoder_rebind_verification import verify_pair,byte_equal
from core.models.common.single_file_format import read_metadata
from moss_image_decoder_rebind_test import source,trained,tensors


def rewrite(path,change):
    state=tensors(path);metadata=read_metadata(str(path))
    change(state,metadata)
    save_file(state,str(path),metadata=metadata)


@pytest.fixture
def pair(tmp_path):
    checkpoint,_=source(tmp_path)
    export,_=trained(tmp_path,checkpoint)
    output,report=rebind.export_checkpoint(checkpoint,export,tmp_path/'rebound')
    return checkpoint,output,report


def test_independent_proof_is_read_only_and_has_final_path(pair,monkeypatch):
    checkpoint,output,report=pair
    import core.models.moss_image.loader as loader
    def refused(*a,**k):raise AssertionError('backbone loading is forbidden')
    monkeypatch.setattr(loader,'load_components',refused)
    old={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in (checkpoint,output)}
    actual=verify_pair(checkpoint,output)
    assert actual==report['verification']
    assert actual['target']==str(output) and len(actual['shared_sha256'])==64
    assert actual['shared_tensors']>0
    assert old=={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in old}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['weight','dtype','missing','extra','step','unknown_metadata',
    'source_hash','target_hash','frozen_hash','changed_decoder_list','no_receipt','encoder','normalization'])
def test_tampering_is_refused(pair,change):
    checkpoint,output,_=pair
    def corrupt(state,metadata):
        name=next(key for key in state if key.startswith('layers.') and key.endswith('.weight'))
        if change=='weight':state[name].reshape(-1)[0]+=.1
        elif change=='dtype':state[name]=state[name].to(torch.float64)
        elif change=='missing':del state[name]
        elif change=='extra':state['unclaimed.weight']=torch.ones(1)
        elif change=='step':metadata['step']='999'
        elif change=='unknown_metadata':metadata['unverified']='extra'
        elif change=='no_receipt':del metadata[rebind.KEY]
        elif change=='encoder':
            key=next(key for key in state if key.startswith('vae.encoder.') and key.endswith('.weight'))
            state[key].reshape(-1)[0]+=.1
        elif change=='normalization':state['vae.bn.running_mean'].add_(.1)
        else:
            receipt=json.loads(metadata[rebind.KEY])
            key={'source_hash':'source_codec_hash','target_hash':'target_codec_hash','frozen_hash':'frozen_sha256',
                'changed_decoder_list':'changed_decoder_tensors'}[change]
            receipt[key]=[] if change=='changed_decoder_list' else '0'*len(receipt[key])
            metadata[rebind.KEY]=json.dumps(receipt)
    rewrite(output,corrupt)
    with pytest.raises(ValueError):verify_pair(checkpoint,output)


def test_signed_zero_is_not_a_byte_preserving_frozen_update():
    from torch import nn
    class Codec(nn.Module):
        config={}
        def __init__(self,negative=False):
            super().__init__();self.encoder=nn.Linear(1,1,bias=False);self.decoder=nn.Linear(1,1,bias=False)
            with torch.no_grad():self.encoder.weight.fill_(-0. if negative else 0.)
    a,b=Codec(),Codec(True)
    assert torch.equal(a.encoder.weight,b.encoder.weight)
    assert not byte_equal(a.encoder.weight,b.encoder.weight)
    with pytest.raises(ValueError,match='encoder/normalization'):rebind._proof(a,b)


@pytest.mark.parametrize('action',['cancel','source_mutation','target_mutation'])
def test_cancel_or_concurrent_mutation_cannot_prove_pair(pair,action):
    import os
    checkpoint,output,_=pair
    touched=False
    def progress(value):
        nonlocal touched
        if value['phase']!='verifying_shared_pair' or touched:return
        touched=True
        if action=='cancel':raise rebind.Cancelled('cancelled proof')
        path=checkpoint if action=='source_mutation' else output
        stamp=path.stat();os.utime(path,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000))
    with pytest.raises(rebind.Cancelled if action=='cancel' else ValueError):
        verify_pair(checkpoint,output,progress=progress)
    assert touched


@pytest.mark.parametrize('action',['cancel','corrupt'])
def test_failed_publication_verification_removes_only_owned_stage(tmp_path,monkeypatch,action):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    import core.models.moss_image.decoder_rebind_verification as verification
    actual=verification.verify_pair
    if action=='corrupt':
        def verify(a,b,**kwargs):
            rewrite(b,lambda state,meta:state['layers.0.proj.q.weight'].add_(.1))
            return actual(a,b,**kwargs)
        monkeypatch.setattr(verification,'verify_pair',verify)
    def progress(value):
        if action=='cancel' and value['phase']=='verifying_shared_pair':raise rebind.Cancelled('cancelled proof')
    sentinel=tmp_path/'sentinel';sentinel.write_text('keep')
    with pytest.raises(rebind.Cancelled if action=='cancel' else ValueError):
        rebind.export_checkpoint(checkpoint,export,tmp_path/'failed',progress=progress)
    assert sentinel.read_text()=='keep' and not (tmp_path/'failed').exists()
    assert not list(tmp_path.glob('.failed-*'))


def test_cli_reproves_bytes_without_cuda(pair):
    checkpoint,output,_=pair
    root=Path(__file__).resolve().parents[2]
    command=[sys.executable,str(root/'tools/verify_moss_image_decoder_pair.py'),
        '--source-path',str(checkpoint),'--target-path',str(output)]
    result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert '"cuda_initialized": false' in result.stdout
    rewrite(output,lambda state,meta:meta.update(step='999'))
    result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=90)
    assert result.returncode!=0 and 'shared metadata differs' in result.stderr
