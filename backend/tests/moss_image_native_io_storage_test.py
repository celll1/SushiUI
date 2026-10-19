"""Disk-backed cases/teacher fits preserve CPU math and own temporary lifetimes."""
from copy import deepcopy
import weakref

import pytest
import torch
from core.models.moss_image.native_io_storage import NativeIOStorage,PacketSequence
from core.models.moss_image.native_io_calibration import prepare_cases,calibrate,case_digest,validate_cases
from moss_image_native_io_calibration_test import source,cases
from moss_image_native_io_pixel_residency_test import plan,encoders


def save_cases(storage,values):
    result=storage.sequence()
    for value in values:result.append(value)
    return result


def test_prepared_case_regeneration_matches_resident_cases_without_rng_changes(tmp_path,monkeypatch):
    manifest,_=plan(tmp_path);parts=encoders(monkeypatch)
    resident=prepare_cases(parts,manifest)
    rng=torch.get_rng_state().clone()
    with NativeIOStorage(tmp_path) as storage:
        root=storage.root
        training,validation,receipt=prepare_cases(parts,manifest,_storage=storage)
        assert receipt==resident[2]
        assert len(list(root.glob('*.pt')))==4
        assert isinstance(training,PacketSequence) and len(training)==len(validation)==6
        for expected,actual in zip(resident[:2],(training,validation)):
            for a,b in zip(expected,actual):
                for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        before=training[0]['state'];before.fill_(99)
        torch.testing.assert_close(training[0]['state'],resident[0][0]['state'],rtol=0,atol=0)
        assert torch.equal(torch.get_rng_state(),rng)
    assert not root.exists()


@pytest.mark.parametrize('target',[False,True])
@pytest.mark.parametrize('gaussian',[False,True])
@pytest.mark.parametrize('summary',[False,True])
def test_disk_cases_and_teachers_match_resident_fit_exactly(tmp_path,target,gaussian,summary):
    torch.manual_seed(19);model=source(3,5,gaussian)
    if summary:
        from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,2).eval()
        with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    if target:
        from core.models.moss_image.target_channel_io import fuse
        fuse(model,model.vae_latent_bridge)
    other=deepcopy(model);training=cases(model,19);validation=cases(model,20,1)
    expected=calibrate(model,training,validation,ridge=.01)
    rng=torch.get_rng_state().clone()
    with NativeIOStorage(tmp_path) as storage:
        root=storage.root
        actual=calibrate(other,save_cases(storage,training),save_cases(storage,validation),ridge=.01,_storage=storage)
        assert len(list(root.glob('*.pt')))==6
    assert actual==expected and not root.exists() and torch.equal(torch.get_rng_state(),rng)
    for name,value in model.state_dict().items():torch.testing.assert_close(other.state_dict()[name],value,rtol=0,atol=0)


@pytest.mark.parametrize('phase',['teacher_capture','input_fit','validation_central','readout_capture','validation_fitted'])
def test_cancel_rolls_back_and_removes_all_packets(tmp_path,phase):
    model=source(3,5,True);original={k:v.clone() for k,v in model.state_dict().items()};pair=model.vae_latent_bridge
    def progress(event):
        if event['phase']==phase:raise RuntimeError('cancel-storage')
    with pytest.raises(RuntimeError,match='cancel-storage'):
        with NativeIOStorage(tmp_path) as storage:
            root=storage.root
            calibrate(model,save_cases(storage,cases(model,31)),save_cases(storage,cases(model,32,1)),ridge=.01,_storage=storage,progress=progress)
    assert not root.exists() and model.vae_latent_bridge is pair
    assert all(torch.equal(model.state_dict()[k],v) for k,v in original.items())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_packet_write_failure_cleans_owned_directory(tmp_path,monkeypatch):
    def fail(*args,**kwargs):raise OSError('disk full')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(OSError,match='disk full'):
        with NativeIOStorage(tmp_path) as storage:
            root=storage.root;storage.sequence().append(torch.ones(2))
    assert not root.exists()


def test_sequence_retains_no_tensor_cache_and_normalizes_like_resident_validation(tmp_path):
    model=source(3,5);values=cases(model,33,1)
    values[0]['state']=values[0]['state'].double();values[0]['timestep']=values[0]['timestep'].double()
    resident=validate_cases(values,model,20)
    with NativeIOStorage(tmp_path) as storage:
        raw=save_cases(storage,values);sequence=validate_cases(raw,model,20)
        actual=sequence[0]
        assert actual['state'].dtype==actual['timestep'].dtype==torch.float32
        for key in actual:torch.testing.assert_close(actual[key],resident[0][key],rtol=0,atol=0)
        reference=weakref.ref(actual['state']);del actual
        assert reference() is None
        assert len(sequence[:1])==1 and len(sequence[1:])==0
        with pytest.raises(IndexError):sequence[1]


def test_case_hash_matches_equality_across_dtype_and_signed_zero():
    original=dict(state=torch.tensor([[-0.,1.]]),text=torch.tensor([[2.,0.]]),timestep=torch.tensor([200.]),mask=torch.tensor([[1,0]]))
    alternate={k:v.double().clone() for k,v in original.items()}
    alternate['state'][0,0]=0.
    assert case_digest(original)==case_digest(alternate)
    for key in original:
        changed=deepcopy(original);changed[key].view(-1)[-1]+=1
        assert case_digest(original)!=case_digest(changed)
    changed=deepcopy(original);changed['mask']=None
    assert case_digest(original)!=case_digest(changed)


def test_duplicate_disk_case_refused_before_model_mutation(tmp_path):
    model=source(3,5);pair=model.vae_latent_bridge;values=cases(model,34,1)
    with NativeIOStorage(tmp_path) as storage:
        training=save_cases(storage,values)
        with pytest.raises(ValueError,match='repeats a training case'):calibrate(model,training,values,ridge=.01,_storage=storage)
    assert model.vae_latent_bridge is pair

@pytest.mark.parametrize('layout',['residual','hybrid'])
def test_refiner_base_teacher_is_spooled_and_matches_resident_calibration(tmp_path,layout):
    from moss_image_native_io_structure_test import equipped,cases as structure_cases
    from core.models.moss_image.loader import load_components
    saved=equipped(tmp_path,layout,True)
    model=load_components(saved,torch_dtype=torch.float32)['transformer']
    other=load_components(saved,torch_dtype=torch.float32)['transformer']
    training=structure_cases(model,37);validation=structure_cases(model,38)
    expected=calibrate(model,training,validation,ridge=.01)
    with NativeIOStorage(tmp_path) as storage:
        root=storage.root
        actual=calibrate(other,save_cases(storage,training),save_cases(storage,validation),ridge=.01,_storage=storage)
        assert len(list(root.glob('*.pt')))==10
    assert actual==expected and not root.exists()
    for name,value in model.state_dict().items():torch.testing.assert_close(other.state_dict()[name],value,rtol=0,atol=0)


def test_disk_validation_preserves_optional_missing_mask(tmp_path):
    model=source(3,5);values=cases(model,41,1);values[0].pop('mask')
    expected=validate_cases(values,model,20)
    with NativeIOStorage(tmp_path) as storage:
        actual=validate_cases(save_cases(storage,values),model,20)
        assert actual[0]['mask'] is None
        for key in ('state','text','timestep'):torch.testing.assert_close(actual[0][key],expected[0][key],rtol=0,atol=0)

@pytest.mark.parametrize('cancelled',[False,True])
def test_actual_export_cleans_scratch_on_success_and_cancel(tmp_path,cancelled):
    import hashlib
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from moss_image_native_io_api_test import legacy
    source_path=legacy(tmp_path)
    source_hash=hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest,_=plan(tmp_path);seen=[]
    def progress(event):
        if event['phase']=='teacher_capture':
            scratch=list(tmp_path.glob('.moss-native-io-*'))
            assert len(scratch)==1 and list(scratch[0].glob('*.pt'))
            seen.append(True)
            if cancelled:raise RuntimeError('cancel-real-export')
    destination=tmp_path/'converted'
    if cancelled:
        with pytest.raises(RuntimeError,match='cancel-real-export'):
            export_checkpoint(source_path,destination,calibration_manifest=manifest,ridge=.01,progress=progress)
        assert not destination.exists()
    else:
        result,receipt=export_checkpoint(source_path,destination,calibration_manifest=manifest,ridge=.01,progress=progress)
        assert result.is_file() and receipt['calibration']['training_cases']==6
    assert seen and not list(tmp_path.glob('.moss-native-io-*'))
    assert hashlib.sha256(source_path.read_bytes()).hexdigest()==source_hash


@pytest.mark.parametrize('offset',[False,True])
def test_cropped_views_do_not_serialize_unused_backing_storage(tmp_path,offset):
    base=torch.arange(65536,dtype=torch.float32).requires_grad_()
    value=base.reshape(256,256)[2:4,3:7] if offset else base[:8]
    with NativeIOStorage(tmp_path) as storage:
        sequence=storage.sequence();sequence.append(dict(value=value))
        assert sum(path.stat().st_size for path in storage.root.glob('*.pt'))<8192
        actual=sequence[0]['value']
        torch.testing.assert_close(actual,value,rtol=0,atol=0)
        assert not actual.requires_grad and actual.untyped_storage().nbytes()==actual.numel()*actual.element_size()
