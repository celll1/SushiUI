"""Exercise real profile bindings and fail-closed synthetic receipt admission on CPU."""
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import random
import pickle
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from core.training import base_trainer as bt,prefill_images
import prefill_probe_support as support
from prefill_probe_support import BASELINE,PROFILES,PrefillProfiles
from run_prefill_gpu_batch import build_cases,ensure_idle,verify_physical_admission
from collect_prefill_gpu import collect,markdown
from freeze_prefill_metadata import freeze
from prefill_encode_parity_test import Codec

ROOT=Path(__file__).parents[2]


def arguments(tmp_path,profile='combined',**extra):
    values=dict(profile=profile,variant=None,case='subset',baseline=BASELINE,measurement='diagnostic',
        output=tmp_path/'new-output',evidence=tmp_path,execute=False,save_final=False,compare_final=None)
    values.update(extra);return SimpleNamespace(**values)


def evidence(tmp_path):
    for name in ('initial-private.json','general-fixture-private.json','metadata-sources.json'):
        (tmp_path/name).write_text('{}',encoding='utf-8')


@pytest.mark.parametrize('profile',PROFILES)
def test_actual_encode_profile_pixels_rng_and_patch_restoration(tmp_path,monkeypatch,profile):
    evidence(tmp_path);args=arguments(tmp_path,profile)
    original=(bt.BaseTrainer.train,bt.BaseTrainer.encode_image,bt.prepared_input_key_allowed,prefill_images.file_prefill_eligible)
    calls=[];stage=bt.stage_vae_input
    def staged(*a,**kw):calls.append(kw['cache_key']);return stage(*a,**kw)
    monkeypatch.setattr(bt,'stage_vae_input',staged)
    pixels=Image.fromarray((np.arange(64*48*3).reshape(48,64,3)%251).astype(np.uint8))
    values=[]
    with PrefillProfiles() as profiles:
        profiles.validate(args,ROOT);receipt={};profiles.bind(args,ROOT,bt,receipt,torch)
        from core.training.concept_plan_cache import _suppressed
        assert _suppressed.get() and receipt['planning_cache_suppressed']
        assert receipt['baseline_binding']['ref']==BASELINE
        if profile=='baseline':
            method=inspect.unwrap(bt.BaseTrainer.encode_caption)
            assert inspect.unwrap(method.__globals__['reuse_vae_posterior']).__module__.endswith('_prefill_probe_baseline_reuse')
        reference,_=support.baseline_methods(ROOT,BASELINE,bt)
        for function in (reference['encode_image'],bt.BaseTrainer.encode_image):
            owner=SimpleNamespace(vae=Codec(),vae_dtype=torch.float32,training_dtype=torch.float32,device='cpu',
                is_minit2i=False,is_sensenova=False,is_iris_3b=False,is_qwen_image_21=False,is_ming_image_01=False,
                is_moss_image=False,log_prefix='[synthetic]',repa_enable=True,repa_target_source='pixel',_latent_encoding_mode='swap_onthefly')
            owner.arch=SimpleNamespace(name='anima',vae_encode=lambda self,data,**kw:self.vae.encode(data).latent_dist.sample())
            random.seed(185);torch.manual_seed(185)
            result=function(owner,pixels,target_width=32,target_height=32,bucket_strategy='random_crop')
            values.append((result,torch.get_rng_state(),random.getstate(),owner._last_bucketed_image.tobytes()))
        enabled=prefill_images.file_prefill_eligible(SimpleNamespace(),[({'image_path':'synthetic.png'},None)])
        assert enabled==(profile in ('baseline','decode','combined'))
        assert calls==([] if profile=='baseline' else [profile in ('key','combined')])
        assert receipt['profile_flags']['host_key']==(profile in ('key','combined'))
    assert not _suppressed.get()
    assert (bt.BaseTrainer.train,bt.BaseTrainer.encode_image,bt.prepared_input_key_allowed,prefill_images.file_prefill_eligible)==original
    for first,second in zip(values[0],values[1]):
        if isinstance(first,torch.Tensor):assert torch.equal(first,second)
        else:assert first==second
    pixels.close();assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',PROFILES)
def test_profile_restores_on_failure(tmp_path,profile):
    evidence(tmp_path);old=bt.BaseTrainer.encode_image;args=arguments(tmp_path,profile)
    with pytest.raises(KeyboardInterrupt):
        with PrefillProfiles() as profiles:
            profiles.validate(args,ROOT);profiles.bind(args,ROOT,bt,{},torch);raise KeyboardInterrupt()
    assert bt.BaseTrainer.encode_image is old


@pytest.mark.parametrize('extra',[
    dict(variant='baseline'),dict(baseline='HEAD'),dict(case='full_metadata'),
    dict(measurement='quiet',save_final=True),dict(measurement='quiet',compare_final=Path('old'))])
def test_invalid_profile_refuses_before_io(tmp_path,extra):
    with pytest.raises(ValueError):PrefillProfiles().validate(arguments(tmp_path,**extra),ROOT)
    assert not (tmp_path/'new-output').exists()


def test_changed_baseline_dependency_is_refused(monkeypatch):
    committed=support.committed
    def changed(root,ref,path):return committed(root,ref,path)+(b'\n# changed' if path.endswith('/optimizer_residency.py') else b'')
    monkeypatch.setattr(support,'committed',changed)
    with pytest.raises(ValueError,match='dependency changed'):support.baseline_methods(ROOT,BASELINE,bt)


def test_host_sampler_is_bounded_and_closes():
    sampler=support.HostMemorySampler(reader=lambda:1234,interval=.001);sampler.start();result=sampler.close()
    assert result['peak_rss_bytes']==1234 and result['samples']>=2 and not sampler.thread.is_alive()


def test_processed_input_observation_preserves_encoder_and_instance_attributes():
    class Arch:
        def vae_encode(self,owner,pixels,**kwargs):return pixels+1
    arch=Arch();owner=SimpleNamespace(arch=arch,_last_micro_cond=(1,2),_last_source_region=None)
    original=dict(vars(arch));pixels=torch.ones(1,3,4,4)
    with PrefillProfiles() as profiles:
        profiles.observe_owner(owner,lambda function:function(),lambda value:hashlib.sha256(value[0].numpy().tobytes()).hexdigest())
        assert torch.equal(arch.vae_encode(owner,pixels),pixels+1)
        assert owner._prefill_processed_input_hash==hashlib.sha256(pixels.numpy().tobytes()).hexdigest()
    assert vars(arch)==original


def test_sampler_failure_still_restores_patches():
    owner=SimpleNamespace(value=1)
    with pytest.raises(RuntimeError,match='sampler failure'):
        with PrefillProfiles() as profiles:
            profiles.patch(owner,'value',2)
            def fail():raise RuntimeError('sampler failure')
            profiles.sampler=SimpleNamespace(close=fail)
    assert owner.value==1


@pytest.mark.parametrize('execute',[False,True])
def test_batch_commands_are_finite_and_quiet_order_alternates(tmp_path,execute):
    cases=build_cases(ROOT,ROOT,tmp_path/'evidence',tmp_path/'output',execute=execute)
    assert len(cases)==13 and [case['profile'] for case in cases[:5]]==list(PROFILES)
    assert [case['profile'] for case in cases[5:11]]==['baseline','combined','combined','baseline','baseline','combined']
    assert all(('--execute' in case['command'])==execute for case in cases)
    assert all('--save-final' not in case['command'] and '--compare-final' not in case['command'] for case in cases[5:])
    assert not any('start' in argument or 'stop' in argument or 'restart' in argument for case in cases for argument in case['command'] if argument.startswith('--'))


def test_active_run_refuses_before_reading_protected_files(tmp_path):
    with pytest.raises(RuntimeError,match='Training is active'):
        verify_physical_admission(tmp_path,tmp_path,tmp_path/'output',get=lambda path:dict(is_running=True))


def test_physical_admission_yaml_source_inventory_and_step(tmp_path):
    (tmp_path/'local').mkdir();output=tmp_path/'output';params=dict(multiscale_optimizer_epsilon=1e-10)
    source=tmp_path/'protected.safetensors';source.write_bytes(b'synthetic')
    (tmp_path/'production-config-original.yaml').write_bytes(b'synthetic-yaml')
    protected=dict(step=42,params=params,sample={},config_sha256=hashlib.sha256(b'synthetic-yaml').hexdigest(),
        files=[dict(path=str(source),sha256=hashlib.sha256(b'synthetic').hexdigest())])
    (tmp_path/'production-protected.json').write_text(json.dumps(protected))
    metadata=tmp_path/'frozen.pkl';metadata.write_bytes(b'metadata')
    (tmp_path/'metadata-sources.json').write_text(json.dumps(dict(subset_only=True,records=[dict(path=str(metadata),sha256=hashlib.sha256(b'metadata').hexdigest())])))
    (tmp_path/'local/probe_inventory.json').write_text(json.dumps(dict(entries={'synthetic':dict(path=str(output),state='protected')})))
    responses={'training/active':dict(is_running=False),'generation/status':dict(status='idle'),
        'training/runs/185/status':dict(current_step=42),'training/runs/185/params':params,'training/runs/185/sample-config':dict(config={})}
    verify_physical_admission(tmp_path,tmp_path,output,get=responses.__getitem__)
    responses['training/runs/185/status']['current_step']=43
    with pytest.raises(ValueError,match='step is stale'):verify_physical_admission(tmp_path,tmp_path,output,get=responses.__getitem__)
    responses['training/runs/185/status']['current_step']=42;source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='source SHA changed'):verify_physical_admission(tmp_path,tmp_path,output,get=responses.__getitem__)


def fixture():
    batch=dict(complete=True,execute=True,lifecycle_posts=0,baseline=BASELINE,cases=[]);receipts={};logs={}
    for label,profile,measurement in [(f'diagnostic-{name}',name,'diagnostic') for name in PROFILES]+[
            (f'quiet-{i}-{name}',name,'quiet') for i in range(3) for name in (('baseline','combined') if i%2==0 else ('combined','baseline'))]+[('micro','micro','diagnostic'),('ownership','ownership','diagnostic')]:
        batch['cases'].append(dict(label=label,profile=profile,measurement=measurement,state='passed',exit_code=0,
            driver_samples=[dict(memory_mib=1234)]))
        logs[label]='Named optimizer state load OK: 942 tensor(s) restored, 0 start fresh\nMultiscale CNN epsilon=1e-10: 194 FP32 tensors'
        row=dict(complete=True,execute=True)
        if label in ('micro','ownership'):
            row.update(allocated_after=0,reserved_after=0,cases=[dict(exact=True,state_exact=True,next_update_finite=True)]*(5 if label=='micro' else 6))
        else:
            row.update(profile=profile,measurement=measurement,planning_cache_suppressed=True,baseline_binding=dict(ref=BASELINE,
                methods={name:'a'*64 for name in support.METHODS},encoder_reuse_sha256='b'*64),source_step=42,
                profile_flags=dict(baseline=profile=='baseline',decode=profile in ('decode','combined'),host_key=profile in ('key','combined'),workload=profile!='baseline'),
                runtime_source_sha256=dict(source='abc'),evidence_identity=dict(protected='123'),
                optimizer_restored=942,constructor_admission=dict(epsilon=1e-10),updates=[dict(loss=.1)]*2,
                peak_vram_allocated=1000,peak_vram_reserved=2000,host_memory=dict(peak_rss_bytes=3000),
                first_update_elapsed_s=10. if profile=='baseline' else 8.,detailed_payload_checks=measurement=='diagnostic',
                initial_weights_hash='weights' if measurement=='diagnostic' else None,initial_optimizer_hash='moments',
                input_hashes=['input1','input2'],encodings=[dict(method='encode_image',output_hash='pixels',rng_before='rng1',rng_after='rng2')],
                image_admission=[dict(rating='general',image_sha256='synthetic')],
                final_weights_hash='final',moment_parking=[dict(devices_exact=True,values_checked=True,values_exact=True)],
                numeric_comparison=dict(max_abs=0.,rms=0.),optimizer_floating_storage_comparison=dict(max_abs=0.,rms=0.),
                optimizer_numeric_comparison=dict(max_abs=255.,rms=8.,param_groups_exact=True,steps_exact=True),
                cuda_stream_spans_s=dict(initial_encoder_prefill=3.),
                startup_events=[dict(phase='initial_encoder_prefill',event='end',outcome='completed',wall_s=5. if profile=='baseline' else 4.)])
            row['encodings'][0]['preprocessing_hash']='synthetic-geometry'
            if profile!='baseline':row['startup_events'].append(dict(phase='latent_swap_prefill',event='workload',workload=dict(counts=dict(
                image_requests=2,decode_submitted=2 if profile in ('decode','combined') else 0,
                vae_host_fingerprints=2 if profile in ('key','combined') else 0))))
        receipts[label]=row
    return batch,receipts,logs


def test_collector_keeps_diagnostic_and_quiet_results_separate():
    batch,receipts,logs=fixture();receipts['diagnostic-combined']['startup_events'][0]['wall_s']=999.
    result=collect(batch,receipts,logs)
    assert result['accepted'] and result['reduction_percent']['prefill_s']==pytest.approx(20.)
    assert result['diagnostic']['combined']['prefill_s']==999.
    assert result['numerical']['combined']['raw_optimizer_storage']['max_abs']==255.
    assert 'not used for speed adoption' in markdown(result)


def deterministic_fixture():
    _,receipts,_=fixture();reference=receipts['diagnostic-baseline']
    reference['final_weights_hash']='a'*64;reference['final_optimizer_hash']='b'*64
    rows={name:deepcopy(reference) for name in ('baseline','telemetry','restored')}
    rows['telemetry']['profile']='telemetry';rows['restored'].update(profile='combined',planning_policy='restored',
        planning_cache_events=[dict(kind=kind,status='hit') for kind in ('counts','epoch')])
    for row in rows.values():
        row['determinism_diagnostic']=dict(torch_algorithms=True,cudnn=True,flash_backward=True,
            not_speed_evidence=True,production_defaults_changed=False)
        row['optimizer_numeric_comparison']['max_abs']=0.
    return rows,reference


@pytest.mark.parametrize('damage',['missing','dry','flags','profile','warm','source','input','loss','encoding','weights','optimizer','numeric'])
def test_deterministic_controls_require_real_matching_kernel_and_payload_evidence(damage):
    from collect_prefill_gpu import deterministic_equivalence
    controls,reference=deterministic_fixture();row=controls['restored']
    if damage=='missing':controls.pop('telemetry')
    elif damage=='dry':row['execute']=False
    elif damage=='flags':row['determinism_diagnostic']['flash_backward']=False
    elif damage=='profile':row['profile']='baseline'
    elif damage=='warm':row['planning_cache_events']=[]
    elif damage=='source':row['runtime_source_sha256']['source']='changed'
    elif damage=='input':row['input_hashes'][0]='changed'
    elif damage=='loss':row['updates'][0]['loss']=.2
    elif damage=='encoding':row['encodings'][0]['rng_after']='changed'
    elif damage=='weights':row['final_weights_hash']='c'*64
    elif damage=='optimizer':row['final_optimizer_hash']='c'*64
    elif damage=='numeric':row['numeric_comparison']['max_abs']=1e-9
    with pytest.raises(ValueError):deterministic_equivalence(controls,reference)


def test_exact_deterministic_control_reports_failed_max_guard_and_keeps_rms_bound():
    from collect_prefill_gpu import deterministic_equivalence,numeric_gate
    controls,reference=deterministic_fixture();proof=deterministic_equivalence(controls,reference)
    old=dict(max_abs=7.2e-8,rms=6e-11)
    observed=dict(max_abs=1.8e-7,rms=6.3e-11,elements=2140724399)
    with pytest.raises(ValueError):numeric_gate(observed,old)
    result=numeric_gate(observed,old,equivalence=proof)
    assert not result['independent_bound_passed'] and result['limits']['max_abs']==1.44e-7
    assert result['acceptance']=='deterministic_exact_control_and_strict_rms'
    for damaged in (dict(observed,rms=2e-9),dict(observed,rms=0)):
        with pytest.raises(ValueError):numeric_gate(damaged,old,equivalence=proof)


@pytest.mark.parametrize('failure',['dry','missing','duplicate','source','state','encoding','rng','loss','nan','numeric','unchecked','quiet','no-calibration','log','epsilon','memory','flags','order','binding','actual-use','admission','planning-cache'])
def test_collector_rejects_unproved_acceptance(failure):
    batch,receipts,logs=fixture();new=receipts['diagnostic-combined']
    if failure=='dry':batch['execute']=False
    elif failure=='missing':batch['cases'].pop()
    elif failure=='duplicate':batch['cases'].append(deepcopy(batch['cases'][0]))
    elif failure=='source':new['runtime_source_sha256']['source']='other'
    elif failure=='state':new['optimizer_restored']=941
    elif failure=='encoding':new['encodings'][0]['output_hash']='other'
    elif failure=='rng':new['encodings'][0]['rng_after']='other'
    elif failure=='loss':new['updates'][0]['loss']=.2
    elif failure=='nan':new['first_update_elapsed_s']=float('nan')
    elif failure=='numeric':new['numeric_comparison']['max_abs']=1.
    elif failure=='unchecked':new['moment_parking'][0]['values_checked']=False
    elif failure=='quiet':receipts['quiet-0-baseline']['detailed_payload_checks']=True
    elif failure=='no-calibration':new['final_weights_hash']='different'
    elif failure=='log':logs['diagnostic-combined']=''
    elif failure=='epsilon':new['constructor_admission']['epsilon']=1e-8
    elif failure=='memory':receipts['micro']['reserved_after']=1
    elif failure=='flags':new['profile_flags']['host_key']=False
    elif failure=='order':batch['cases'][7:9]=reversed(batch['cases'][7:9])
    elif failure=='binding':
        for receipt in receipts.values():
            if 'baseline_binding' in receipt:receipt['baseline_binding']['methods']={}
    elif failure=='actual-use':new['startup_events'][1]['workload']['counts']['vae_host_fingerprints']=0
    elif failure=='admission':new['image_admission'][0]['rating']='sensitive'
    elif failure=='planning-cache':new.pop('planning_cache_suppressed')
    with pytest.raises(ValueError):collect(batch,receipts,logs)


def test_calibration_bounds_and_floating_optimizer_storage():
    batch,receipts,logs=fixture();new=receipts['diagnostic-combined'];new['final_weights_hash']='new'
    row=deepcopy(batch['cases'][0]);row['label']='calibration-baseline';batch['cases'].append(row)
    old=deepcopy(receipts['diagnostic-baseline']);receipts[row['label']]=old;logs[row['label']]=logs['diagnostic-baseline']
    old['numeric_comparison']['max_abs']=2e-7;new['numeric_comparison']['max_abs']=3e-7
    old['optimizer_floating_storage_comparison']['rms']=2e-9;new['optimizer_floating_storage_comparison']['rms']=3e-9
    assert collect(batch,receipts,logs)['accepted']
    new['optimizer_floating_storage_comparison']['rms']=9e-9
    with pytest.raises(ValueError,match='old/old bounds'):collect(batch,receipts,logs)


@pytest.mark.parametrize('failure',[None,'changed','unsafe','missing'])
def test_scalar_metadata_freeze_never_reads_images(tmp_path,failure):
    source=tmp_path/'source.pkl';image=tmp_path/'unopened.png'
    raw=pickle.dumps(Path('unsafe') if failure=='unsafe' else dict(items=[dict(image_path=str(image),caption='synthetic')]))
    source.write_bytes(raw)
    manifest=dict(records=[dict(dataset_id=1,path=str(source),sha256=hashlib.sha256(raw).hexdigest())])
    if failure=='changed':manifest['records'][0]['sha256']='wrong'
    fixture=dict(records=[dict(image_path=str(tmp_path/'missing.png' if failure=='missing' else image))])
    if failure:
        with pytest.raises(ValueError):freeze(manifest,fixture,tmp_path/'snapshot')
    else:
        result=freeze(manifest,fixture,tmp_path/'snapshot')
        assert result['image_reads']==0 and result['records'][0]['items']==1 and not image.exists()


def test_explicit_metadata_refresh_is_recorded(tmp_path):
    source=tmp_path/'source.pkl';image=tmp_path/'unopened.png';source.write_bytes(pickle.dumps(dict(items=[dict(image_path=str(image))])))
    manifest=dict(records=[dict(dataset_id=1,path=str(source),sha256='old')])
    result=freeze(manifest,dict(records=[dict(image_path=str(image))]),tmp_path/'snapshot',refresh=True)
    assert result['records'][0]['source_refreshed'] and result['records'][0]['previous_source_sha256']=='old'
