"""Actual Control decoder bundles, latest fallback and pre-mutation refusals."""
from copy import deepcopy
import hashlib
import json
import random
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from iris_3b_control_text_training_test import public_control_te,make,run,close
from core.models.iris_3b.control_bundle import bundle_path,validate_bundle
from core.training.base_trainer import _checkpoint_member_files


def source(tmp_path,monkeypatch,kind,ema):
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    mode='cpu_prefetch' if ema else 'onthefly_gpu'
    owner=make(root,tmp_path/'control/run',kind,mode)
    run(owner,data,4,mode,1,1)
    return root,data,owner


def snapshot(owner):
    return dict(control=deepcopy(owner.controlnet.state_dict()),decoder=deepcopy(owner.text_encoder.state_dict()),
                rng=torch.get_rng_state().clone(),python=random.getstate())


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('ema',[False,True])
def test_all_members_missing_or_tampered_fallback_and_explicit_refusal(tmp_path,monkeypatch,public_control_te,kind,ema):
    root,data,owner=source(tmp_path,monkeypatch,kind,ema)
    try:
        latest=owner.output_dir/'run_step_000004.safetensors';earlier=owner.output_dir/'run_step_000002.safetensors'
        receipt=bundle_path(latest)
        record=validate_bundle(latest,owner)
        assert record['step']==4 and record['ema']==ema
        assert receipt in _checkpoint_member_files(latest)
        assert receipt.stat().st_size<65536
        with torch.no_grad():
            next(owner.controlnet.parameters()).add_(.1);next(owner.text_encoder.parameters()).add_(.1)
        before=snapshot(owner)
        for path in [receipt]+[latest.parent/name for name in record['files']]:
            original=path.read_bytes()
            for missing in (True,False):
                if missing:path.unlink()
                else:path.write_bytes(original+b'broken')
                assert owner._find_latest_controlnet_checkpoint()==earlier
                owner.resume_from_checkpoint=str(latest)
                with pytest.raises(Exception):owner._resume_controlnet_weights()
                close(snapshot(owner),before)
                path.write_bytes(original)
        assert owner._find_latest_controlnet_checkpoint()==latest
        old=bundle_path(earlier);saved=old.read_bytes();old.unlink();receipt.unlink()
        with pytest.raises(ValueError,match='No complete compatible'):owner._find_latest_controlnet_checkpoint()
        old.write_bytes(saved)
        assert owner._find_latest_controlnet_checkpoint()==earlier
        owner.train_text_encoder=False
        owner.resume_from_checkpoint=str(latest)
        with pytest.raises(ValueError,match='complete bundle receipt'):owner._resume_controlnet_weights()
        with pytest.raises(ValueError,match='No complete compatible'):owner._find_latest_controlnet_checkpoint()
        owner.train_text_encoder=True
        # Weight-only initialization is still distinct from exact continuation.
        from core.training.iris_3b_control_trainer import Iris3BControlTrainer
        fresh=Iris3BControlTrainer(model_path=str(root),output_dir=str(tmp_path/'pretrained/run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,controlnet_pretrained_path=str(latest),
            train_config=dict(seed=17,train_text_encoder=False))
        try:assert not fresh.train_text_encoder and getattr(fresh.iris_3b_encoder,'_iris_decoder_checkpoint_identity',None)
        finally:fresh.cleanup()
    finally:owner.cleanup()


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_sidecar_semantics_rechecked_after_matching_digest_and_no_rng_changes(tmp_path,monkeypatch,public_control_te,kind):
    root,data,owner=source(tmp_path,monkeypatch,kind,True)
    try:
        latest=owner.output_dir/'run_step_000004.safetensors';earlier=owner.output_dir/'run_step_000002.safetensors'
        receipt=bundle_path(latest);original_receipt=receipt.read_bytes();record=json.loads(original_receipt)
        before=snapshot(owner)
        faults=['state_step','state_epoch','seed','cpu_rng','python_rng','rng_version','pending_gradients','optimizer_names','optimizer_nan','ema_counter','ema_nan','ema_dtype']
        for fault in faults:
            suffix='_state.json' if fault in faults[:7] else '_optimizer.pt' if fault.startswith('optimizer') else '_ema_state.pt'
            path=latest.with_name(latest.stem+suffix);original=path.read_bytes()
            if suffix.endswith('.json'):
                value=json.loads(original)
                if fault=='state_step':value['global_step']=3
                elif fault=='state_epoch':value['epoch']+=1
                elif fault=='seed':value['iris_control_condition_seed']=-1
                elif fault=='cpu_rng':value['iris_stochastic_rng_state']['cpu']=[]
                elif fault=='python_rng':value['iris_step_python_random_state']['state']=[1]
                elif fault=='pending_gradients':value['occurrence_gradients']={'file':'missing_gradients.pt'}
                else:value['iris_stochastic_rng_state']['version']=True
                path.write_text(json.dumps(value),encoding='utf-8')
            else:
                value=torch.load(path,map_location='cpu',weights_only=True)
                if fault=='optimizer_names':value['_sushi_param_names'][0][0]='transformer.not_owned'
                elif fault=='optimizer_nan':next(iter(value['state'].values()))['exp_avg'].fill_(float('nan'))
                elif fault=='ema_counter':value['step_counter']=True
                elif fault=='ema_nan':next(iter(value['shadow'].values())).fill_(float('nan'))
                else:
                    name=next(iter(value['shadow']));value['shadow'][name]=value['shadow'][name].double()
                torch.save(value,path)
            forged=deepcopy(record);forged['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            receipt.write_text(json.dumps(forged),encoding='utf-8')
            with pytest.raises(ValueError):validate_bundle(latest,owner)
            assert owner._find_latest_controlnet_checkpoint()==earlier
            owner.resume_from_checkpoint=str(latest)
            with pytest.raises(ValueError):owner._resume_controlnet_weights()
            close(snapshot(owner),before)
            path.write_bytes(original);receipt.write_bytes(original_receipt)
        validate_bundle(latest,owner)
        close(snapshot(owner),before)
        for key in ('train_text_encoder','use_ema'):
            value=getattr(owner,key);setattr(owner,key,not value)
            with pytest.raises(ValueError,match='selection disagrees'):validate_bundle(latest,owner)
            setattr(owner,key,value)
    finally:owner.cleanup()


def test_manifest_schema_refusals_and_failed_publication_has_no_receipt(tmp_path,monkeypatch,public_control_te):
    root,data,owner=source(tmp_path,monkeypatch,'lllite',False)
    try:
        path=owner.output_dir/'run_step_000004.safetensors';receipt=bundle_path(path)
        original=receipt.read_bytes();record=json.loads(original)
        legacy=deepcopy(record);legacy['schema_version']=1;legacy.pop('gradients');legacy.pop('repa')
        receipt.write_text(json.dumps(legacy),encoding='utf-8')
        assert validate_bundle(path,owner)['schema_version']==1
        receipt.write_bytes(original)
        for fault in ('version','members','traversal','digest','duplicate'):
            broken=deepcopy(record)
            if fault=='version':broken['schema_version']=True
            elif fault=='members':broken['files'].pop(path.name)
            elif fault=='traversal':broken['files']['../outside.pt']='0'*64
            elif fault=='digest':broken['files'][path.name]='g'*64
            raw=json.dumps(broken)
            if fault=='duplicate':raw=raw[:-1]+',"step":4}'
            receipt.write_text(raw,encoding='utf-8')
            with pytest.raises(ValueError):validate_bundle(path,owner)
            receipt.write_bytes(original)
        from core.models.iris_3b import control_bundle
        def fail(*args,**kwargs):raise OSError('Injected completion receipt failure')
        owner.save_checkpoint(4,record['epoch'])
        assert not receipt.exists()
        monkeypatch.setattr(control_bundle.os,'replace',fail)
        with pytest.raises(OSError,match='Injected'):owner._save_ema_checkpoint(4,record['epoch'])
        assert not receipt.exists() and path.is_file()
        assert owner._find_latest_controlnet_checkpoint().name=='run_step_000002.safetensors'
        assert not list(owner.output_dir.glob('.*control_bundle*.tmp'))
    finally:owner.cleanup()


@pytest.mark.parametrize('bad',['unknown','missing_decoder'])
def test_invalid_embedded_decoder_training_ownership_header(tmp_path,bad):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from iris_3b_control_text_artifacts_test import network
    from iris_3b_control_network_test import models
    from core.models.iris_3b.control_artifacts import save_control,inspect_control,TRAIN_TE_KEY
    model=models('native',True);path=tmp_path/'control.safetensors'
    save_control(network(model,'lllite'),model,path,step=2,epoch=0,training_text_encoder=False)
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        weights={key:handle.get_tensor(key) for key in handle.keys()};metadata=handle.metadata()
    metadata[TRAIN_TE_KEY]='unknown' if bad=='unknown' else 'true'
    save_file(weights,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='ownership declaration'):inspect_control(path)
