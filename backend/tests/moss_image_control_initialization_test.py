"""Converted Control starts a new optimizer and later resumes without its seed."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import torch
from safetensors import safe_open

from core.training.controlnet_trainer import ControlNetTrainer
from core.models.moss_image.control_initialization import KEY,ATTR,read
from core.models.moss_image.decoder_rebind import export_checkpoint
from core.models.moss_image.decoder_adapter_rebind import export_adapter
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.vae_alignment import codec_contract
from core.models.moss_image.relora import file_digest
from moss_image_decoder_rebind_test import source,trained
from moss_image_control_training_test import dataset,train


def make_seed(root,*,layout='native',text=False,global_summary=False,packed=False,outpaint=False):
    if layout=='native':checkpoint,_=source(root,packed=packed)
    elif layout=='legacy':
        from moss_image_native_io_api_test import legacy
        checkpoint=legacy(root)
    elif layout in ('target','plain'):
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        checkpoint,_=target_checkpoint(root,2,'preserve_nd','hybrid',False,True,updates=1)
        if layout=='plain':
            from core.models.moss_image.native_io_conversion import export_checkpoint as convert
            checkpoint,_=convert(checkpoint,root/'plain')
    else:
        from moss_image_clean_io_parent_spatial_checkpoint_test import converted
        _,checkpoint,_=converted(root,2,'hybrid')
    options=dict(seed=17,train_adapter=False,lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if global_summary:
        from moss_image_partition_global_test import OPTIONS
        options.update(OPTIONS)
    if outpaint:options.update(conditioning_mode='outpaint')
    old=owner(checkpoint,root/'old',text=text,options=options,outpaint=outpaint)
    data=dataset(root)
    resolution=128 if layout in ('target','plain','clean') else 32
    train(old,data,total_steps=3,base_resolutions=[resolution],text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    artifact=next(old.output_dir.glob('*lllite_step_000003.safetensors'))
    vae,_=trained(root/'decoder',checkpoint)
    target,_=export_checkpoint(checkpoint,vae,root/'target')
    path,report=export_adapter(checkpoint,target,artifact,root/'converted')
    assert any(int(value['step'])==3 for value in old.optimizer.state_dict()['state'].values() if 'step' in value)
    return dict(path=path,target=target,base=checkpoint,source=artifact,sha256=file_digest(path),report=report,options=options,
        data=data,resolution=resolution,outpaint=outpaint)


def owner(model,folder,*,path=None,text=False,resume='latest',options=None,outpaint=False,rank=2):
    config=dict(seed=99,train_adapter=False,lora_rank=2,lora_alpha=2,lora_dtype='fp32',gradient_checkpointing=True,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    config.update(options or {})
    return ControlNetTrainer(model_path=str(model),output_dir=str(folder),device='cpu',controlnet_type='lllite',
        lllite_rank=rank,lllite_conditioning_channels=4,controlnet_pretrained_path=None if path is None else str(path),
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=text,
        conditioning_mode='outpaint' if outpaint else 'preprocessor',resume_from_checkpoint=resume,train_config=config)


def config(seed,algorithm='adamw'):
    return dict(seed['options'],seed=99,optimizer=algorithm)


@pytest.mark.parametrize('text_mode',['none','frozen','trainable'])
@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_fresh_weights_start_new_counters_and_preserve_lineage(tmp_path,text_mode,algorithm):
    seed=make_seed(tmp_path,text=text_mode!='none')
    fresh=owner(seed['target'],tmp_path/'new',path=seed['path'],text=text_mode=='trainable',options=config(seed,algorithm))
    assert not fresh._loaded_checkpoint_path and fresh._controlnet_resume_path is None
    expected=MossImageControl.load(seed['path'],fresh.transformer.config,codec_geometry=codec_contract(fresh.transformer))
    for key,value in expected.state_dict().items():assert torch.equal(value,fresh.controlnet.state_dict()[key]),key
    receipt=getattr(fresh.adapter,ATTR)
    assert receipt['source_sha256']==seed['sha256'] and receipt['source_step']==3 and receipt['mode']=='weights-only'
    assert receipt['decoder_rebind']['target_codec_hash']==seed['report']['pair_proof']['target_codec_hash']
    assert not any(parameter.grad is not None for parameter in fresh.controlnet.parameters())
    before=deepcopy(fresh.controlnet.state_dict())
    train(fresh,seed['data'],total_steps=2,optimizer_type=algorithm,base_resolutions=[seed['resolution']],
        text_encoding_mode='onthefly_gpu' if text_mode=='trainable' else 'swap_onthefly')
    assert fresh._optimizer_update_step==2 and fresh.optimizer.state
    assert type(fresh.optimizer).__name__==('Adafactor' if algorithm=='adafactor' else 'AdamW')
    assert file_digest(seed['path'])==seed['sha256']
    assert all(int(value['step'])==2 for value in fresh.optimizer.state_dict()['state'].values() if 'step' in value)
    assert any(not torch.equal(value,fresh.controlnet.state_dict()[key]) for key,value in before.items())
    saved=next(fresh.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert metadata['step']=='2' and read(metadata)==receipt
    assert 'moss_decoder_adapter_rebind' not in metadata
    assert metadata['moss_training_base_sha256']==fresh.adapter.base_digest
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('text_mode',['none','frozen','trainable'])
@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_pending_ema_continuation_never_rereads_removed_initialization_seed(tmp_path,text_mode,algorithm):
    seed=make_seed(tmp_path,text=text_mode!='none')
    options=dict(config(seed,algorithm),use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=owner(seed['target'],tmp_path/'baseline'/'run',path=seed['path'],text=text_mode=='trainable',options=options)
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[seed['resolution']],optimizer_type=algorithm,
        text_encoding_mode='onthefly_gpu' if text_mode=='trainable' else 'swap_onthefly')
    train(baseline,seed['data'],**recipe)
    assert baseline.use_ema and baseline.ema_shadow
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for pattern in ('run_step_000002*','run_lllite_step_000002*'):
        for file in baseline.output_dir.glob(pattern):shutil.copy2(file,destination/file.name)
    receipt=getattr(baseline.adapter,ATTR);seed['path'].unlink();seed['source'].unlink()
    resumed=owner(seed['target'],destination,path=seed['path'],text=text_mode=='trainable',options=options)
    assert getattr(resumed.adapter,ATTR)==receipt
    train(resumed,seed['data'],'latest',**recipe)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==2
    for a,b in ((baseline.controlnet,resumed.controlnet),(baseline.text_encoder,resumed.text_encoder)):
        for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],rtol=1e-6,atol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for key,values in expected.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[key][name],rtol=1e-6,atol=1e-6)
            else:assert value==actual[key][name]

    assert resumed.use_ema and resumed._ema_step_counter==baseline._ema_step_counter==2
    assert resumed.ema_shadow.keys()==baseline.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize('layout',['legacy','target','plain','clean'])
def test_spatial_parent_and_clean_control_initialize_and_update(tmp_path,layout):
    seed=make_seed(tmp_path,layout=layout)
    fresh=owner(seed['target'],tmp_path/'new',path=seed['path'],options=config(seed))
    before=deepcopy(fresh.transformer.state_dict())
    train(fresh,seed['data'],total_steps=2,base_resolutions=[seed['resolution']])
    assert fresh._optimizer_update_step==2 and getattr(fresh.adapter,ATTR)['source_step']==3
    assert all(torch.equal(value,fresh.transformer.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('kind',['global','outpaint','convrot'])
def test_global_outpaint_and_packed_control_fresh_run(tmp_path,kind):
    seed=make_seed(tmp_path,global_summary=kind=='global',outpaint=kind=='outpaint',packed=kind=='convrot')
    fresh=owner(seed['target'],tmp_path/'new',path=seed['path'],options=config(seed),outpaint=seed['outpaint'])
    initial=deepcopy(fresh.controlnet.state_dict())
    train(fresh,seed['data'],total_steps=2,base_resolutions=[seed['resolution']])
    assert any(not torch.equal(value,fresh.controlnet.state_dict()[key]) for key,value in initial.items())
    assert fresh._optimizer_update_step==2
    saved=next(fresh.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:assert read(handle.metadata())==getattr(fresh.adapter,ATTR)


@pytest.mark.parametrize('change',['rank','input_mode','codec','mode','receipt','proof_identity','corrupt_resume','source_mutation'])
def test_incompatible_or_corrupted_initialization_is_refused(tmp_path,monkeypatch,change):
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    from moss_image_decoder_rebind_test import tensors
    seed=make_seed(tmp_path)
    if change in ('rank','input_mode'):
        with pytest.raises(ValueError,match='rank/input mode'):
            owner(seed['target'],tmp_path/'bad',path=seed['path'],options=config(seed),rank=3 if change=='rank' else 2,outpaint=change=='input_mode')
        return
    if change=='codec':
        with pytest.raises(ValueError):owner(seed['base'],tmp_path/'bad',path=seed['path'],options=config(seed))
        return
    if change in ('mode','receipt','proof_identity'):
        from core.models.moss_image.decoder_adapter_rebind import KEY as REBIND
        metadata=read_metadata(str(seed['path']))
        if change=='mode':metadata[KEY]=json.dumps(dict(format='wrong',mode='resume'))
        else:
            record=json.loads(metadata[REBIND])
            record['pair_proof']['target_latent_hash' if change=='proof_identity' else 'target_codec_hash']='0'*16 if change=='proof_identity' else 'bad'
            metadata[REBIND]=json.dumps(record)
        save_file(tensors(seed['path']),str(seed['path']),metadata=metadata)
        with pytest.raises(ValueError,match='initialization'):owner(seed['target'],tmp_path/'bad',path=seed['path'],options=config(seed))
    elif change=='corrupt_resume':
        fresh=owner(seed['target'],tmp_path/'new',path=seed['path'],options=config(seed))
        train(fresh,seed['data'],total_steps=1)
        file=next(fresh.output_dir.glob('*lllite_step_000001.safetensors'));metadata=read_metadata(str(file))
        record=json.loads(metadata[KEY]);record['mode']='resume';metadata[KEY]=json.dumps(record)
        save_file(tensors(file),str(file),metadata=metadata)
        with pytest.raises(ValueError,match='initialization'):owner(seed['target'],fresh.output_dir,path=seed['path'],options=config(seed))
    else:
        import os
        import core.models.moss_image.control_initialization as module
        actual=module.prepare
        def changed(metadata,path,**kwargs):
            result=actual(metadata,path,**kwargs);stamp=Path(path).stat();os.utime(path,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000));return result
        monkeypatch.setattr(module,'prepare',changed)
        with pytest.raises(ValueError,match='changed during load'):owner(seed['target'],tmp_path/'bad',path=seed['path'],options=config(seed))


def test_self_contained_lineage_survives_another_fresh_initialization(tmp_path):
    seed=make_seed(tmp_path)
    fresh=owner(seed['target'],tmp_path/'new',path=seed['path'],options=config(seed))
    train(fresh,seed['data'],total_steps=1)
    file=next(fresh.output_dir.glob('*lllite_step_000001.safetensors'))
    original=getattr(fresh.adapter,ATTR);seed['path'].unlink()
    next_run=owner(seed['target'],tmp_path/'again',path=file,options=config(seed))
    record=getattr(next_run.adapter,ATTR)
    assert record['source_step']==1 and record['parent_source_sha256']==original['source_sha256']
    assert record['decoder_rebind']==original['decoder_rebind'] and record['source_sha256']==file_digest(file)
    assert not next_run._loaded_checkpoint_path


def test_legacy_control_resume_has_no_fabricated_initialization_receipt(tmp_path):
    seed=make_seed(tmp_path)
    resumed=owner(seed['base'],seed['source'].parent,path=tmp_path/'missing',options=seed['options'])
    assert getattr(resumed.adapter,ATTR) is None and resumed._loaded_checkpoint_path==str(seed['source'])


@pytest.mark.parametrize('text',['frozen','trainable'])
def test_public_create_edit_yaml_enters_actual_fresh_control_training(tmp_path,monkeypatch,text):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    seed=make_seed(tmp_path,text=True)
    extra=dict(controlnet_pretrained_path=str(seed['path']),lllite_rank=2,lllite_conditioning_channels=4,
        train_text_encoder=text=='trainable',train_adapter=False)
    if text=='trainable':extra.update(lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    process,options=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'controlnet',
        model_path_override=str(seed['target']),return_config=True,extra_training_options=extra)
    control=process['network']['controlnet']
    assert control['pretrained_path']==str(seed['path'])
    fresh=owner(seed['target'],tmp_path/'public',path=control['pretrained_path'],text=text=='trainable',options=options)
    assert not fresh._loaded_checkpoint_path
    train(fresh,seed['data'],total_steps=1,text_encoding_mode='onthefly_gpu' if text=='trainable' else 'swap_onthefly')
    assert fresh._optimizer_update_step==1 and getattr(fresh.adapter,ATTR)['source_step']==3



def test_renaming_a_converted_seed_cannot_import_old_resume_state(tmp_path):
    seed=make_seed(tmp_path)
    destination=tmp_path/'attempt'/'run';destination.mkdir(parents=True)
    shutil.copy2(seed['path'],destination/'run_lllite_step_000003.safetensors')
    copied=[]
    for file in seed['source'].parent.glob('old_step_000003*'):
        target=destination/file.name.replace('old_','run_',1);shutil.copy2(file,target);copied.append(target)
    assert any(file.name.endswith('_state.json') for file in copied)
    assert any('optimizer' in file.name for file in copied)
    with pytest.raises(ValueError,match='weights-only initialization'):
        owner(seed['target'],destination,options=config(seed))
