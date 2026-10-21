"""Decoder-only transfer preserves learned deltas and exact frozen refiner weights."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from moss_offline_job_test_support import isolated_moss_jobs
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import native_config,model_topology_metadata,restore_topology
from core.models.moss_image import frozen_refiner as policy
from core.models.moss_image.decoder_rebind import export_checkpoint
from core.models.moss_image.decoder_adapter_rebind import export_adapter
from moss_image_decoder_rebind_test import source as original_source,trained,tensors
from moss_image_decoder_adapter_rebind_test import lora,controlled,_latent

pytestmark=pytest.mark.usefixtures('isolated_moss_jobs')


def source(root,profile='native',sharded=False):
    from core.models.components.local_refiner import metadata_for
    checkpoint,parts=original_source(root,refiner='resized' if profile=='resized' else True)
    model=load_transformer(checkpoint,dtype=torch.float32)
    if profile=='parent_hybrid':
        from moss_image_parent_grid_test import parent_spec
        from core.rewiring.hybrid_spec import default_hybrid_spec
        from moss_image_local_refiner_grid_test import equip
        codec=model._moss_refiner_codec
        del model.latent_detail_refiner
        model.layers.extend(deepcopy(model.layers));model.register_to_config(num_layers=len(model.layers))
        restore_topology(model,default_hybrid_spec(parent_spec(model),{'main':model.config.dim}))
        equip(model,codec)
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.03)
    with torch.no_grad():model.latent_detail_refiner.out.weight.normal_(std=.03)
    from core.models.common.single_file_format import read_metadata
    metadata=read_metadata(str(checkpoint));metadata.update(metadata_for(model),moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    state={key:value for key,value in tensors(checkpoint).items() if key.startswith('vae.')}
    state.update(model.state_dict())
    from core.models.common.quantized_export import ShardWriter
    writer=ShardWriter(str(root/'bound.safetensors'),metadata,65536 if sharded else 2**30)
    for key,value in state.items():writer.add(key,value.contiguous())
    result=__import__('pathlib').Path(writer.close())
    result.with_name(result.name+'.components.json').write_text(checkpoint.with_name(checkpoint.name+'.components.json').read_text(),encoding='utf-8')
    return result,parts


def adapter(root,checkpoint,kind):
    path=controlled(root,checkpoint,'outpaint' if kind=='outpaint' else 'preprocessor') if kind in ('control','outpaint') else lora(root,checkpoint,'lora' if kind=='dora' else kind,kind=='dora')
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    metadata[policy.KEY]=json.dumps(policy.declaration(load_transformer(checkpoint,dtype=torch.float32)),sort_keys=True)
    save_file(tensors(path),str(path),metadata=metadata)
    return path


def output(checkpoint,path,x,text,time,kind):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.control_global import bind
    from core.models.moss_image.vae_alignment import codec_contract,latent_geometry
    model=load_transformer(checkpoint,dtype=torch.float32).eval();session=None
    with torch.no_grad():
        if kind in ('control','outpaint'):
            control=MossImageControl.load(path,model.config,codec_geometry=codec_contract(model),topology=getattr(model,'_residual_unet_spec',None));bind(control,model)
            stride=latent_geometry(model)[1];pixels=torch.linspace(0,1,control.input_channels*x.shape[-2]*x.shape[-1]*stride**2).reshape(1,control.input_channels,x.shape[-2]*stride,x.shape[-1]*stride)
        else:
            session=make_session(lambda value:value,lambda *a:None,base_latent=lambda:_latent(checkpoint))
            load_session(session,[dict(path=str(path))],model,component(model))
        try:return model(x,time,text,**(dict(control=control,control_images=pixels) if kind in ('control','outpaint') else {})).sample.clone()
        finally:
            if session is not None:session.release()


@pytest.mark.parametrize('kind',['lora','loha','lokr','dora','control','outpaint'])
@pytest.mark.parametrize('profile',['native','parent_hybrid','resized'])
def test_bound_refiner_decoder_transfer_keeps_tensor_bytes_and_predictions(tmp_path,kind,profile):
    checkpoint,_=source(tmp_path,profile);vae,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target');original=adapter(tmp_path,checkpoint,kind)
    old=policy.declaration(load_transformer(checkpoint,dtype=torch.float32));new=policy.declaration(load_transformer(target,dtype=torch.float32))
    assert old['manifest_sha256']!=new['manifest_sha256'] and old['weights_sha256']==new['weights_sha256']
    rebound,report=export_adapter(checkpoint,target,original,tmp_path/'converted')
    assert report['frozen_refiner']==dict(source=old,target=new,weights='unchanged')
    with safe_open(str(rebound),framework='pt',device='cpu') as handle:assert policy.read(handle.metadata())==new
    assert tensors(original).keys()==tensors(rebound).keys()
    for key,value in tensors(original).items():assert torch.equal(value,tensors(rebound)[key])
    x=torch.randn(1,8,4,4);text=torch.randn(1,5,256);time=torch.tensor([400.])
    with pytest.raises(ValueError,match='source differs|codec identity|format/native model identity'):output(target,original,x,text,time,kind)
    torch.testing.assert_close(output(checkpoint,original,x,text,time,kind),output(target,rebound,x,text,time,kind),rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('kind',['lora','control'])
def test_sharded_source_retains_frozen_binding(tmp_path,kind):
    checkpoint,_=source(tmp_path,sharded=True);vae,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target');original=adapter(tmp_path,checkpoint,kind)
    result,report=export_adapter(checkpoint,target,original,tmp_path/'converted')
    assert report['pair_proof']['shared_tensors']>0 and report['frozen_refiner']['weights']=='unchanged'
    x=torch.randn(1,8,4,4);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,original,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)


@pytest.fixture
def prepared(tmp_path):
    checkpoint,_=source(tmp_path);vae,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target')
    return checkpoint,target,adapter(tmp_path,checkpoint,'lora')


@pytest.mark.parametrize('damage',['weights_hash','manifest_hash','missing_member','json','target_weights','target_manifest'])
def test_wrong_refiner_cannot_publish(prepared,tmp_path,damage):
    from core.models.common.single_file_format import read_metadata
    checkpoint,target,path=prepared
    if damage.startswith('target_'):
        values=tensors(target);metadata=read_metadata(str(target))
        if damage=='target_weights':values['latent_detail_refiner.out.weight'].add_(.1)
        else:
            from core.models.components.local_refiner import METADATA_KEY
            manifest=json.loads(metadata[METADATA_KEY]);manifest['entries'][0]['seed']+=1;metadata[METADATA_KEY]=json.dumps(manifest)
        save_file(values,str(target),metadata=metadata)
    else:
        values=tensors(path);metadata=read_metadata(str(path));record=policy.read(metadata)
        if damage=='weights_hash':record['weights_sha256']='0'*64
        elif damage=='manifest_hash':record['manifest_sha256']='0'*64
        elif damage=='missing_member':record.pop('weights_sha256')
        metadata[policy.KEY]='{' if damage=='json' else json.dumps(record)
        save_file(values,str(path),metadata=metadata)
    with pytest.raises(ValueError):export_adapter(checkpoint,target,path,tmp_path/'refused')
    assert not (tmp_path/'refused').exists() and not list(tmp_path.glob('.refused-*'))


@pytest.mark.parametrize('phase',['verifying_codec_pair','validating_source_adapter','validating_target_adapter'])
def test_frozen_refiner_cancel_is_atomic(prepared,tmp_path,phase):
    from moss_image_decoder_adapter_rebind_test import test_cancellation_preserves_inputs_and_removes_stage
    test_cancellation_preserves_inputs_and_removes_stage(prepared,tmp_path,phase)


def test_bound_refiner_public_job_completion_cancel_schema(prepared,tmp_path,monkeypatch):
    from moss_image_decoder_adapter_rebind_test import test_actual_rest_api_completion_conflict_cancel_and_schema
    test_actual_rest_api_completion_conflict_cancel_and_schema(prepared,tmp_path,monkeypatch)


def test_bound_refiner_cli(prepared,tmp_path):
    from moss_image_decoder_adapter_rebind_test import test_cli_cpu_publication
    test_cli_cpu_publication(prepared,tmp_path)


def test_repeated_rebind_retains_each_binding_and_tensor_payload(prepared,tmp_path):
    from core.models.common.single_file_format import read_metadata
    checkpoint,target,original=prepared
    first,report=export_adapter(checkpoint,target,original,tmp_path/'first')
    vae,_=trained(tmp_path/'second-vae',target)
    next_target,_=export_checkpoint(target,vae,tmp_path/'next-target')
    result,second=export_adapter(target,next_target,first,tmp_path/'second')
    assert second['frozen_refiner']['source']==report['frozen_refiner']['target']
    assert second['previous_rebind']['frozen_refiner']==report['frozen_refiner']
    assert policy.read(read_metadata(str(result)))==policy.declaration(load_transformer(next_target,dtype=torch.float32))
    for key,value in tensors(original).items():assert torch.equal(value,tensors(result)[key])
    x=torch.randn(1,8,4,4);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,original,x,text,time,'lora'),output(next_target,result,x,text,time,'lora'),rtol=1e-5,atol=1e-6)


def training_owner(root,folder,checkpoint,method,*,rank=2,alpha=2,initializer=None,resume=None):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=17,latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',
        use_ema=True,moss_image_max_sequence_length=128,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if initializer is not None and method!='controlnet':config['moss_adapter_initialization_path']=str(initializer)
    options=dict(model_path=str(checkpoint),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':return ControlNetTrainer(**options,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,
        controlnet_pretrained_path=None if initializer is None else str(initializer))
    cls=LoRATrainer if method=='lora' else ReLoRATrainer
    return cls(**options,lora_rank=rank,lora_alpha=alpha,lora_dtype='fp32',
        **({} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)))


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_real_trained_transfer_fresh_initialization_and_seed_free_resume(tmp_path,method,profile):
    import shutil
    from core.models.common.single_file_format import read_metadata
    from moss_image_control_training_test import dataset,train
    from core.models.moss_image.relora import resume_path
    checkpoint,_=source(tmp_path,profile);vae,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,vae,tmp_path/'target')
    items=dataset(tmp_path);old=training_owner(tmp_path,tmp_path/'old'/'run',checkpoint,method)
    train(old,items,total_steps=3)
    original=next(p for p in old.output_dir.glob('*step_000003.safetensors') if '_ema_' not in p.name)
    result,report=export_adapter(checkpoint,target,original,tmp_path/'converted')
    before=read_metadata(str(original));after=read_metadata(str(result))
    if method=='relora':
        assert int(before['moss_relora_merges'])>0 and resume_path(original).is_file()
        assert after['moss_relora_merges']==before['moss_relora_merges'] and not resume_path(result).exists()
    rank=int(after.get('lora_rank',2));alpha=float(after.get('lora_alpha',2))
    kind='control' if method=='controlnet' else 'lora'
    x=torch.randn(1,8,4,4);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,original,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)
    owner=training_owner(tmp_path,tmp_path/'fresh'/'run',target,method,rank=rank,alpha=alpha,initializer=result)
    assert owner.resume_from_checkpoint is None and not getattr(owner,'_moss_relora_history',[])
    frozen=deepcopy(owner.transformer.latent_detail_refiner.state_dict())
    train(owner,items,total_steps=2)
    assert owner._optimizer_update_step==2
    for key,value in frozen.items():assert torch.equal(value,owner.transformer.latent_detail_refiner.state_dict()[key])
    saved=next(p for p in owner.output_dir.glob('*step_000001.safetensors') if '_ema_' not in p.name)
    assert policy.read(read_metadata(str(saved)))==policy.declaration(load_transformer(target,dtype=torch.float32))
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in owner.output_dir.glob('*step_000001*'):shutil.copy2(path,destination/path.name)
    parked=result.with_name('retained-seed.safetensors');result.rename(parked)
    try:
        resumed=training_owner(tmp_path,destination,target,method,rank=rank,alpha=alpha,resume='latest')
        train(resumed,items,'latest',total_steps=2)
    finally:parked.rename(result)
    assert resumed._optimizer_update_step==2
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else []):
        expected=getattr(owner,name).state_dict();actual=getattr(resumed,name).state_dict();assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],rtol=1e-6,atol=1e-6,msg=key)
    assert owner.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in owner.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],rtol=1e-6,atol=1e-6)
    expected=owner.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state'];assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],rtol=1e-6,atol=1e-6)
            else:assert value==actual[index][key]
