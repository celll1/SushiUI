"""Self-contained frozen VE assets survive real method saves and continuation."""
from pathlib import Path
from copy import deepcopy
import json
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from transformers import AutoProcessor
from core.models.moss_image.external_vision import PREFIX,KEY,artifact_payload,load_payload
from core.models.moss_image.external_artifact import split_payload,contract
from core.models.moss_image.loader import load_components
from moss_image_loader_test import saved_components
from moss_image_reference_generation_test import manager_for
from moss_image_reference_training_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_generation_backend_test import params
from vision_encoder_portable_processor_test import fixture as vision_fixture


def owned_base(root,monkeypatch):
    saved_components(root)
    source,_=vision_fixture(root,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('processor lookup'))
    from core.models.moss_image.external_generation import load_source
    vision=load_source(source,target_dim=256)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    file=root/'base/transformer/diffusion_pytorch_model.safetensors'
    save_file({**load_file(str(file)),**state},str(file),metadata=metadata)
    source.unlink()
    return load_components(root/'base',torch_dtype=torch.float32),vision,file


def strip_base(file):
    state=load_file(str(file))
    save_file({key:value for key,value in state.items() if not key.startswith(PREFIX)},str(file))


def reference_params(**changes):
    return params(ref_images=[Image.new('RGB',(8,8),'red')],
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64),**changes)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,2),(2,3,6,4)])
def test_real_frozen_asset_method_save_resume_and_auto_generation(tmp_path,monkeypatch,method,mnt,gas,total,step):
    parts,vision,file=owned_base(tmp_path,monkeypatch)
    record=vision._moss_external_record;data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,use_reference_images=False)
    cpu_rng=torch.get_rng_state().clone();assert contract(baseline)==record
    assert torch.equal(cpu_rng,torch.get_rng_state())
    options=dict(total_steps=total,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,
        text_encoding_mode='onthefly_gpu',use_reference_images=False)
    train(baseline,data,**options)
    checkpoint=next(baseline.output_dir.glob(f'*step_{step:06d}.safetensors'))
    with safe_open(str(checkpoint),framework='pt') as handle:assert json.loads(handle.metadata()[KEY])==record
    import shutil
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in baseline.output_dir.glob(f'*step_{step:06d}*'):
        shutil.copy2(item,destination/item.name)
    checkpoint=destination/checkpoint.name
    strip_base(file)
    resumed=owner(tmp_path,destination,method,resume='latest',
        model_path=checkpoint if method=='full_finetune' else None,use_reference_images=False,
        multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    train(resumed,data,'latest',**options)
    assert contract(resumed)==contract(baseline)==record
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==total//gas
    for name in ('transformer','text_encoder')+ (('controlnet',) if method=='controlnet' else ()):
        expected=getattr(baseline,name).state_dict();actual=getattr(resumed,name).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    if method=='relora' and gas==1:assert baseline._moss_relora_history
    final=next(resumed.output_dir.glob(f'*step_{total:06d}.safetensors'))
    restored=load_payload(final,target_dim=256)
    assert restored._moss_external_record==record
    if method=='full_finetune':parts=load_components(final,torch_dtype=torch.float32)
    else:parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path)
    extra={}
    if method=='controlnet':
        config=dict(model_path=str(final),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(48,32),'gray'))])
    elif method!='full_finetune':extra=dict(loras=[dict(path=str(final))])
    values=reference_params(**extra)
    assert manager.generate_txt2img(values)[0]
    receipt=values['moss_image_actual']['external_references']
    assert receipt['processor']['state_sha256']==record['state_sha256'] and receipt['encoded']
    assert receipt['selection']['origin']=='artifact' and manager.vision_encoder is None
    assert all(not parameter.requires_grad for parameter in resumed._moss_external_vision.parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['marker','tensors','weights','header','model_shape','processor'])
def test_payload_split_refuses_owned_corruption(tmp_path,monkeypatch,damage):
    _,vision,_=owned_base(tmp_path,monkeypatch)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256='1'*64)
    if damage=='marker':metadata.pop(KEY)
    elif damage=='tensors':state={}
    elif damage=='weights':state[PREFIX+'header_token'].add_(1)
    elif damage in ('header','model_shape'):
        if damage=='header':state[PREFIX+'header_token']=torch.zeros(1,2,32)
        else:state[PREFIX+'encoder.layers.0.mlp.fc1.weight']=torch.zeros(63,32)
        from core.rewiring.fitting import state_digest
        record=json.loads(metadata[KEY]);record['state_sha256']=state_digest({key[len(PREFIX):]:value for key,value in state.items()})
        metadata[KEY]=json.dumps(record)
    else:
        record=json.loads(metadata[KEY]);record['processor_sha256']='0'*64;metadata[KEY]=json.dumps(record)
    with pytest.raises(ValueError):split_payload(state,metadata,target_dim=256)


def make_adapter(root,parts,vision,name):
    from core.models.moss_image.lora import iter_targets
    path,_,_,target=next(iter_targets(parts['transformer']))
    stem='lora_unet_'+path.replace('.','__')
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    state.update({stem+'.lora_down.weight':torch.ones(2,target.in_features)*.01,
        stem+'.lora_up.weight':torch.zeros(target.out_features,2),stem+'.alpha':torch.tensor(2.)})
    file=root/name;save_file(state,str(file),metadata=dict(metadata,model_type='moss_image'))
    return file


def test_active_asset_conflicts_disabled_files_and_base_descendants(tmp_path,monkeypatch):
    parts,vision,_=owned_base(tmp_path,monkeypatch);manager=manager_for(parts,tmp_path)
    first=make_adapter(tmp_path,parts,vision,'first.safetensors')
    with torch.no_grad():vision.header_token.add_(1)
    second=make_adapter(tmp_path,parts,vision,'second.safetensors')
    before=deepcopy(parts['transformer'].state_dict())
    with pytest.raises(Exception,match='Conflicting'):
        manager.generate_txt2img(reference_params(loras=[dict(path=str(first)),dict(path=str(second))]))
    assert all(torch.equal(value,parts['transformer'].state_dict()[key]) for key,value in before.items())
    values=reference_params(loras=[dict(path=str(first)),dict(path=str(second),strength=0.)])
    assert manager.generate_txt2img(values)[0]
    assert len(values['moss_image_actual']['external_references']['selection']['owners'])==1
    values=reference_params(loras=[dict(path=str(second),strength=.5,step_range=[500,1000])])
    assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['external_references']['selection']['asset_scope']=='whole-generation-v1'
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']!=parts['external_vision_record']['state_sha256']


def test_missing_or_changed_model_asset_does_not_fall_back(tmp_path,monkeypatch):
    parts,_,file=owned_base(tmp_path,monkeypatch);manager=manager_for(parts,tmp_path)
    strip_base(file)
    with pytest.raises(Exception,match='changed or is unavailable'):manager.generate_txt2img(reference_params())


def test_full_vae_only_namespace_does_not_become_qwen_and_width_is_bound(tmp_path,monkeypatch):
    parts,_,file=owned_base(tmp_path,monkeypatch)
    from core.models.moss_image.full_text import read_record
    assert read_record(tmp_path/'base') is None and parts['full_text_record'] is None
    with safe_open(str(file),framework='pt') as handle:metadata=handle.metadata()
    state=load_file(str(file));record=json.loads(metadata[KEY]);record['target_dim']=512;metadata[KEY]=json.dumps(record)
    save_file(state,str(file),metadata=metadata)
    with pytest.raises(ValueError,match='target width'):load_components(tmp_path/'base',torch_dtype=torch.float32)


def test_control_codec_resave_retains_full_ve(tmp_path,monkeypatch):
    parts,vision,_=owned_base(tmp_path,monkeypatch)
    from core.models.moss_image.control import MossImageControl
    control=MossImageControl(parts['transformer'].config,rank=2,conditioning_channels=4)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    first=tmp_path/'first-control.safetensors';control.save(first,extra_tensors=state,extra_metadata=metadata)
    restored=MossImageControl.load(first,parts['transformer'].config)
    second=tmp_path/'second-control.safetensors';restored.save(second)
    assert load_payload(second,target_dim=256)._moss_external_record==vision._moss_external_record


def test_inherited_asset_references_accept_frozen_siglip_but_refuse_native_vision_updates(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'allowed'/'run',use_reference_images=True)
    from core.models.moss_image.reference_training import stable_recipe
    from core.models.moss_image.external_reference import FORMAT
    assert stable_recipe(trainer)['format']==FORMAT
    with pytest.raises(ValueError,match='do not execute native Qwen vision updates'):
        from core.models.moss_image.reference_training import validate_config
        validate_config(dict(trainer.config,model_path=trainer.model_path,
            use_reference_images=True,train_image_encoder=True))


@pytest.mark.parametrize('sharded',[False,True])
def test_full_qwen_and_external_asset_reload_independently(tmp_path,monkeypatch,sharded):
    _,vision,_=owned_base(tmp_path,monkeypatch)
    if sharded:
        import core.models.common.quantized_export as export
        monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',10000)
    trainer=owner(tmp_path,tmp_path/'full'/'run','full_finetune',text=True,use_reference_images=False)
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu',use_reference_images=False)
    files=list(trainer.output_dir.glob('*step_000001.safetensors.index.json' if sharded else '*step_000001.safetensors'))
    assert len(files)==1
    parts=load_components(files[0],torch_dtype=torch.float32)
    assert parts['full_text_record'] is not None and parts['external_vision_record']==vision._moss_external_record
    for key,value in trainer.text_encoder.state_dict().items():
        torch.testing.assert_close(value,parts['text_encoder'].state_dict()[key],atol=0,rtol=0)
    manager=manager_for(parts,tmp_path)
    assert manager.generate_txt2img(reference_params())[0]


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_qwen_only_adapter_asset_auto_selection(tmp_path,monkeypatch,algorithm,decompose):
    _,vision,file=owned_base(tmp_path,monkeypatch)
    from moss_image_text_training_test import owner as text_owner
    trainer=text_owner(tmp_path,tmp_path/'text'/'run',algorithm=algorithm,decompose=decompose)
    train(trainer,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    strip_base(file);parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path)
    values=reference_params(steps=4,cfg_scale=1.,loras=[dict(path=str(path),step_range=[500,1000])])
    assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['text_conditioning']['profiles']==2
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==vision._moss_external_record['state_sha256']


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_failed_checkpoint_load_restores_prior_external_asset_ownership(tmp_path,monkeypatch,method):
    _,_,file=owned_base(tmp_path,monkeypatch)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,use_reference_images=False)
    train(baseline,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu',use_reference_images=False)
    checkpoint=next(baseline.output_dir.glob('*step_000001.safetensors'))
    with safe_open(str(checkpoint),framework='pt') as handle:metadata=handle.metadata()
    state=load_file(str(checkpoint))
    if method=='lora':state['unexpected.owner']=torch.ones(1)
    else:metadata['moss_training_base_sha256']='0'*64
    bad=tmp_path/'bad_step_000001.safetensors';save_file(state,str(bad),metadata=metadata)
    strip_base(file)
    target=owner(tmp_path,tmp_path/'target'/'run',method,use_reference_images=False)
    assert target._moss_external_source is None and getattr(target,'_moss_external_vision',None) is None
    before=deepcopy(target.transformer.state_dict())
    with pytest.raises(ValueError,match='target scope|frozen native base'):
        if method=='lora':target.load_checkpoint(str(bad))
        else:target.adapter.load_checkpoint(target.controlnet,str(bad))
    assert target._moss_external_source is None and getattr(target,'_moss_external_vision',None) is None
    assert all(torch.equal(value,target.transformer.state_dict()[key]) for key,value in before.items())



def test_declared_asset_is_rechecked_after_generation_load(tmp_path,monkeypatch):
    parts,vision,_=owned_base(tmp_path,monkeypatch)
    manager=manager_for(parts,tmp_path)
    with torch.no_grad():vision.header_token.add_(1)
    alternate=make_adapter(tmp_path,parts,vision,'alternate.safetensors')
    import core.models.moss_image.external_selection as selection
    original=selection.load_source
    monkeypatch.setattr(selection,'load_source',lambda path,**kwargs:original(alternate,**kwargs))
    with pytest.raises(Exception,match='changed during selection'):manager.generate_txt2img(reference_params())
    assert manager.vision_encoder is None


def test_lazy_training_asset_is_bound_to_the_loaded_model_record(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from core.models.moss_image.external_artifact import current
    parts,vision,file=owned_base(tmp_path,monkeypatch)
    target=SimpleNamespace(transformer=parts['transformer'],_moss_external_source=str(file),
        _moss_external_expected=dict(parts['external_vision_record']))
    with torch.no_grad():vision.header_token.add_(1)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    original={key:value for key,value in load_file(str(file)).items() if not key.startswith(PREFIX)}
    save_file({**original,**state},str(file),metadata=metadata)
    with pytest.raises(ValueError,match='changed before restoration'):current(target)
    assert getattr(target,'_moss_external_vision',None) is None


def test_control_resave_refuses_a_replaced_external_asset(tmp_path,monkeypatch):
    from core.models.moss_image.control import MossImageControl
    parts,vision,_=owned_base(tmp_path,monkeypatch)
    original=MossImageControl(parts['transformer'].config,rank=2,conditioning_channels=4)
    state,metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    path=tmp_path/'control.safetensors';original.save(path,extra_tensors=state,extra_metadata=metadata)
    loaded=MossImageControl.load(path,parts['transformer'].config)
    with safe_open(str(path),framework='pt') as handle:metadata=handle.metadata()
    with torch.no_grad():vision.header_token.add_(1)
    state,ve_metadata=artifact_payload(vision,target_dim=256,source_sha256=vision._moss_external_record['source_sha256'])
    save_file({**original.state_dict(),**state},str(path),metadata={**metadata,**ve_metadata})
    output=tmp_path/'must-not-exist.safetensors'
    with pytest.raises(ValueError,match='changed before copy'):loaded.save(output)
    assert not output.exists()


@pytest.mark.parametrize('method',['lora','relora','full_finetune','controlnet'])
def test_primary_asset_is_selected_through_public_multipart_api(tmp_path,monkeypatch,method):
    import asyncio,io,base64
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    import httpx
    from fastapi import FastAPI
    from api import routes
    import core.gpu_coordinator as coordinator
    _,vision,file=owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'trained'/'run',method,use_reference_images=False)
    steps=2 if method=='relora' else 1
    train(trainer,dataset(tmp_path),total_steps=steps,text_encoding_mode='onthefly_gpu',use_reference_images=False)
    checkpoint=next(trainer.output_dir.glob(f'*step_{steps:06d}.safetensors'))
    strip_base(file)
    parts=load_components(checkpoint if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path);monkeypatch.setattr(routes,'pipeline_manager',manager)
    monkeypatch.setattr(routes.settings,'outputs_dir',str(tmp_path/'outputs'))
    monkeypatch.setattr(routes,'create_progress_callback_factory',lambda *a,**k:None)
    @asynccontextmanager
    async def cpu_slot(**kwargs):yield
    monkeypatch.setattr(coordinator,'gpu_coordinator',SimpleNamespace(generation_slot=cpu_slot))
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_gallery_db]=lambda:None
    def png(image):
        stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()
    files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))]
    data=dict(prompt='a cat',width='48',height='32',steps='2',cfg_scale='1',seed='14',
        sampler='euler',schedule_type='uniform',skip_gallery='true',
        moss_image_options=json.dumps(dict(uncond_skip_layers=[1],max_sequence_length=64)))
    if method=='controlnet':
        data['controlnets']=json.dumps([dict(model_path=str(checkpoint),strength=1.,start_step=0,end_step=1000,
            is_lllite=True,image_base64=base64.b64encode(png(Image.new('RGB',(48,32),'gray'))).decode())])
    elif method!='full_finetune':data['loras']=json.dumps([dict(path=str(checkpoint))])
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/generate/txt2img',data=data,files=files)
    response=asyncio.run(request());assert response.status_code==200,response.text
    value=response.json();assert value['success'] and value['filenames']
    with Image.open(tmp_path/'outputs'/value['filenames'][0]) as image:
        receipt=json.loads(image.info['moss_image_actual'])['external_references']
        assert receipt['selection']['origin']=='artifact' and receipt['encoded']
        assert image.info['vision_encoder_hash']==vision._moss_external_record['state_sha256']
    assert manager.vision_encoder is None and not torch.cuda.is_initialized()
