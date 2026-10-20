"""MOSS public contract, joint U-Net artifacts, native previews and guided updates."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS
from PIL import Image
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,CONFIG_FIELDS,load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.rewiring.spec import build_spec,OPERATORS
from core.training.arch.base_arch import SampleContext,TrainStepContext
from core.training.lora_trainer import LoRATrainer
from core.training.full_parameter_trainer import FullParameterTrainer
from moss_image_loader_test import saved_components


def topology(model,*,preserve=True):
    return build_spec('moss_image',[dict(name='main',block_count=len(model.layers))],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],
        native_config(model),preserve_output='gated_teacher_v1' if preserve else None)


def package(tmp_path):
    components=saved_components(tmp_path)
    config={key:components['transformer'].config[key] for key in CONFIG_FIELDS}
    config['num_layers']=4
    model=MOSSImageTransformer(**config)
    root=tmp_path/'base'/'transformer'
    (root/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    save_file(model.state_dict(),str(root/'diffusion_pytorch_model.safetensors'))
    return model


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_joint_unet_preserves_masked_native_output_and_trains_gate(tmp_path,checkpointing,dtype):
    torch.manual_seed(7)
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,num_layers=4,text_dim=16)
    model.to(dtype=dtype).train();model.gradient_checkpointing=checkpointing
    image=torch.randn(2,8,4,6,dtype=dtype);text=torch.randn(2,7,16,dtype=dtype);mask=torch.ones(2,7,dtype=torch.bool);mask[1,3:]=False
    time=torch.tensor([200.,800.])
    reference=model(image,time,text,mask).sample.detach()
    spec=topology(model)
    restore_topology(model,spec)
    result=model(image,time,text,mask).sample
    assert torch.equal(result,reference)
    result.square().mean().backward()
    assert torch.isfinite(model.rewiring_preservation.regions['middle'].gate.grad)
    assert model.rewiring_preservation.regions['middle'].gate.grad.abs()>0
    with torch.no_grad():model.rewiring_preservation.regions['middle'].gate.fill_(.6)
    changed=model(image,time,text,mask).sample.detach()
    assert not torch.equal(changed,reference)
    path=tmp_path/'unet.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    reloaded=load_transformer(path,dtype=dtype)
    torch.testing.assert_close(reloaded(image,time,text,mask).sample,changed,atol=1e-6,rtol=1e-6)
    mutated=text.clone();mutated[1,3:]=1000
    assert torch.equal(model(image,time,mutated,mask).sample,changed)
    with pytest.raises(ValueError,match='divis'):
        model(image[:,:,:3],time,text,mask)


@pytest.mark.parametrize('method',['lora','full'])
def test_shared_unet_updates_samples_and_reload(tmp_path,method,algorithm="lora",decompose=False,preview_nag=None):
    model=package(tmp_path);spec=topology(model)
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,attention_backend='native',
        train_config={'seed':17,'dit_rewiring_mode':'configure','dit_rewiring_spec':spec,
            'moss_image_max_sequence_length':12,'guidance_loss_weight':1.,'guidance_loss_mix_mode':'blend',
            'guidance_loss_scale':2.,'cfg_uncond_drop_rate':0.})
    options['train_config'].update(preview_nag or {})
    owner=LoRATrainer(**options,lora_rank=2,lora_alpha=2,adapter_algorithm=algorithm,weight_decompose=decompose) if method=='lora' else FullParameterTrainer(**options)
    image=tmp_path/'target.png';Image.new('RGB',(32,32),(120,80,60)).save(image)
    dataset=SimpleNamespace(unique_id='moss-unet',dataset_root=tmp_path,items=[dict(image_path=str(image),caption='a cat',width=32,height=32)],reload_for_epoch=lambda **kwargs:None)
    owner.train([dataset],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[{'positive':'a cat','negative':''}],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=3.,sample_seed=14,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',**(preview_nag or {}))
    assert owner._optimizer_update_step==1
    assert owner.transformer.training
    assert list((owner.output_dir/'samples').glob('*'))
    if preview_nag:
        from api.training_media import cached_sample_params
        saved=cached_sample_params(next((owner.output_dir/'samples').glob('*.webp')))
        actual=json.loads(saved['moss_image_sampling_actual'])
        assert actual['nag']['paired_evaluations']>0
        for key,value in preview_nag.items():assert actual['nag']['options'][key.removeprefix('sample_')]==value
    checkpoint=next(owner.output_dir.glob('*step_000001.safetensors'))
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);mask=torch.ones(1,5,dtype=torch.bool);time=torch.tensor([400.])
    owner.transformer.eval()
    expected=owner.transformer(x,time,text,mask).sample
    if method=='full':loaded=load_transformer(checkpoint,dtype=torch.float32)
    else:
        from core.models.moss_image.lora import make_session,component
        from core.models.moss_image.topology_adapter import load_session
        loaded=load_transformer(tmp_path/'base',dtype=torch.float32)
        original=loaded(x,time,text,mask).sample
        session=make_session(lambda path:path,lambda *args:None)
        load_session(session,[dict(path=str(checkpoint),strength=1.)],loaded,component(loaded))
    torch.testing.assert_close(loaded(x,time,text,mask).sample,expected,atol=1e-6,rtol=1e-6)
    if method=='lora':
        session.unload([component(loaded)])
        assert getattr(loaded,'_residual_unet_spec',None) is None
        assert not hasattr(loaded,'rewiring_preservation')
        assert torch.equal(loaded(x,time,text,mask).sample,original)
        options['resume_from_checkpoint']=str(checkpoint)
        resumed=LoRATrainer(**options,lora_rank=2,lora_alpha=2,adapter_algorithm=algorithm,weight_decompose=decompose)
        torch.testing.assert_close(resumed.transformer(x,time,text,mask).sample,expected,atol=1e-6,rtol=1e-6)


def test_native_preview_restores_rng_modes_devices_on_success_and_cancel(tmp_path,nag=None):
    components=saved_components(tmp_path)
    trainer=SimpleNamespace(**components,config={},device='cpu',training_dtype=torch.float32,mixed_precision=False,
        _check_stop_requested=lambda:None)
    trainer.transformer.train();trainer.text_encoder.eval();trainer.vae.train()
    modes=[(module,module.training) for root in (trainer.transformer,trainer.text_encoder,trainer.vae) for module in root.modules()]
    from core.models.moss_image.training_sampling import generate_sample
    ctx=SampleContext(prompt='a cat',negative_prompt='',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=14,**(nag or {}))
    rng=torch.get_rng_state().clone()
    image=generate_sample(trainer,ctx)
    assert image.size==(32,32) and torch.equal(torch.get_rng_state(),rng)
    assert all(module.training==mode for module,mode in modes)
    def cancel(*args):raise RuntimeError('cancelled')
    ctx.step_progress_callback=cancel
    with pytest.raises(RuntimeError,match='cancelled'):generate_sample(trainer,ctx)
    assert torch.equal(torch.get_rng_state(),rng) and all(module.training==mode for module,mode in modes)
    ctx.step_progress_callback=None
    assert generate_sample(trainer,ctx).tobytes()==image.tobytes()


@pytest.mark.parametrize('change',[{'train_image_encoder':True},{'blocks_to_swap':1,'gradient_checkpointing':False},{'repa_enable':True,'repa_target_source':'latent_stem'},
    {'crop_decode_loss_enable':True,'crop_decode_loss_metric':'unknown'},{'dit_partition_training_enabled':True,'dit_partition_global_adapter_enabled':True,'dit_partition_global_rank':0},{'regularization_type':'unknown'},
    {'prediction_target':'epsilon'},{'training_export_format':'int8_convrot'},{'moss_image_max_sequence_length':0}])
def test_request_and_direct_yaml_share_preload_refusal(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(change,method='lora')


def test_relora_merge_export_keeps_all_cycles_relative_to_initial_base(tmp_path):
    from core.training.relora_trainer import ReLoRATrainer
    from core.models.moss_image.lora import make_session,component
    saved_components(tmp_path)
    initial=load_transformer(tmp_path/'base',dtype=torch.float32)
    trainer=ReLoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        relora_merge_every=1,restart_warmup_steps=0,lora_rank=2,lora_alpha=4,weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,train_config={'seed':17,'weight_dtype':'fp32','mixed_precision':False})
    trainer.setup_optimizer('adamw','relora',4)
    torch.manual_seed(13)
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    for cycle in range(2):
        for layer in trainer.lora_layers.values():
            with torch.no_grad():layer.lora_up.weight.normal_(std=.02)
        before=trainer.transformer(x,time,text).sample.detach()
        trainer.perform_merge_reinit_cycle(cycle+1,0)
        after=trainer.transformer(x,time,text).sample.detach()
        torch.testing.assert_close(before,after,atol=2e-6,rtol=2e-6)
        target=tmp_path/f'cycle{cycle}.safetensors'
        trainer.adapter.save_checkpoint(trainer.lora_layers,cycle+1,0,target)
        session=make_session(lambda path:path,lambda *args:None)
        session.load([dict(path=str(target),strength=1.)],[component(initial)])
        torch.testing.assert_close(initial(x,time,text).sample,after,atol=3e-6,rtol=3e-6)
        session.unload([component(initial)])
    assert len(trainer._moss_relora_history)==2
    assert all(not optimizer_state for optimizer_state in trainer.optimizer.state.values())
    from core.models.moss_image.topology_adapter import prepare_resume
    prepare_resume(trainer,target)
    from core.models.moss_image.relora import resume_path
    resume_path(target).unlink()
    with pytest.raises(ValueError,match='continuation after a merge'):prepare_resume(trainer,target)


def test_relora_refuses_packed_base_before_loading(tmp_path):
    from core.models.moss_image.relora import require_floating_artifact
    components=saved_components(tmp_path)
    file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    state=components['transformer'].state_dict();state['layers.0.proj.q.weight_scale']=torch.ones(32)
    save_file(state,str(file))
    with pytest.raises(ValueError,match='floating base'):require_floating_artifact(tmp_path/'base')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,unet=False,parent=False,checkpoint_blocks=None,vae_scale=None,swapped_blocks=0,algorithm="lora",adapter_options=None,decompose=False,preview_guidance=None,extra_training_options=None,model_path_override=None,return_config=False,params_check=None):
    import asyncio
    import httpx
    import yaml
    from fastapi import FastAPI
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from api import routes
    from database.models import DatasetBase,TrainingBase,Dataset,TrainingRun
    from core.training import training_utils
    from core.training.train_runner import _prepare_training_process_config
    source=''
    if vae_scale is not None:
        package(tmp_path)
        from moss_image_vae_swap_test import target_codec
        source='file:'+str(target_codec(tmp_path,vae_scale,3))
    elif unet:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=parent)
    else:saved_components(tmp_path)
    engine=create_engine('sqlite:///'+str(tmp_path/'test.db'),connect_args={'check_same_thread':False})
    DatasetBase.metadata.create_all(engine);TrainingBase.metadata.create_all(engine)
    factory=sessionmaker(bind=engine)
    with factory() as db:
        db.add(Dataset(id=1,name='moss-test',path=str(tmp_path),total_items=1));db.commit()
    def database():
        with factory() as db:yield db
    monkeypatch.setattr(training_utils,'get_training_base_dir',lambda:str(tmp_path/'runs'))
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_training_db]=database
    app.dependency_overrides[routes.get_datasets_db]=database
    async def request(verb,path,**kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(verb,path,**kwargs)
    body=dict(base_model_path=model_path_override or str(tmp_path/'base'),training_method=method,run_name='moss-http',
        dataset_configs=[{'dataset_id':1}],total_steps=2,epochs=None,optimizer='adamw',sample_every=0,
        moss_image_max_sequence_length=512,dit_gradient_checkpointing_blocks=checkpoint_blocks,train_adapter=method!='controlnet',adapter_lr=None if method=='controlnet' else .0002,controlnet_type='lllite',
        train_text_encoder=False,full_finetune_dequantize_int8_base=method=='full_finetune',
        weight_dtype='fp32',mixed_precision=False,vae_swap_source=source,bundle_vae=True)
    if method=='relora':body['training_dtype']='fp32'
    body.update(adapter_algorithm=algorithm,adapter_config=adapter_options or {},weight_decompose=decompose)
    if preview_guidance:body.update(preview_guidance,sample_every=1)
    body.update(extra_training_options or {})
    if swapped_blocks:body.update(blocks_to_swap=swapped_blocks,optimizer='adafactor',gradient_checkpointing=True,block_swap_ring_size=1)
    response=asyncio.run(request('POST','/api/v1/training/runs',json=body))
    assert response.status_code==201,response.text
    created=response.json();run_id=created['id']
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=run_id).one()
        original=yaml.safe_load(row.config_yaml)
        assert row.status=='pending'
    process,config,_,network=_prepare_training_process_config(original,body['base_model_path'])
    assert network==method and config['moss_image_max_sequence_length']==512
    for key,value in (extra_training_options or {}).items():
        if key in {'lora_rank','lora_alpha','lora_dtype'}:
            actual=process['network'][{'lora_rank':'linear','lora_alpha':'linear_alpha','lora_dtype':'lora_dtype'}[key]]
        elif method=='relora' and key in {'optimizer_reset_strategy', 'restart_warmup_steps', 'optimizer_pruning_ratio', 'relora_merge_unit', 'relora_merge_every'}:
            actual=process['network']['relora'][{'relora_merge_every': 'merge_every', 'relora_merge_unit': 'merge_unit', 'restart_warmup_steps': 'restart_warmup_steps', 'optimizer_reset_strategy': 'optimizer_reset_strategy', 'optimizer_pruning_ratio': 'optimizer_pruning_ratio'}.get(key,key)]
        elif method=='controlnet' and key in {'controlnet_pretrained_path','lllite_rank','lllite_conditioning_channels'}:
            actual=process['network']['controlnet'][{'controlnet_pretrained_path':'pretrained_path'}.get(key,key)]
        elif key in {'adapter_algorithm','weight_decompose','adapter_config'}:actual=process['network'][key]
        elif key=='learning_rate':actual=config['lr']
        elif key=='training_dtype':actual=process['dtype']['training']
        elif key=='weight_dtype':actual=process['dtype']['weight']
        elif key=='sample_image_format':actual=process['sample']['image_format']
        elif key in {'full_finetune_dequantize_int8_base','use_ema','enable_bucketing'}:actual=config.get(key,TRAINING_DEFAULTS[key])
        else:actual=process['network']['controlnet'][key] if (key in {'condition_preprocessors','condition_cache_mode','conditioning_mode'} or key.startswith('outpaint_')) and method=='controlnet' else config[key]
        assert actual==value
    from core.training.train_runner import _resolve_training_sample_config
    sample_config=_resolve_training_sample_config(process,'moss_image')
    for key,value in (preview_guidance or {}).items():assert sample_config[key.removeprefix('sample_')]==value
    if method=='lora':
        assert process['network']['adapter_algorithm']==algorithm
        assert process['network']['weight_decompose']==decompose
        assert process['network']['adapter_config']==(adapter_options or {})
    assert config['dit_gradient_checkpointing_blocks']==checkpoint_blocks
    if swapped_blocks:assert config['blocks_to_swap']==swapped_blocks and config['block_swap_ring_size']==1
    assert config.get('adapter_lr')==(None if method=='controlnet' else .0002)
    response=asyncio.run(request('GET',f'/api/v1/training/runs/{run_id}/params'))
    assert response.status_code==200,response.text
    assert response.json()['moss_image_max_sequence_length']==512
    if params_check:params_check(response.json())
    body['moss_image_max_sequence_length']=128
    response=asyncio.run(request('PUT',f'/api/v1/training/runs/{run_id}',json=body))
    assert response.status_code==200,response.text
    response=asyncio.run(request('GET',f'/api/v1/training/runs/{run_id}/params'))
    assert response.json()['moss_image_max_sequence_length']==128
    if params_check:params_check(response.json())
    for key,value in (extra_training_options or {}).items():assert response.json()[key]==value
    for key,value in (preview_guidance or {}).items():assert response.json()[key]==value
    denied=asyncio.run(request('POST','/api/v1/training/runs',json={**body,'run_name':'refused','blocks_to_swap':1,'gradient_checkpointing':False}))
    assert denied.status_code==422,denied.text
    with factory() as db:assert db.query(TrainingRun).count()==1
    assert not (tmp_path/'runs'/'refused').exists()
    engine.dispose()
    if return_config:return process,config


@pytest.mark.parametrize('mode',['swap_onthefly','pre_encoded_cache'])
def test_cfg_null_uses_inference_empty_caption_encoding(tmp_path,mode):
    from core.models.moss_image.conditioning import encode_prompts
    saved_components(tmp_path)
    owner=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        lora_rank=2,lora_alpha=2,weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
        train_config={'seed':17,'cfg_uncond_drop_rate':1.,'text_encoding_mode':mode,'latent_encoding_mode':mode})
    expected,mask=encode_prompts(owner.text_encoder,owner.tokenizer,[''],device='cpu',max_sequence_length=4096)
    observed=[]
    def record(module,args):observed.append((args[2].detach().clone(),args[3].detach().clone()))
    owner.transformer.register_forward_pre_hook(record)
    image=tmp_path/'target.png';Image.new('RGB',(32,32),(120,80,60)).save(image)
    dataset=SimpleNamespace(unique_id='moss-null',dataset_root=tmp_path,items=[dict(image_path=str(image),caption='a cat a cat',width=32,height=32)],reload_for_epoch=lambda **kwargs:None)
    owner.train([dataset],num_epochs=1,total_steps=1,batch_size=1,sample_every_n_steps=0,sample_prompts=[],
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode=mode,latent_encoding_mode=mode)
    assert observed
    for encoding,observed_mask in observed:
        assert torch.equal(observed_mask,mask)
        assert torch.equal(encoding,expected)


def test_relora_shared_dataset_loop_exports_merged_updates(tmp_path,parent=False):
    from core.training.relora_trainer import ReLoRATrainer
    from core.models.moss_image.lora import make_session,component
    from safetensors import safe_open
    if parent:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=True)
    else:saved_components(tmp_path)
    trainer=ReLoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        relora_merge_every=1,restart_warmup_steps=0,lora_rank=2,lora_alpha=2,weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,train_config={'seed':17,'weight_dtype':'fp32','mixed_precision':False})
    image=tmp_path/'target.png';Image.new('RGB',(32,32),(120,80,60)).save(image)
    dataset=SimpleNamespace(unique_id='moss-relora',dataset_root=tmp_path,items=[dict(image_path=str(image),caption='a cat',width=32,height=32)],reload_for_epoch=lambda **kwargs:None)
    trainer.train([dataset],num_epochs=2,total_steps=2,batch_size=1,sample_every_n_steps=0,sample_prompts=[],
        save_every_n_steps=1,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly')
    assert trainer._optimizer_update_step==2 and trainer.merge_count==2
    target=trainer.output_dir/'run_step_000002.safetensors'
    with safe_open(str(target),framework='pt',device='cpu') as handle:
        assert handle.metadata()['moss_relora_merges']=='2' and handle.metadata()['lora_rank']=='6'
    loaded=load_transformer(tmp_path/'base',dtype=torch.float32)
    session=make_session(lambda path:path,lambda *args:None)
    from core.models.moss_image.topology_adapter import load_session
    load_session(session,[dict(path=str(target),strength=1.)],loaded,component(loaded))
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    trainer.transformer.to('cpu')
    torch.testing.assert_close(loaded(x,time,text).sample,trainer.transformer(x,time,text).sample,atol=3e-6,rtol=3e-6)
    session.unload([component(loaded)])


def test_topology_inspection_and_parameter_counts_use_headers_and_native_config(tmp_path):
    from core.rewiring.inspect import inspect_model
    model=package(tmp_path)
    info=inspect_model(tmp_path/'base')
    assert info['architecture']=='moss_image' and info['streams']==[dict(name='main',block_count=4)]
    assert info['parameter_counts']['total']==sum(value.numel() for value in model.parameters())
    assert info['initial_spec']['architecture']=='moss_image'
    assert info['hybrid_default_spec']['method']=='hybrid_unet_ssdit'
    assert info['hybrid_default_spec']['stream_widths']=={'main':model.config.dim}
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('rejection',[None,'missing','wrong_base','wrong_rank','wrong_artifact','wrong_state','zero_state','wrong_recipe'])
def test_relora_postmerge_continuation(tmp_path,monkeypatch,rejection,parent=False,repa_options=None,depth_options=None):
    import shutil,json
    from core.training.relora_trainer import ReLoRATrainer
    from core.models.moss_image.relora import resume_path
    from core.training.base_trainer import _checkpoint_member_files,_list_checkpoint_entries
    if parent:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=True)
    else:saved_components(tmp_path)
    def owner(folder,resume=None,rank=2):
        return ReLoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
            relora_merge_every=3 if rejection=='wrong_recipe' and resume else 2,restart_warmup_steps=1,lora_rank=rank,lora_alpha=4,
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
            resume_from_checkpoint=resume,train_config={'seed':17,'weight_dtype':'fp32','mixed_precision':False,**(repa_options or {}),**(depth_options or {})})
    items=[]
    for index in range(4):
        image=tmp_path/f'relora{index}.png';Image.new('RGB',(32,32),(80+index*30,60,40)).save(image)
        items.append(dict(image_path=str(image),caption='a cat',width=32,height=32))
    dataset=SimpleNamespace(unique_id='moss-postmerge',dataset_root=tmp_path,items=items,reload_for_epoch=lambda **kwargs:None)
    def train(trainer,resume=None):
        trainer.train([dataset],num_epochs=2,total_steps=5,batch_size=1,save_every_n_steps=3,
            max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4,sample_every_n_steps=0,sample_prompts=[],
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',
            text_encoding_mode='swap_onthefly',resume_from_checkpoint=resume)
    baseline=owner(tmp_path/'baseline'/'run')
    frozen_parent={key:value.clone() for key,value in baseline.transformer.parent_token_io.state_dict().items()} if parent else {}
    train(baseline)
    if parent:assert all(torch.equal(value.cpu(),baseline.transformer.parent_token_io.state_dict()[key].cpu()) for key,value in frozen_parent.items())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    stem='run_step_000003'
    for file in baseline.output_dir.glob(stem+'*'):shutil.copy2(file,destination/file.name)
    checkpoint=destination/(stem+'.safetensors')
    assert resume_path(checkpoint) in _checkpoint_member_files(checkpoint)
    assert resume_path(checkpoint) not in _list_checkpoint_entries(destination)
    if rejection=='missing':resume_path(checkpoint).unlink()
    if rejection in ('wrong_base','wrong_parent_io'):
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        from safetensors.torch import load_file
        from safetensors import safe_open
        values=load_file(str(path))
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        key='parent_token_io.features.fine_input.weight' if rejection=='wrong_parent_io' else next(key for key in values if values[key].is_floating_point())
        values[key].add_(.01)
        save_file(values,str(path),metadata=metadata)
    if rejection=='wrong_artifact':
        from safetensors import safe_open
        from safetensors.torch import load_file
        values=load_file(str(checkpoint))
        with safe_open(str(checkpoint),framework='pt') as handle:metadata=handle.metadata()
        values[next(key for key in values if key.endswith('lora_down.weight'))].add_(.01)
        save_file(values,str(checkpoint),metadata=metadata)
    if rejection in ('wrong_state','zero_state'):
        path=destination/(stem+'_state.json');values=json.loads(path.read_text());values['merge_count']=99 if rejection=='wrong_state' else 0
        path.write_text(json.dumps(values))
    if rejection:
        with pytest.raises((ValueError,RuntimeError)):
            resumed=owner(destination,'latest',rank=3 if rejection=='wrong_rank' else 2)
            train(resumed,'latest')
        return
    resumed=owner(destination,'latest');train(resumed,'latest')
    assert resumed.merge_count==baseline.merge_count==2
    assert len(resumed._moss_relora_history)==2
    for key,value in baseline.transformer.state_dict().items():
        torch.testing.assert_close(value.cpu(),resumed.transformer.state_dict()[key].cpu(),atol=1e-6,rtol=1e-6)
    assert resumed.lr_scheduler.last_epoch==baseline.lr_scheduler.last_epoch
    assert baseline.optimizer.state_dict()['state']
    for index,state in baseline.optimizer.state_dict()['state'].items():
        for key,value in state.items():
            actual=resumed.optimizer.state_dict()['state'][index][key]
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value.cpu(),actual.cpu(),atol=1e-6,rtol=1e-6)
            else:assert value==actual

def test_bridge_only_lora_owns_caption_bridge(tmp_path):
    saved_components(tmp_path)
    owner=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        lora_rank=2,lora_alpha=2,weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
        train_unet=False,train_config={'seed':17,'train_adapter':True})
    assert owner.lora_layers
    assert all('text_embedder' in name for name in owner.lora_layers)
    groups=owner.setup_trainable_parameters()
    assert groups and all(group['component']=='adapter' for group in groups)
    image=tmp_path/'bridge.png';Image.new('RGB',(32,32),(120,80,60)).save(image)
    dataset=SimpleNamespace(unique_id='moss-bridge',dataset_root=tmp_path,
        items=[dict(image_path=str(image),caption='a cat',width=32,height=32)],reload_for_epoch=lambda **kwargs:None)
    initial={key:value.clone() for key,value in owner.transformer.state_dict().items()}
    owner.train([dataset],num_epochs=1,total_steps=1,batch_size=1,sample_every_n_steps=0,sample_prompts=[],
        save_every_n_steps=1,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly')
    changed=[key for key,value in owner.transformer.state_dict().items() if not torch.equal(value,initial[key])]
    assert changed and all(key.startswith('text_embedder.') for key in changed)


def test_public_control_equipped_unet_http_and_yaml(tmp_path,monkeypatch):
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',unet=True)


def test_public_control_equipped_parent_http_and_yaml(tmp_path,monkeypatch):
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',unet=True,parent=True)


def test_public_lora_equipped_parent_http_and_yaml(tmp_path,monkeypatch):
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',unet=True,parent=True)
