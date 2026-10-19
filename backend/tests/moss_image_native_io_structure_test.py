"""Saved U-Net/refiner migration preserves learned parameters and calibration boundaries."""
from copy import deepcopy
import hashlib
import json
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import convert,export_checkpoint,changed_parameter,migration_summary
from core.models.moss_image.native_io_calibration import calibrate,prediction
from core.models.moss_image.residual_unet import restore_topology,native_config
from moss_image_native_io_api_test import legacy
from moss_image_training_public_test import topology


def equipped(root,layout,refiner,*,public=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    root.mkdir(parents=True,exist_ok=True);path=legacy(root)
    config=dict(seed=43,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if layout!='flat':
        model=load_components(path,torch_dtype=torch.float32)['transformer'];spec=topology(model,preserve=layout=='gated')
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':model.config.dim})
        config.update(dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    if refiner:config.update(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='joint')
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(root/'public'/'run' if public else root/'equipped'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    model=owner.transformer
    with torch.no_grad():
        for name,parameter in model.named_parameters():
            if name.startswith(('rewiring_modules.','rewiring_preservation.','latent_detail_refiner.')):parameter.normal_(std=.07)
    model.zero_grad(set_to_none=True);model.eval()
    if public:
        from moss_image_vae_swap_test import dataset
        owner.train([dataset(root)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
        return owner.output_dir/'run_step_000002.safetensors'
    path=owner.adapter.write_checkpoint(2,0,root/'equipped.safetensors')
    return path


def cases(model,seed):
    generator=torch.Generator().manual_seed(seed)
    channels=model.vae_latent_bridge.declaration['new_channels']*4
    return [dict(state=torch.randn(1,channels,4,6,generator=generator),timestep=torch.tensor([300.+index*200]),
        text=torch.randn(1,5,model.config.text_dim,generator=generator),mask=None) for index in range(2)]


@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
@pytest.mark.parametrize('refiner',[False,True])
def test_saved_structure_export_reload_and_generation(tmp_path,layout,refiner):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source=equipped(tmp_path,layout,refiner);before=hashlib.sha256(source.read_bytes()).hexdigest()
    original=load_components(source,torch_dtype=torch.float32)['transformer']
    shared={name:value.clone() for name,value in original.state_dict().items() if not changed_parameter(name)}
    topology_before=deepcopy(getattr(original,'_residual_unet_spec',None))
    result,receipt=export_checkpoint(source,tmp_path/'converted')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    parts=load_components(result,torch_dtype=torch.float32);model=parts['transformer']
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in shared.items())
    assert not hasattr(model,'vae_latent_bridge')
    if layout!='flat':
        new=model._residual_unet_spec
        assert dict(topology_before,base_config_sha256=new['base_config_sha256'])==new
        assert receipt['structure']['weights']=='unchanged'
    if refiner:
        assert model.latent_detail_refiner.spec.grid.source_identity==model.latent_detail_refiner.spec.grid.target_identity
        assert model.latent_detail_refiner.spec!=original.latent_detail_refiner.spec
        assert model.local_refiner_saved_mode=='joint'
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='structure-conversion',source_type='checkpoint',source=str(result))
    request=params(width=32,height=32,cfg_scale=3.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32)
    if layout!='flat' or refiner:assert request['moss_image_actual']['provenance']['native_codec_io']['structure']['weights']=='unchanged'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('layout',['residual','gated','hybrid'])
@pytest.mark.parametrize('refiner',[False,True])
def test_calibration_retains_parameters_and_uses_base_target(monkeypatch,tmp_path,layout,refiner):
    from core.models.moss_image.native_io_calibration import RidgeProjection,rows
    source=equipped(tmp_path,layout,refiner);model=load_components(source,torch_dtype=torch.float32)['transformer']
    training=cases(model,89);validation=cases(model,97)
    base=[prediction(model,item,base_only=True).detach().clone() for item in training]
    if refiner:assert any(not torch.equal(value,prediction(model,item)) for item,value in zip(training,base))
    prior={name:parameter for name,parameter in model.named_parameters() if not changed_parameter(name)}
    weights={name:parameter.clone() for name,parameter in prior.items()};phase=[];targets=[]
    old=RidgeProjection.add
    def capture(self,features,target):
        if phase[-1]=='readout_capture':targets.append(target.detach().clone())
        return old(self,features,target)
    monkeypatch.setattr(RidgeProjection,'add',capture)
    report=calibrate(model,training,validation,ridge=.01,progress=lambda event:phase.append(event['phase']))
    assert len(targets)==len(base)
    for expected,actual in zip(base,targets):assert torch.equal(rows(expected),actual)
    assert all(dict(model.named_parameters())[name] is parameter for name,parameter in prior.items())
    assert all(torch.equal(value,dict(model.named_parameters())[name]) for name,value in weights.items())
    assert report['structure']['weights']=='unchanged'
    assert all(torch.isfinite(prediction(model,item)).all() for item in validation)


@pytest.mark.parametrize('phase',['validation_central','readout_fit','validation_fitted'])
def test_cancel_after_structure_rebase_restores_every_identity(tmp_path,phase):
    source=equipped(tmp_path,'hybrid',True);model=load_components(source,torch_dtype=torch.float32)['transformer']
    before=deepcopy(model.state_dict());parameters=dict(model.named_parameters());config=model._internal_dict
    spec=model._residual_unet_spec;hybrid=model.rewiring_modules.declaration;manifest=model.local_refiner_manifest;refiner_spec=model.latent_detail_refiner.spec
    def cancel(event):
        if event['phase']==phase:raise RuntimeError('cancel calibrated structure')
    with pytest.raises(RuntimeError,match='cancel calibrated structure'):
        calibrate(model,cases(model,23),cases(model,37),ridge=.01,progress=cancel)
    assert model._internal_dict is config and model._residual_unet_spec is spec
    assert model.rewiring_modules.declaration is hybrid
    assert model.local_refiner_manifest is manifest and model.latent_detail_refiner.spec is refiner_spec
    assert all(dict(model.named_parameters())[name] is parameter for name,parameter in parameters.items())
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in before.items())
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules())
    assert not hasattr(model,'_native_codec_io')


def test_resized_refiner_history_is_archived_without_rewriting_past_hashes(tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    source=equipped(tmp_path,'hybrid',True)
    owner=FullParameterTrainer(model_path=str(source),output_dir=str(tmp_path/'resized'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=11,bundle_vae=True,latent_refiner='inherit',latent_refiner_width=8))
    model=owner.transformer;model.eval();original=deepcopy(model.local_refiner_manifest)
    assert original['resizes']
    weights={name:value.clone() for name,value in model.latent_detail_refiner.state_dict().items()}
    path=owner.adapter.write_checkpoint(2,0,tmp_path/'resized.safetensors')
    result,receipt=export_checkpoint(path,tmp_path/'resized_plain')
    loaded=load_components(result,torch_dtype=torch.float32)['transformer']
    assert receipt['structure']['source_refiner']==json.loads(json.dumps(original))
    assert 'resizes' not in loaded.local_refiner_manifest
    assert all(torch.equal(value,loaded.latent_detail_refiner.state_dict()[name]) for name,value in weights.items())
    assert loaded.latent_detail_refiner.spec.width==8


@pytest.mark.parametrize('corruption',['topology','config','normalization','history'])
def test_structure_receipt_refuses_changed_hidden_contract(tmp_path,corruption):
    from core.models.moss_image.native_io_structure import read
    source=equipped(tmp_path,'hybrid',True)
    model=load_components(source,torch_dtype=torch.float32)['transformer'];receipt=convert(model)['structure']
    changed=deepcopy(receipt)
    if corruption=='topology':changed['target_topology']['regions'][0]['down_factor']=[1,1]
    elif corruption=='config':changed['target_config']['ffn_dim']+=32
    elif corruption=='normalization':changed['target_refiner']['entries'][0]['spec']['grid']['normalization']='changed'
    else:changed['source_refiner']['resizes']=[{}]
    with pytest.raises((ValueError,KeyError,TypeError)):read(changed)


from moss_image_native_io_api_test import api

@pytest.mark.parametrize('calibrated',[False,True])
def test_public_saved_hybrid_refiner_worker(tmp_path,api,calibrated):
    import asyncio
    from PIL import Image
    from moss_image_native_io_api_test import wait
    request,factory=api;source=equipped(tmp_path,'hybrid',True,public=True)
    from database.models import TrainingRun
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(source.parent);db.commit()
    before=hashlib.sha256(source.read_bytes()).hexdigest();body=dict(checkpoint=source.name,cpu_threads=1)
    if calibrated:
        Image.new('RGB',(32,32),'red').save(tmp_path/'train.png');Image.new('RGB',(32,32),'blue').save(tmp_path/'valid.png')
        manifest=tmp_path/'plan.json';manifest.write_text(json.dumps(dict(version=1,seed=83,width=32,height=32,
            max_sequence_length=12,sigmas=[.3,.7],cases=[dict(image='train.png',prompt='a cat',split='train'),
            dict(image='valid.png',prompt='a dog',split='validation')])),encoding='utf-8')
        body.update(calibration_manifest=str(manifest),ridge=.01)
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=body)
        assert response.status_code==202,response.text
        return await wait(request)
    result=asyncio.run(execute());assert result['state']=='completed',result
    assert result['cuda_initialized'] is False and hashlib.sha256(source.read_bytes()).hexdigest()==before
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['provenance']['native_codec_io']['structure']['weights']=='unchanged'
    assert bool(parts['provenance']['native_codec_io'].get('calibration'))==calibrated
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('layout',['gated','hybrid'])
def test_converted_saved_refiner_full_qwen_ema_pending_continuation(tmp_path,layout):
    import shutil
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_codec_partition_test import dataset
    from moss_image_native_io_training_test import train,compare_state
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source=equipped(tmp_path/'source',layout,True)
    path,_=export_checkpoint(source,tmp_path/'converted');data=dataset(tmp_path/'data')
    config=dict(seed=29,bundle_vae=True,latent_refiner='inherit',optimizer='adamw',gradient_checkpointing=True,
        dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        train_text_encoder=True,text_encoder_lr=.0003,text_encoding_mode='onthefly_gpu',
        use_ema=True,ema_decay=.7,ema_update_every=1,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    def owner(folder,resume=None):
        return FullParameterTrainer(model_path=str(path),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,
            train_text_encoder=True,text_encoder_lr=.0003,train_config=config)
    baseline=owner(tmp_path/'baseline'/'run');train(baseline,data,total=6,mnt=2,gas=3,text_encoding_mode='onthefly_gpu')
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients']
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=owner(folder,'latest');train(restored,data,total=6,resume='latest',mnt=2,gas=3,text_encoding_mode='onthefly_gpu')
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    saved=load_components(folder/'run_step_000006.safetensors',torch_dtype=torch.float32)['transformer']
    compare_state(saved.state_dict(),restored.transformer.state_dict())


def test_packed_saved_hybrid_refiner_source_preserves_quantized_codes(tmp_path,monkeypatch):
    from moss_image_training_public_test import package
    import moss_image_training_public_test as public
    from safetensors.torch import save_file
    from core.models.moss_image.model import MOSSImageTransformer
    from core.training.moss_full_export import export_moss_full_checkpoint
    def wide(root):
        model=package(root);config=dict(native_config(model),dim=256,ffn_dim=256,num_heads=4)
        model=MOSSImageTransformer(**config);folder=root/'base'/'transformer'
        (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
        return model
    monkeypatch.setattr(public,'package',wide)
    source=equipped(tmp_path,'hybrid',True)
    packed=export_moss_full_checkpoint(source,source.parent)
    original=load_components(packed,torch_dtype=torch.float32)['transformer']
    codes={name:value.clone() for name,value in original.state_dict().items() if value.dtype==torch.int8}
    assert codes
    result,_=export_checkpoint(packed,tmp_path/'plain_packed')
    loaded=load_components(result,torch_dtype=torch.float32)['transformer']
    assert all(torch.equal(value,loaded.state_dict()[name]) for name,value in codes.items())
    state=torch.randn(1,4,4,6);text=torch.randn(1,5,256)
    with torch.no_grad():assert torch.isfinite(loaded(state,torch.tensor([400.]),text).sample).all()
