"""CPU normal-equation oracles and held-out isolation for plain MOSS IO."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.native_io_calibration import RidgeProjection,calibrate,prediction
from moss_image_native_io_test import source


def cases(model,seed,count=2):
    generator=torch.Generator().manual_seed(seed);channels=model.vae_latent_bridge.declaration['new_channels']*4
    return [dict(state=torch.randn(2,channels,4,6,generator=generator),timestep=torch.tensor([200.,750.]),
        text=torch.randn(2,5,model.config.text_dim,generator=generator),mask=torch.tensor([[1,1,1,1,1],[1,1,0,0,0]])) for _ in range(count)]


@pytest.mark.parametrize('bias',[False,True])
def test_ridge_matches_independent_augmented_normal_equations(bias):
    generator=torch.Generator().manual_seed(93)
    x=torch.randn(31,4,generator=generator,dtype=torch.float64);y=torch.randn(31,3,generator=generator,dtype=torch.float64)
    fit=RidgeProjection(bias=bias);fit.add(x[:17],y[:17]);fit.add(x[17:],y[17:])
    design=torch.cat((x,torch.ones(31,1,dtype=x.dtype)),1) if bias else x
    regularizer=torch.eye(design.shape[1],dtype=x.dtype)
    if bias:regularizer[-1,-1]=0
    expected=torch.linalg.solve(design.T@design+.03*(x.square().sum(0).mean())*regularizer,design.T@y).T
    torch.testing.assert_close(fit.finish(.03),expected,atol=1e-13,rtol=1e-13)
    assert fit.rows==31


@pytest.mark.parametrize('ridge',[0,-1,True,float('nan'),float('inf'),2])
def test_invalid_ridge(ridge):
    fit=RidgeProjection();fit.add(torch.ones(3,2),torch.ones(3,4))
    with pytest.raises(ValueError):fit.finish(ridge)


@pytest.mark.parametrize('gaussian',[False,True])
@pytest.mark.parametrize('summary',[False,True])
def test_real_calibration_has_heldout_independence_and_clean_hooks(gaussian,summary):
    model=source(3,5,gaussian)
    if summary:
        from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,2).eval()
        with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    second=deepcopy(model);training=cases(model,18);validation=cases(model,21,1);alternative=cases(model,27,1)
    with torch.no_grad():teacher=prediction(model,validation[0]).clone()
    shared={name:p for name,p in model.named_parameters() if name.startswith('layers.')}
    rng=torch.get_rng_state().clone();report=calibrate(model,training,validation,ridge=.01)
    other=calibrate(second,training,alternative,ridge=.01)
    assert torch.equal(rng,torch.get_rng_state())
    for name,value in model.state_dict().items():assert torch.equal(value,second.state_dict()[name]),name
    assert report['calibration']['input_rows']==report['calibration']['output_rows']==96
    assert report['calibration']['global_rows']==(96 if summary else 0)
    assert report['calibration']['training_cases']==2 and report['calibration']['validation_cases']==1
    assert all(dict(model.named_parameters())[name] is p for name,p in shared.items())
    with torch.no_grad():actual=prediction(model,validation[0]).double();target=teacher.double()
    expected=float((actual-target).square().mean())
    assert report['calibration']['validation_fitted']['mse']==pytest.approx(expected)
    assert report['calibration']['quality_acceptance']=='not-established'
    for module in (model,second):
        assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in module.modules())
        assert not any(p.grad is not None for p in module.parameters())


@pytest.mark.parametrize('stop',[2,6,8])
@pytest.mark.parametrize('summary',[False,True])
def test_invalid_or_cancelled_capture_preserves_source_and_removes_hooks(stop,summary):
    model=source(5,3) if summary else source()
    if summary:
        from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,2).eval()
        with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    config=dict(model.config);parameters=dict(model.named_parameters());pair=model.vae_latent_bridge
    training=cases(model,8);before={name:value.clone() for name,value in model.state_dict().items()}
    with pytest.raises(ValueError):calibrate(model,training,[training[0]],ridge=.01)
    calls=[]
    def cancel():
        calls.append(1)
        if len(calls)==stop:raise RuntimeError('cancel')
    with pytest.raises(RuntimeError,match='cancel'):calibrate(model,training,cases(model,9,1),ridge=.01,cancel_check=cancel)
    for name,value in model.state_dict().items():assert torch.equal(value,before[name])
    assert not any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules())
    assert model.vae_latent_bridge is pair and dict(model.config)==config
    assert all(dict(model.named_parameters())[name] is value for name,value in parameters.items())
    assert not hasattr(model,'_native_codec_io')


@pytest.mark.parametrize('bundle',[False,True])
def test_manifest_real_codec_export_generation_and_training(tmp_path,monkeypatch,bundle):
    import json,hashlib,subprocess,sys,os
    from pathlib import Path
    from PIL import Image
    from safetensors import safe_open
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.models.moss_image.loader import load_components
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import target_codec,dataset
    original_model=package(tmp_path)
    if bundle:
        from core.models.moss_image.model import MOSSImageTransformer
        from core.models.moss_image.residual_unet import native_config
        from safetensors.torch import save_file
        config=dict(native_config(original_model),dim=256,ffn_dim=256,num_heads=4)
        original_model=MOSSImageTransformer(**config);root=tmp_path/'base'/'transformer'
        (root/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(original_model.state_dict(),str(root/'diffusion_pytorch_model.safetensors'))
    target=target_codec(tmp_path,2,1);data=dataset(tmp_path)
    base=dict(device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False)
    owner=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'source'),**base,
        train_config=dict(seed=17,bundle_vae=bundle,vae_swap_channel_policy='legacy',vae_swap_token_policy='target_native',
            vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    options=dict(num_epochs=3,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    owner.train([data],**options)
    original=tmp_path/'source'/'source_step_000001.safetensors';identity=hashlib.sha256(original.read_bytes()).hexdigest()
    Image.new('RGB',(32,32),(31,80,150)).save(tmp_path/'train.png')
    Image.new('RGB',(32,32),(110,30,51)).save(tmp_path/'validation.png')
    value=dict(version=1,seed=99,width=32,height=32,max_sequence_length=12,sigmas=[.2,.7],cases=[
        dict(image='train.png',prompt='a cat',split='train'),dict(image='validation.png',prompt='a dog',split='validation')])
    manifest=tmp_path/'calibration.json';manifest.write_text(json.dumps(value),encoding='utf-8')
    if bundle:
        command=[sys.executable,'tools/convert_moss_image_native_io.py',str(original),str(tmp_path/'fitted'),
            '--calibration-manifest',str(manifest),'--ridge','0.01']
        run=subprocess.run(command,cwd=Path(__file__).resolve().parents[2],capture_output=True,encoding='utf-8',
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),timeout=180)
        assert run.returncode==0,run.stdout+'\n'+run.stderr
        result=json.loads(run.stdout[run.stdout.rfind('\n{')+1:])
        migrated=Path(result['checkpoint'])
    else:migrated,_=export_checkpoint(original,tmp_path/'fitted',calibration_manifest=manifest,ridge=.01)
    from core.models.common.single_file_format import read_metadata
    report=json.loads(read_metadata(str(migrated))['moss_native_io_migration'])['calibration']
    assert report['training_cases']==report['validation_cases']==2
    assert report['data']['seed']==99 and report['data']['posterior']=='mode'
    assert report['data']['cases'][0]['pixel_sha256']!=report['data']['cases'][1]['pixel_sha256']
    assert report['validation_fitted']['mse']>=0
    loaded=load_components(migrated,torch_dtype=torch.float32)
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='fitted',source_type='checkpoint',source=str(migrated))
    request=params(width=32,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    receipt=request['moss_image_actual']['provenance']['native_codec_io']['calibration']
    assert receipt['manifest_sha256']==report['data']['manifest_sha256']
    assert receipt['measurement_stage']=='migration_initialization'
    from utils import image_utils
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='fitted.png')
    with Image.open(tmp_path/name) as saved:
        assert json.loads(saved.info['moss_image_actual'])['provenance']['native_codec_io']['calibration']==receipt
    assert images[0].size==(32,32)
    config=dict(seed=18,bundle_vae=bundle,vae_swap_io_lr_factor=3.,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    learner=FullParameterTrainer(model_path=str(migrated),output_dir=str(tmp_path/'learn'),train_config=config,**base)
    learner.train([data],**options)
    resumed=FullParameterTrainer(model_path=str(migrated),output_dir=str(tmp_path/'learn'),train_config=config,resume_from_checkpoint='latest',**base)
    resumed.train([data],**dict(options,total_steps=2,resume_from_checkpoint='latest'))
    continuous=FullParameterTrainer(model_path=str(migrated),output_dir=str(tmp_path/'continuous'),train_config=config,**base)
    continuous.train([data],**dict(options,total_steps=2))
    for name,tensor in continuous.transformer.state_dict().items():assert torch.equal(tensor.cpu(),resumed.transformer.state_dict()[name].cpu()),name
    saved_parts=load_components(tmp_path/'learn'/'learn_step_000002.safetensors',torch_dtype=torch.float32)
    assert saved_parts['provenance']['native_codec_io']['calibration']==receipt
    if bundle:
        from core.training.moss_full_export import export_moss_full_checkpoint
        from core.adapters import count_quantized_linears
        packed=export_moss_full_checkpoint(migrated,migrated.parent)
        packed_parts=load_components(packed,torch_dtype=torch.float32)
        assert count_quantized_linears(packed_parts['transformer'])>0
        assert packed_parts['provenance']['native_codec_io']['calibration']==receipt
        packed_source=export_moss_full_checkpoint(original,original.parent)
        packed_fit,packed_report=export_checkpoint(packed_source,tmp_path/'packed_input_fit',calibration_manifest=manifest,ridge=.01)
        from_packed=load_components(packed_fit,torch_dtype=torch.float32)
        assert count_quantized_linears(from_packed['transformer'])>0
        assert from_packed['provenance']['native_codec_io']['calibration']['manifest_sha256']==receipt['manifest_sha256']
        assert packed_report['calibration']['validation_fitted']['mse']>=0
    assert hashlib.sha256(original.read_bytes()).hexdigest()==identity
    bad=dict(value,cases=[value['cases'][0],dict(value['cases'][1],image='train.png')])
    manifest.write_text(json.dumps(bad),encoding='utf-8')
    with pytest.raises(ValueError,match='overlap'):export_checkpoint(original,tmp_path/'bad',calibration_manifest=manifest,ridge=.01)
    assert not (tmp_path/'bad').exists()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation',['version','seed','width','sigmas','repeat_sigma','length','split','extra','no_validation','pixels_overlap'])
def test_manifest_validation_happens_before_encoding(tmp_path,monkeypatch,mutation):
    import json
    from PIL import Image,PngImagePlugin
    from core.models.moss_image.native_io_calibration import prepare_cases
    import core.models.moss_image.conditioning as conditioning
    from types import SimpleNamespace
    Image.new('RGB',(32,32),'red').save(tmp_path/'train.png')
    Image.new('RGB',(32,32),'blue').save(tmp_path/'validation.png')
    value=dict(version=1,seed=9,width=32,height=32,max_sequence_length=12,sigmas=[.2,.7],cases=[
        dict(image='train.png',prompt='a cat',split='train'),dict(image='validation.png',prompt='a dog',split='validation')])
    if mutation=='version':value['version']=True
    elif mutation=='seed':value['seed']=True
    elif mutation=='width':value['width']=31
    elif mutation=='sigmas':value['sigmas']=[True]
    elif mutation=='repeat_sigma':value['sigmas']=[.2,.2]
    elif mutation=='length':value['max_sequence_length']=0
    elif mutation=='split':value['cases'][0]['split']='test'
    elif mutation=='extra':value['cases'][0]['unexpected']=1
    elif mutation=='no_validation':value['cases'][1]['split']='train'
    else:
        info=PngImagePlugin.PngInfo();info.add_text('different-bytes','same-pixels')
        Image.new('RGB',(32,32),'red').save(tmp_path/'validation.png',pnginfo=info)
    manifest=tmp_path/'plan.json';manifest.write_text(json.dumps(value),encoding='utf-8')
    calls=[]
    def forbidden(*args,**kwargs):calls.append(1);raise AssertionError('must reject before encoding')
    monkeypatch.setattr(conditioning,'encode_images',forbidden);monkeypatch.setattr(conditioning,'encode_prompts',forbidden)
    with pytest.raises(ValueError):prepare_cases(dict(vae=SimpleNamespace()),manifest)
    assert not calls


@pytest.mark.parametrize('mutation',['version','source','channels','nan','infinity','missing_metric','bad_manifest','wrong_cases'])
def test_migration_receipt_validation(mutation):
    import json
    from core.models.moss_image.native_io_conversion import migration_summary
    metrics=dict(mse=.1,relative_mse=.2,values=20,cases=1)
    record=dict(version=1,initialization='central-seed-approximate',from_channels=3,to_channels=5,source='C:/private/original.safetensors',
        optimizer='fresh-run-required',calibration=dict(format='moss-plain-io-ridge-v1',quality_acceptance='not-established',ridge=.01,
        training_cases=1,validation_cases=1,validation_seed=dict(metrics),validation_fitted=dict(metrics),data=dict(manifest_sha256='a'*64)))
    if mutation=='version':record['version']=True
    elif mutation=='source':record['source']=False
    elif mutation=='channels':record['to_channels']=True
    elif mutation=='nan':record['calibration']['validation_fitted']['mse']=float('nan')
    elif mutation=='infinity':record['calibration']['validation_fitted']['relative_mse']=float('inf')
    elif mutation=='missing_metric':record['calibration']['validation_fitted'].pop('relative_mse')
    elif mutation=='bad_manifest':record['calibration']['data']['manifest_sha256']='broken'
    else:record['calibration']['validation_fitted']['cases']=2
    with pytest.raises(ValueError):migration_summary(dict(moss_native_io_migration=json.dumps(record)))


def test_validation_only_preflight_and_export_cancellation_are_nonmutating(tmp_path):
    from core.models.moss_image.native_io_conversion import convert,export_checkpoint
    model=source();original={name:p for name,p in model.named_parameters()};config=dict(model.config)
    convert(model,validate_only=True)
    assert dict(model.config)==config
    assert all(dict(model.named_parameters())[key] is value for key,value in original.items())
    with pytest.raises(ValueError):convert(model,validate_only='false')
    with pytest.raises(RuntimeError,match='cancel'):
        export_checkpoint(tmp_path/'missing.safetensors',tmp_path/'output',cancel_check=lambda:(_ for _ in ()).throw(RuntimeError('cancel')))
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('native_model',[False,True])
def test_receipt_requires_actual_matching_native_codec(native_model):
    import json
    from core.models.moss_image.native_io_conversion import convert,restore_migration,migration_metadata,MIGRATION_KEY
    model=source();seed=source();report=convert(seed)
    if native_model:convert(model)
    record=dict(report,source='C:/private/old.safetensors',optimizer='fresh-run-required')
    if not native_model:
        with pytest.raises(ValueError):restore_migration(model,{MIGRATION_KEY:json.dumps(record)})
        assert not migration_metadata(model)
    else:
        restore_migration(model,{MIGRATION_KEY:json.dumps(record)})
        original=migration_metadata(model)
        wrong=dict(record,to_channels=record['to_channels']+1)
        with pytest.raises(ValueError):restore_migration(model,{MIGRATION_KEY:json.dumps(wrong)})
        assert migration_metadata(model)==original


@pytest.mark.parametrize('stage',['input','global','output'])
def test_destination_precision_overflow_rolls_back(stage,monkeypatch):
    from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
    model=source();model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,2).eval()
    before={name:value.clone() for name,value in model.state_dict().items()};original=dict(model.named_parameters())
    finish=RidgeProjection.finish;injected=[]
    def overflow(self,ridge):
        result=finish(self,ridge)
        selected=self.bias if stage=='input' else not self.bias and result.shape[0]==(12 if stage=='global' else 20)
        if selected:result[0,0]=torch.finfo(torch.float32).max*4;injected.append(1)
        return result
    monkeypatch.setattr(RidgeProjection,'finish',overflow)
    with pytest.raises(ValueError,match='overflow'):calibrate(model,cases(model,7),cases(model,8,1),ridge=.01)
    assert injected
    assert all(dict(model.named_parameters())[name] is value for name,value in original.items())
    for name,value in model.state_dict().items():assert torch.equal(value,before[name])
