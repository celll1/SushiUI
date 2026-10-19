"""Native-grid parent codec folding has an independent output/gradient oracle."""
from copy import deepcopy
import json
import pytest
import torch
from core.models.moss_image.native_io_conversion import convert,export_checkpoint,changed_parameter
from core.models.moss_image.residual_unet import restore_topology,native_config
from core.models.components.parent_grid import ParentGrid
from core.rewiring.spec import build_spec
from moss_image_native_io_test import source


def parent(model,factor,hybrid=False):
    spec=build_spec('moss_image',[dict(name='main',block_count=model.config.num_layers)],[],native_config(model),
        parent_grid=ParentGrid(16,16*factor).declaration())
    if hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(spec,{'main':model.config.dim})
    restore_topology(model,spec)
    with torch.no_grad():
        model.parent_token_io.features.fine_input.weight.normal_(std=.13)
        model.parent_token_io.features.phase.normal_(std=.17)
    return model


@pytest.mark.parametrize('factor',[2,3])
@pytest.mark.parametrize('old,new',[(3,5),(5,3),(4,4)])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('clean_bias',[False,True])
def test_central_parent_exact_output_and_trunk_input_gradient(factor,old,new,hybrid,clean_bias):
    torch.manual_seed(231);model=parent(source(old,new),factor,hybrid)
    with torch.no_grad():
        for layer in (model.vae_latent_bridge.input.projection,model.vae_latent_bridge.output.projection):
            center=layer.weight[:,:,1,1].clone();layer.weight.zero_();layer.weight[:,:,1,1].copy_(center)
        model.vae_latent_bridge.output.projection.bias.zero_()
        if not clean_bias:model.vae_latent_bridge.input.projection.bias.zero_()
    original=deepcopy(model);restore_topology(original,deepcopy(original._residual_unet_spec));parameters=dict(model.named_parameters());rng=torch.get_rng_state().clone()
    receipt=convert(model)
    assert torch.equal(rng,torch.get_rng_state())
    assert receipt['structure']['weights']=='hidden-unchanged-parent-folded'
    assert receipt['structure']['parent_io']['factor']==factor
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items() if not changed_parameter(k))
    assert model.parent_token_io.features.fine_input.in_features==new
    x=torch.randn(2,new*4,4,6,requires_grad=True);other=x.detach().clone().requires_grad_()
    time=torch.zeros(2) if clean_bias else torch.tensor([250.,700.]);text=torch.randn(2,5,16)
    expected=original(other,time,text).sample;actual=model(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
    expected.square().mean().backward();actual.square().mean().backward()
    torch.testing.assert_close(x.grad,other.grad,atol=2e-7,rtol=5e-4)
    for label,value in model.layers.named_parameters():
        torch.testing.assert_close(value.grad,dict(original.layers.named_parameters())[label].grad,atol=3e-7,rtol=6e-4)
    assert model.parent_token_io.features.fine_input.weight.grad.abs().sum()>0
    assert model.parent_token_io.features.phase.grad.abs().sum()>0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('factor',[2,3])
@pytest.mark.parametrize('refiner',[False,True])
def test_saved_parent_codec_export_training_reload_generation(tmp_path,factor,refiner):
    from moss_image_native_io_api_test import legacy
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    path=legacy(tmp_path);probe=load_components(path,torch_dtype=torch.float32)['transformer']
    parent(probe,factor,True)
    cfg=dict(seed=51,bundle_vae=True,dit_rewiring_mode='configure',dit_rewiring_spec=probe._residual_unet_spec,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if refiner:cfg.update(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='joint')
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'parent'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=cfg)
    with torch.no_grad():
        owner.transformer.parent_token_io.features.fine_input.weight.normal_(std=.1)
        owner.transformer.parent_token_io.features.phase.normal_(std=.1)
    owner.transformer.eval();saved=owner.adapter.write_checkpoint(1,0,tmp_path/'parent.safetensors')
    converted,receipt=export_checkpoint(saved,tmp_path/'plain')
    parts=load_components(converted,torch_dtype=torch.float32)
    assert parts['provenance']['native_codec_io']['structure']['parent_io']['factor']==factor
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='parent-native',source_type='checkpoint',source=str(converted))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=3.))
    assert images[0].size==(32,32)
    trainer=FullParameterTrainer(model_path=str(converted),output_dir=str(tmp_path/'trained'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=91,bundle_vae=True))
    before=trainer.transformer.parent_token_io.features.fine_input.weight.detach().clone()
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    assert not torch.equal(before,trainer.transformer.parent_token_io.features.fine_input.weight)
    final=load_components(trainer.output_dir/'trained_step_000002.safetensors',torch_dtype=torch.float32)
    assert final['transformer'].parent_token_io.features.fine_input.in_features==parts['transformer'].config.latent_channels//4
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['nonfinite','undeclared','wrong_width'])
def test_parent_refusal_preserves_parameters_and_hooks(failure):
    from core.models.moss_image.native_io_calibration import calibrate
    model=parent(source(),2)
    if failure=='nonfinite':
        with torch.no_grad():model.parent_token_io.features.phase[0,0]=float('inf')
    elif failure=='undeclared':model._residual_unet_spec=None
    elif failure=='wrong_width':model.parent_token_io.features.fine_input=torch.nn.Linear(9,model.config.dim,bias=False)
    params=dict(model.named_parameters());hooks=tuple(model._parent_grid_hooks);config=model._internal_dict
    with pytest.raises(ValueError):
        convert(model)
    assert model._internal_dict is config and tuple(model._parent_grid_hooks)==hooks
    assert all(dict(model.named_parameters())[k] is v for k,v in params.items())


@pytest.mark.parametrize('factor',[2,3])
def test_phase_readout_regression_has_independent_projection_oracle(factor):
    from core.models.moss_image.native_io_parent import regression_rows
    model=parent(source(),factor);module=model.parent_token_io
    b,h,w,d=2,4,6,model.config.dim
    fh,fw=module.grid.shape(h,w)
    features=torch.randn(b,fh*fw,d)
    target=torch.randn(b,5*4,h,w)
    head=dict(shape=(h,w,fh,fw,1))
    design,expected=regression_rows(module,features,head,target)
    weights=torch.randn(5,4*d)
    actual=torch.nn.functional.linear(design,weights)
    raw=torch.nn.functional.linear(features,weights.reshape(5,4,d).flatten(0,1))
    oracle=module.readout(raw,head).reshape(b,h*w,5,4).transpose(2,3)
    torch.testing.assert_close(actual,oracle,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(expected,target.flatten(2).transpose(1,2).reshape(b,h*w,5,4).transpose(2,3))


@pytest.mark.parametrize('factor',[2,3])
def test_parent_calibration_and_failure_restore_exact_parameters(factor):
    from core.models.moss_image.native_io_calibration import calibrate,prediction
    from moss_image_native_io_structure_test import cases
    model=parent(source(),factor,True)
    training,validation=cases(model,19),cases(model,31)
    before=dict(model.named_parameters());values={k:v.detach().clone() for k,v in before.items()}
    config=model._internal_dict;spec=model._residual_unet_spec
    def cancel(event):
        if event['phase']=='validation_fitted':raise RuntimeError('cancel parent fit')
    with pytest.raises(RuntimeError,match='cancel parent fit'):calibrate(model,training,validation,ridge=.01,progress=cancel)
    assert model._internal_dict is config and model._residual_unet_spec is spec
    assert all(dict(model.named_parameters())[k] is v for k,v in before.items())
    assert all(torch.equal(model.state_dict()[k],v) for k,v in values.items())
    assert len(model._parent_grid_hooks)==5
    assert all(torch.isfinite(prediction(model,item)).all() for item in validation)
    report=calibrate(model,training,validation,ridge=.01)
    assert report['calibration']['output_rows']==sum(item['state'].shape[0]*item['state'].shape[-2]*item['state'].shape[-1]*4 for item in training)
    assert report['structure']['parent_io']['factor']==factor
    assert all(torch.isfinite(prediction(model,item)).all() for item in validation)
    assert len(model._parent_grid_hooks)==5


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_parent_shared_optimizer_resets_folded_fine_and_phase(tmp_path,algorithm):
    from moss_image_native_io_api_test import legacy
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    from core.models.moss_image.optimizer_warmstart import FILENAME,apply,name
    from moss_image_optimizer_warmstart_test import owner as seeded_owner
    path=legacy(tmp_path);probe=load_components(path,torch_dtype=torch.float32)['transformer'];parent(probe,2,True)
    config=dict(seed=19,bundle_vae=True,optimizer=algorithm,dit_rewiring_mode='configure',dit_rewiring_spec=probe._residual_unet_spec)
    trainer=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'parent_run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=config)
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',optimizer_type=algorithm)
    checkpoint=trainer.output_dir/'parent_run_step_000002.safetensors'
    converted,report=export_checkpoint(checkpoint,tmp_path/'seeded',optimizer_state='shared')
    seed=converted.parent/FILENAME;payload=torch.load(seed,map_location='cpu',weights_only=True)
    assert not any(k.startswith('parent_token_io.features.') or k.startswith('transformer.parent_token_io.features.') for k in payload['entries'])
    target=seeded_owner(converted,tmp_path/'target',seed,algorithm)
    target.setup_optimizer(algorithm,'constant',4);apply(target)
    assert target.optimizer.state
    assert target.transformer.parent_token_io.features.fine_input.weight not in target.optimizer.state
    assert target.transformer.parent_token_io.features.phase not in target.optimizer.state
    assert not torch.cuda.is_initialized()


from moss_image_native_io_api_test import api

@pytest.mark.parametrize('calibrated',[False,True])
def test_public_parent_worker_generation(tmp_path,api,calibrated):
    import asyncio
    from PIL import Image
    from moss_image_native_io_structure_test import equipped
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_native_io_api_test import wait
    from database.models import TrainingRun
    source=equipped(tmp_path,'flat',False);probe=load_components(source,torch_dtype=torch.float32)['transformer'];parent(probe,3,True)
    trainer=FullParameterTrainer(model_path=str(source),output_dir=str(tmp_path/'public'/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=73,bundle_vae=True,latent_refiner='attach',latent_refiner_width=6,
            dit_rewiring_mode='configure',dit_rewiring_spec=probe._residual_unet_spec))
    from moss_image_vae_swap_test import dataset
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    saved=trainer.output_dir/'run_step_000002.safetensors'
    request,factory=api
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(saved.parent);db.commit()
    body=dict(checkpoint=saved.name,cpu_threads=1)
    if calibrated:
        Image.new('RGB',(32,32),'red').save(tmp_path/'train.png');Image.new('RGB',(32,32),'blue').save(tmp_path/'valid.png')
        manifest=tmp_path/'plan.json';manifest.write_text(json.dumps(dict(version=1,seed=31,width=32,height=32,
            max_sequence_length=12,sigmas=[.3,.7],cases=[dict(image='train.png',prompt='a cat',split='train'),
            dict(image='valid.png',prompt='a dog',split='validation')])),encoding='utf-8')
        body.update(calibration_manifest=str(manifest),ridge=.01)
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=body)
        assert response.status_code==202,response.text
        return await wait(request)
    result=asyncio.run(execute());assert result['state']=='completed',result
    assert result['cuda_initialized'] is False
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['provenance']['native_codec_io']['structure']['parent_io']['factor']==3
    assert bool(parts['provenance']['native_codec_io'].get('calibration'))==calibrated


@pytest.mark.parametrize('field,value',[('factor',9),('from_channels',1),('width',7),('bias','unknown'),('format','future')])
def test_parent_receipt_refuses_drift(field,value):
    from core.models.moss_image.native_io_structure import read
    model=parent(source(),2);record=convert(model)['structure']
    record['parent_io'][field]=value
    with pytest.raises(ValueError):read(record)


@pytest.mark.parametrize('ratio',[(1,2),(2,3)])
def test_rational_parent_native_conversion_output_and_gradient(ratio):
    model=source()
    spec=build_spec('moss_image',[dict(name='main',block_count=model.config.num_layers)],[],native_config(model),
        parent_grid=ParentGrid(16*ratio[1],16*ratio[0]).declaration())
    restore_topology(model,spec)
    with torch.no_grad():
        model.parent_token_io.features.fine_input.weight.normal_(std=.1)
        model.parent_token_io.features.phase.normal_(std=.1)
        for layer in (model.vae_latent_bridge.input.projection,model.vae_latent_bridge.output.projection):
            center=layer.weight[:,:,1,1].clone();layer.weight.zero_();layer.weight[:,:,1,1].copy_(center);layer.bias.zero_()
    original=deepcopy(model);restore_topology(original,deepcopy(original._residual_unet_spec))
    convert(model)
    state=torch.randn(1,20,6,6,requires_grad=True);reference=state.detach().clone().requires_grad_();text=torch.randn(1,4,16)
    actual=model(state,torch.tensor([400.]),text).sample;expected=original(reference,torch.tensor([400.]),text).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(state.grad,reference.grad,atol=3e-7,rtol=6e-4)
