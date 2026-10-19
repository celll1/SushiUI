"""Parent conversion also retains learned nonempty U-Net regions."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.native_io_conversion import convert,export_checkpoint,changed_parameter
from core.models.moss_image.residual_unet import restore_topology,native_config
from core.models.components.parent_grid import ParentGrid
from core.rewiring.spec import build_spec,OPERATORS
from moss_image_native_io_test import source


def topology(model,factor,mode):
    spec=build_spec('moss_image',[dict(name='main',block_count=model.config.num_layers)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=min(3,model.config.num_layers-1),down_factor=[2,2],**OPERATORS)],
        native_config(model),parent_grid=ParentGrid(16,16*factor).declaration(),
        preserve_output='gated_teacher_v1' if mode=='gated' else None)
    if mode=='hybrid':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(spec,{'main':model.config.dim})
    return spec


@pytest.mark.parametrize('factor',[2,3])
@pytest.mark.parametrize('mode',['residual','hybrid'])
def test_nonempty_parent_region_exact_function_and_shared_gradients(factor,mode):
    torch.manual_seed(451);model=source()
    restore_topology(model,topology(model,factor,mode))
    with torch.no_grad():
        for label,value in model.named_parameters():
            if label.startswith(('parent_token_io.','rewiring_modules.','rewiring_preservation.')) and value.is_floating_point():value.normal_(std=.08)
        for layer in (model.vae_latent_bridge.input.projection,model.vae_latent_bridge.output.projection):
            center=layer.weight[:,:,1,1].clone();layer.weight.zero_();layer.weight[:,:,1,1].copy_(center);layer.bias.zero_()
    teacher=deepcopy(model);restore_topology(teacher,deepcopy(teacher._residual_unet_spec))
    parameters=dict(model.named_parameters());convert(model)
    assert model._residual_unet_spec['regions']
    state=torch.randn(1,20,4,6,requires_grad=True);other=state.detach().clone().requires_grad_();text=torch.randn(1,5,16)
    expected=teacher(other,torch.tensor([450.]),text).sample;actual=model(state,torch.tensor([450.]),text).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(state.grad,other.grad,atol=3e-7,rtol=7e-4)
    reference=dict(teacher.named_parameters())
    for label,value in model.named_parameters():
        if changed_parameter(label):continue
        assert value is parameters[label]
        if value.grad is None:assert reference[label].grad is None
        else:torch.testing.assert_close(value.grad,reference[label].grad,atol=3e-7,rtol=7e-4)


@pytest.mark.parametrize('factor',[2,3])
def test_nonempty_parent_hybrid_refiner_calibrated_checkpoint(tmp_path,factor):
    from moss_image_native_io_api_test import legacy
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from PIL import Image
    import json
    path=legacy(tmp_path);probe=load_components(path,torch_dtype=torch.float32)['transformer']
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'parent'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=97,bundle_vae=True,dit_rewiring_mode='configure',dit_rewiring_spec=topology(probe,factor,'hybrid'),
            latent_refiner='attach',latent_refiner_width=6))
    with torch.no_grad():
        for label,value in owner.transformer.named_parameters():
            if label.startswith(('parent_token_io.','rewiring_modules.','latent_detail_refiner.')) and value.is_floating_point():value.normal_(std=.05)
    owner.transformer.eval();saved=owner.adapter.write_checkpoint(1,0,tmp_path/'parent.safetensors')
    Image.new('RGB',(32,32),'red').save(tmp_path/'train.png');Image.new('RGB',(32,32),'blue').save(tmp_path/'valid.png')
    manifest=tmp_path/'plan.json';manifest.write_text(json.dumps(dict(version=1,seed=31,width=32,height=32,
        max_sequence_length=12,sigmas=[.3,.7],cases=[dict(image='train.png',prompt='a cat',split='train'),
        dict(image='valid.png',prompt='a dog',split='validation')])),encoding='utf-8')
    result,receipt=export_checkpoint(saved,tmp_path/'converted',calibration_manifest=manifest,ridge=.01)
    loaded=load_components(result,torch_dtype=torch.float32)['transformer']
    assert loaded._residual_unet_spec['regions'] and loaded._residual_unet_spec['method']=='hybrid_unet_ssdit'
    for label,value in owner.transformer.state_dict().items():
        if not changed_parameter(label):assert torch.equal(value,loaded.state_dict()[label])
    assert receipt['calibration']['validation_fitted']['mse']>=0
    from core.models.components.local_refiner import canonical_digest
    assert loaded.latent_detail_refiner.spec.feature_tap.endswith(canonical_digest(loaded._residual_unet_spec))
    state=torch.randn(1,4,8,8);text=torch.randn(1,4,loaded.config.text_dim)
    assert torch.isfinite(loaded(state,torch.tensor([500.]),text).sample).all()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('factor',[2,3])
def test_parent_teacher_replay_remains_refused_before_conversion(factor):
    model=source();parameters=dict(model.named_parameters())
    with pytest.raises(ValueError,match='cannot replay a teacher'):topology(model,factor,'gated')
    assert all(dict(model.named_parameters())[key] is value for key,value in parameters.items())
