"""Target-channel corrections fold into plain MOSS patch/global projections."""
from copy import deepcopy
import json
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image.native_io_conversion import convert,changed_parameter
from core.models.moss_image.target_channel_io import fuse
from core.models.moss_image.partition_global import MossPartitionGlobalAdapter,metadata_for,install,validate_loaded
from core.models.moss_image.residual_unet import restore_topology
from core.models.components.vae_registry import _unpack_2x2
from moss_image_target_channel_io_test import make_model
from moss_image_native_io_parent_test import parent


def source(old=3,new=5,summary=False,factor=0):
    model,_,_=make_model(old,new)
    model.vae_latent_bridge.declaration['target_identity']='a'*64
    if summary:
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,3)
        with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    fuse(model,model.vae_latent_bridge)
    if factor:parent(model,factor)
    return model.eval()


@pytest.mark.parametrize('old,new',[(3,5),(5,3),(4,4)])
@pytest.mark.parametrize('summary',[False,True])
@pytest.mark.parametrize('factor',[0,2,3])
@pytest.mark.parametrize('clean_bias',[False,True])
def test_target_central_output_input_and_shared_gradients(old,new,summary,factor,clean_bias):
    torch.manual_seed(701);model=source(old,new,summary,factor);pair=model.vae_latent_bridge
    with torch.no_grad():
        pair.input_halo.zero_();pair.input_halo[:,:,1:3,1:3].normal_(std=.03)
        pair.input_bias.normal_(std=.07) if clean_bias else pair.input_bias.zero_()
        pair.output_halo.zero_();pair.output_bias.zero_()
        if summary:
            adapter=model.moss_partition_global_adapter
            adapter.input_halo.zero_();adapter.input_halo[:,:,:,1:3,1:3].normal_(std=.03)
            adapter.input_bias.normal_(std=.07) if clean_bias else adapter.input_bias.zero_()
    teacher=deepcopy(model)
    if factor:restore_topology(teacher,deepcopy(teacher._residual_unet_spec))
    before=dict(model.named_parameters());rng=torch.get_rng_state().clone();report=convert(model)
    assert torch.equal(rng,torch.get_rng_state())
    assert report['source_channel_io']=='target_channels_v1'
    assert all(dict(model.named_parameters())[k] is v for k,v in before.items() if not changed_parameter(k))
    if factor:
        assert model.parent_token_io.features.fine_input.weight is before['parent_token_io.features.fine_input.weight']
        assert model.parent_token_io.features.phase is before['parent_token_io.features.phase']
        assert report['structure']['weights']=='unchanged-parent-retained'
    if summary:
        assert model.moss_partition_global_adapter.projection_bias
        assert model.moss_partition_global_adapter.channel_io is None
        assert model.moss_partition_global_adapter.summary_queries is before['moss_partition_global_adapter.summary_queries']
        assert model.moss_partition_global_adapter.out.weight is before['moss_partition_global_adapter.out.weight']
        assert not hasattr(model.moss_partition_global_adapter,'input_halo')
    state=torch.randn(2,new*4,4,6,requires_grad=True);other=state.detach().clone().requires_grad_()
    text=torch.randn(2,5,16);time=torch.zeros(2) if clean_bias else torch.tensor([300.,700.])
    expected=teacher(other,time,text).sample;actual=model(state,time,text).sample
    torch.testing.assert_close(actual,expected,atol=4e-6,rtol=4e-5)
    expected.square().mean().backward();actual.square().mean().backward()
    torch.testing.assert_close(state.grad,other.grad,atol=3e-7,rtol=8e-4)
    reference=dict(teacher.named_parameters())
    for key,value in model.named_parameters():
        if key.startswith(('video_embedder.','final_linear_video.','moss_partition_global_adapter.key.','moss_partition_global_adapter.value.','moss_partition_global_adapter.query.')):continue
        if value.grad is None:assert reference[key].grad is None
        else:torch.testing.assert_close(value.grad,reference[key].grad,atol=3e-7,rtol=8e-4)
    assert model.video_embedder.weight.grad.abs().sum()>0
    assert not torch.cuda.is_initialized()


def test_corrected_teacher_capture_includes_input_and_summary_halos():
    from core.models.moss_image.native_io_calibration import capture,prediction,rows
    model=source(summary=True,factor=2);pair=model.vae_latent_bridge;adapter=model.moss_partition_global_adapter
    with torch.no_grad():
        pair.input_halo.normal_(std=.03);pair.input_bias.normal_(std=.05)
        adapter.input_halo.normal_(std=.03);adapter.input_bias.normal_(std=.05)
    item=dict(state=torch.randn(2,20,4,6),text=torch.randn(2,5,16),timestep=torch.tensor([200.,700.]),mask=None)
    raw=_unpack_2x2(item['state']);sigma=item['timestep'][:,None,None,None]/1000
    expected=F.linear(rows(item['state']),model.video_embedder.weight,model.video_embedder.bias)
    extra=F.conv2d(raw,pair.input_halo,stride=2,padding=1)+(1-sigma)*pair.input_bias[None,:,None,None]
    expected=expected+extra.flatten(2).transpose(1,2)
    features=adapter.features(item['state']).flatten(1,2)
    projections=[]
    for index,key in enumerate(('key','value','query')):
        value=F.linear(features,getattr(adapter,key).weight)
        correction=F.conv2d(raw,adapter.input_halo[index],stride=2,padding=1)+(1-sigma)*adapter.input_bias[index][None,:,None,None]
        projections.append(value+correction.flatten(2).transpose(1,2))
    with capture(model) as records:
        records['case']=item;prediction(model,item)
        torch.testing.assert_close(torch.cat(records['embedding'],0),expected)
        for key,value in zip(('key','value','query'),projections):torch.testing.assert_close(records['summary'][key],value)


def test_plain_summary_bias_metadata_restore_and_contract():
    from core.models.moss_image.model import MOSSImageTransformer
    model=source(summary=True);convert(model);record=metadata_for(model)
    assert json.loads(record['sushi.moss.partition_global'])['projection_bias'] is True
    fresh=MOSSImageTransformer(**dict(model.config));install(fresh,record)
    fresh.moss_partition_global_adapter.load_state_dict(model.moss_partition_global_adapter.state_dict(),strict=True,assign=True)
    validate_loaded(fresh)
    state=torch.randn(2,20,4,6)
    torch.testing.assert_close(fresh.moss_partition_global_adapter(state),model.moss_partition_global_adapter(state))
    bad=json.loads(record['sushi.moss.partition_global']);bad['projection_bias']='true'
    with pytest.raises(ValueError):install(fresh,{'sushi.moss.partition_global':json.dumps(bad)})


@pytest.mark.parametrize('phase',['validation_central','readout_fit','validation_fitted'])
def test_target_calibration_cancel_restores_summary_and_parent_identity(phase):
    from core.models.moss_image.native_io_calibration import calibrate,prediction
    model=source(summary=True,factor=2);parameters=dict(model.named_parameters());values=deepcopy(model.state_dict())
    config=model._internal_dict;summary=model.moss_partition_global_adapter;spec=model._residual_unet_spec
    generator=torch.Generator().manual_seed(307)
    def cases():return [dict(state=torch.randn(1,20,4,6,generator=generator),text=torch.randn(1,5,16,generator=generator),timestep=torch.tensor([350.]),mask=None) for _ in range(2)]
    training,validation=cases(),cases()
    def stop(event):
        if event['phase']==phase:raise RuntimeError('cancel target fit')
    with pytest.raises(RuntimeError,match='cancel target fit'):calibrate(model,training,validation,ridge=.01,progress=stop)
    assert model._internal_dict is config and model._residual_unet_spec is spec
    assert model.moss_partition_global_adapter is summary
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in values.items())
    receipt=calibrate(model,training,validation,ridge=.01)
    assert receipt['source_channel_io']=='target_channels_v1' and model.moss_partition_global_adapter.projection_bias
    assert torch.isfinite(prediction(model,validation[0])).all()


@pytest.mark.parametrize('kind',['halo_nan','output_nan','bad_input_shape','bad_output_shape','unready','policy','parent_layout','fp16_overflow'])
def test_target_refusals_preserve_source(kind):
    model=source(factor=2 if kind=='parent_layout' else 0);pair=model.vae_latent_bridge
    with torch.no_grad():
        if kind=='halo_nan':pair.input_halo[0,0,0,0]=float('nan')
        elif kind=='output_nan':pair.output_bias[0]=float('nan')
        elif kind=='bad_input_shape':pair.input_halo=torch.nn.Parameter(torch.zeros(model.config.dim,5,3,3))
        elif kind=='bad_output_shape':pair.output_halo=torch.nn.Parameter(torch.zeros(7,20,model.config.dim))
        elif kind=='unready':pair._ready=False
        elif kind=='policy':pair.declaration['channel_io']=None
        elif kind=='parent_layout':model.parent_token_io.patch=3
        elif kind=='fp16_overflow':
            model.half();model.video_embedder.weight.fill_(65504);pair.input_halo[:,:,1:3,1:3].fill_(65504)
    parameters=dict(model.named_parameters());weights=deepcopy(model.state_dict());config=model._internal_dict
    with pytest.raises(ValueError):convert(model)
    assert model._internal_dict is config
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    for key,value in weights.items():torch.testing.assert_close(model.state_dict()[key],value,equal_nan=True)
