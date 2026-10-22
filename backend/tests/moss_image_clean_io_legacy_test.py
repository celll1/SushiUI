"""Full legacy spatial folding, scalar clocks and transactional clean conversion."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.clean_io_legacy import target_input
from core.models.moss_image.clean_io_conversion import calibrate
from core.models.moss_image.native_io_calibration import prediction
from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
from moss_image_native_io_test import source
from moss_image_native_io_calibration_test import cases


def model(old,new,gaussian=False,layout='flat',summary=False,bias=False):
    from core.models.moss_image.residual_unet import native_config,restore_topology
    from moss_image_training_public_test import topology
    result=source(old,new,gaussian)
    from core.models.moss_image.model import MOSSImageTransformer
    pair=result.vae_latent_bridge
    result=MOSSImageTransformer(**dict(native_config(result),num_layers=4))
    result.add_module('vae_latent_bridge',pair)
    if summary:
        result.moss_partition_global_adapter=MossPartitionGlobalAdapter(result.config.latent_channels,result.config.dim,4,3,projection_bias=bias).eval()
        with torch.no_grad():
            result.moss_partition_global_adapter.out.weight.normal_(std=.1)
            if bias:
                for name in ('key','value','query'):getattr(result.moss_partition_global_adapter,name).bias.normal_(std=.2)
    if layout!='flat':
        spec=topology(result,preserve=layout=='gated')
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':result.config.dim})
        restore_topology(result,spec)
        with torch.no_grad():
            for name,p in result.named_parameters():
                if name.startswith(('rewiring_modules.','rewiring_preservation.')):p.normal_(std=.07)
    result.eval()
    return result


@pytest.mark.parametrize('old,new,gaussian',[(3,5,False),(5,3,False),(4,4,False),(3,5,True)])
@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
@pytest.mark.parametrize('bias',[False,True])
def test_legacy_fold_preserves_sigma_extremes_global_bias_hidden_values_and_rng(old,new,gaussian,layout,bias):
    torch.manual_seed(151);value=model(old,new,gaussian,layout,True,bias)
    item=cases(value,152,1)[0];item['timestep']=torch.tensor([0.,1000.])
    if layout!='flat':item['state']=torch.randn(2,new*4,4,4)
    with torch.no_grad():expected=prediction(value,item)
    parameters={name:p for name,p in value.named_parameters() if name.startswith(('layers.','rewiring_'))}
    summary=value.moss_partition_global_adapter;queries=summary.summary_queries;out=summary.out
    weights={name:p.detach().clone() for name,p in parameters.items()};rng=torch.get_rng_state().clone()
    with target_input(value) as receipt:
        with torch.no_grad():actual=prediction(value,item)
        torch.testing.assert_close(actual,expected,rtol=5e-5,atol=5e-5)
        assert receipt['input_width']==max(old,new) and receipt['output_channels']==new
        assert value.config.latent_channels==new*4
        assert value.moss_partition_global_adapter.projection_bias==bias
        assert value.moss_partition_global_adapter.summary_queries is queries and value.moss_partition_global_adapter.out is out
        assert all(dict(value.named_parameters())[name] is p for name,p in parameters.items())
        assert all(torch.equal(dict(value.named_parameters())[name],p) for name,p in weights.items())
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
@pytest.mark.parametrize('phase',['teacher_capture','readout_fit','validation_fitted'])
def test_failed_legacy_clean_fit_restores_all_parameters_modules_config_and_predictions(layout,phase):
    torch.manual_seed(153);value=model(4,4,True,layout,True,True)
    item=cases(value,154,1)[0]
    if layout!='flat':item['state']=torch.randn(2,16,4,4)
    training=[item];held=deepcopy(item);held['state']=item['state']+.05
    original={name:p for name,p in value.named_parameters()};weights={name:v.clone() for name,v in value.state_dict().items()}
    config=value._internal_dict;pair=value.vae_latent_bridge;summary=value.moss_partition_global_adapter;spec=getattr(value,'_residual_unet_spec',None)
    with torch.no_grad():expected=prediction(value,held)
    rng=torch.get_rng_state().clone()
    def progress(event):
        if event['phase']==phase:raise RuntimeError('cancel-legacy')
    with pytest.raises(RuntimeError,match='cancel-legacy'):calibrate(value,training,[held],ridge=.01,progress=progress)
    assert value._internal_dict is config and value.vae_latent_bridge is pair and value.moss_partition_global_adapter is summary
    assert getattr(value,'_residual_unet_spec',None) is spec
    assert all(dict(value.named_parameters())[name] is p for name,p in original.items())
    assert all(torch.equal(value.state_dict()[name],v) for name,v in weights.items())
    with torch.no_grad():torch.testing.assert_close(prediction(value,held),expected,rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),rng)


def test_combined_global_bias_plain_seed_sums_both_offsets():
    from core.models.moss_image.native_io_conversion import convert
    torch.manual_seed(156);value=model(3,5,True,'flat',True,True)
    with target_input(value):pass
    original=value.moss_partition_global_adapter
    expected={name:original.input_bias[i].detach()+getattr(original,name).bias.detach() for i,name in enumerate(('key','value','query'))}
    convert(value)
    for name,bias in expected.items():torch.testing.assert_close(getattr(value.moss_partition_global_adapter,name).bias,bias,rtol=0,atol=0)
