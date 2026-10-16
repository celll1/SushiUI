"""Compare protected architecture ports against their actual flat forwards."""
from importlib import import_module

import pytest
import torch


CASES = [
    ('anima','AnimaRuntimeContracts'), ('flux2','Flux2RuntimeContracts'),
    ('krea','KreaRuntimeContracts'), ('lens','LensRuntimeContracts'),
    ('minit2i','MiniT2IRuntimeContracts'), ('ideogram4','Ideogram4RuntimeContracts'),
    ('zimage','ZImageRuntimeContracts'), ('acestep','AceStepRuntimeContracts'),
    ('sensenova','SenseNovaRuntimeContracts'), ('ltx2','Ltx2RuntimeContracts'),
    ('minimax_h3_layout','MiniMaxH3WrapperResidualContracts'),
]


def tensors(value):
    if torch.is_tensor(value):
        return [value]
    for field in ('last_hidden_state','sample'):
        if hasattr(value,field):
            return tensors(getattr(value,field))
    if isinstance(value,(tuple,list)):
        return [tensor for item in value for tensor in tensors(item)]
    return []


@pytest.mark.parametrize('name,classname',CASES)
def test_native_port_initial_prediction_and_trained_gate_checkpoint(name,classname):
    module=import_module('backend.tests.dit_rewiring_'+name+'_test')
    case=getattr(module,classname)()
    case.setUp()
    try:
        arch=case.spec['architecture']
        port=import_module('core.models.zimage_residual_unet' if arch=='zimage' else 'core.models.'+arch+'.residual_unet')
        model=case.owner if name=='sensenova' else case.wrapper if name=='minimax_h3_layout' else case.model
        forward=(lambda:case.wrapper(**case.args)) if name=='minimax_h3_layout' else case.forward
        port.restore_topology(model,None)
        with torch.no_grad():
            expected=tensors(forward())
        assert expected
        protected=dict(case.spec,preserve_output='gated_teacher_v1')
        port.restore_topology(model,protected)
        with torch.no_grad():
            actual=tensors(forward())
        assert len(actual)==len(expected)
        for left,right in zip(actual,expected):
            torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)
        root=case.model if name=='sensenova' else getattr(model,'transformer',model)
        if name=='minit2i':root=case.model.model.net
        gates=getattr(root,'rewiring_preservation')
        loss=sum(value.float().square().mean() for value in tensors(forward()))
        loss.backward()
        assert all(gate.gate.grad is not None and torch.isfinite(gate.gate.grad) for gate in gates.regions.values())
    finally:
        case.doCleanups()


@pytest.mark.parametrize('hybrid',[False,True])
def test_qwen_protected_stream_and_real_artifact(tmp_path,hybrid):
    from hybrid_qwen_test import model_and_spec, _forward
    from core.models.qwen_image_21.residual_unet import restore_topology
    from core.models.qwen_image_21.residual_unet import model_topology_metadata
    from core.models.qwen_image_21.artifact import load_transformer, artifact_metadata
    from core.models.common.single_file_format import save_single_file_state
    model,hybrid_spec,base=model_and_spec()
    x=torch.randn(1,8,12,8)
    expected=_forward(model,x)
    spec=dict(hybrid_spec if hybrid else base,preserve_output='gated_teacher_v1')
    restore_topology(model,spec)
    torch.testing.assert_close(_forward(model,x),expected,rtol=1e-5,atol=1e-6)
    _forward(model,x).square().mean().backward()
    assert model.rewiring_preservation.regions['outer'].gate.grad is not None
    path=tmp_path/'qwen.safetensors'
    metadata=dict(artifact_metadata('transformer',dict(model.config)),**model_topology_metadata(model))
    save_single_file_state(model.state_dict(),metadata,str(path))
    loaded,_=load_transformer(str(path),dict(model.config),torch.float32)
    for name,value in model.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[name])
    torch.testing.assert_close(_forward(loaded,x),_forward(model,x),rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('padding',['zero_masked','learned'])
@pytest.mark.parametrize('hybrid',[False,True])
def test_ming_layer_reference_prefix_is_preserved(padding,hybrid):
    from ming_image_01_rewiring_test import config, spec_for
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.residual_unet import restore_topology
    model=create_transformer(config(padding),device='cpu',dtype=torch.float32)
    images=[torch.randn(16,3 if padding=='learned' else 1,16,16)]
    references=[torch.randn(16,2,16,16)]
    text=[torch.randn(5,8)]
    caption=[torch.randn(3,24)]
    def forward():return model(images,torch.tensor([.4]),text,cap_feats_2=caption,ref_x=references).sample[0]
    expected=forward()
    from hybrid_ming_test import hybrid_for
    restore_topology(model,dict(hybrid_for(model) if hybrid else spec_for(model),preserve_output='gated_teacher_v1'))
    actual=forward()
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    actual.square().mean().backward()
    assert model.rewiring_preservation.regions['r0'].gate.grad is not None


@pytest.mark.parametrize('sharded',[False,True])
def test_ming_reader_restores_gates_and_boolean_retirement_flags(tmp_path,sharded):
    import json
    from types import SimpleNamespace
    from safetensors.torch import save_file
    from ming_image_01_rewiring_test import config,spec_for
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.residual_unet import restore_topology
    from core.models.ming_image_01.artifact import component_headers
    from core.models.ming_image_01.quantization import prepare_quantized_transformer,load_quantized_transformer
    cfg=config('zero_masked'); model=create_transformer(cfg,device='cpu',dtype=torch.float32)
    spec=dict(spec_for(model),preserve_output='gated_teacher_v1'); restore_topology(model,spec)
    model.rewiring_preservation.regions['r0'].gate.data.fill_(.125)
    state=model.state_dict()
    names=list(state); groups=[names[::2],names[1::2]] if sharded else [names]
    mapping={}
    for index,names in enumerate(groups):
        filename=f'part{index}.safetensors'
        save_file({name:state[name].contiguous() for name in names},str(tmp_path/filename))
        mapping.update({name:filename for name in names})
    if sharded:(tmp_path/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=mapping)),encoding='utf-8')
    artifact=SimpleNamespace(components={'transformer':tmp_path},configs={'transformer':cfg},
        tensor_headers={'transformer':component_headers(tmp_path)})
    prepared=prepare_quantized_transformer(artifact,torch.float32,topology=spec)
    restored=load_quantized_transformer(prepared,artifact,torch.float32)
    for name,value in state.items():assert torch.equal(value,restored.state_dict()[name])
