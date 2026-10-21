"""Independent sources cover irreversible conversions and native runtime ports."""
from copy import deepcopy
from importlib import import_module

import pytest
import torch
from torch import nn

from core.rewiring.fitting import FitExample, InitializationCancelled
from core.rewiring.native_initialization import calibrate_architecture_output, calibrate_native_unet


def fit(student, source, *, predict=lambda n,a,k:n(*a,**k), reference_predict=None, **options):
    return calibrate_architecture_output(student, source,
        [FitExample((torch.tensor([[1.,2.]]),), {})],
        [FitExample((torch.tensor([[3.,4.]]),), {})], predict,
        reference_predict=reference_predict or predict, output_contract='target clean latent, normalized FP32',
        parameters=tuple(student.parameters()), updates=options.pop('updates',2), learning_rate=.01,
        max_relative_rms=None, accept_rollout=options.pop('accept_rollout',lambda _:True), **options)


def test_changed_channels_head_and_geometry_require_an_explicit_physical_mapping():
    source=nn.Linear(2,1,bias=False); student=nn.Linear(2,4,bias=False)
    with torch.no_grad():
        source.weight.fill_(1);student.weight.zero_()
    def source_clean(network,args,kwargs):
        # A real codec port owns this mapping; the fitter cannot infer it from dimensions.
        return network(*args).repeat(1,4).reshape(1,1,2,2)
    receipt=fit(student,source,predict=lambda n,a,k:n(*a).reshape(1,1,2,2),reference_predict=source_clean)
    assert receipt['accepted'] and receipt['reference']=='explicit_source'
    assert receipt['held_out_after'][0]<receipt['held_out_before'][0]
    assert not receipt['runtime_teacher'] and not hasattr(student,'reference_model')
    with pytest.raises(ValueError,match='shapes|match the target'):
        fit(student,source)


@pytest.mark.parametrize('kind',['delete','insert','cnn','packing'])
def test_structural_replacement_uses_original_source_and_rolls_back_rejection(kind):
    source=nn.Sequential(nn.Linear(2,2),nn.Tanh(),nn.Linear(2,2))
    student=deepcopy(source)
    if kind=='delete':del student[1]
    elif kind=='insert':student.append(nn.Linear(2,2))
    elif kind=='cnn':student[1]=nn.ReLU()
    else:student[1]=nn.Identity()
    student._block_operators=[{'kind':kind}]
    initial=deepcopy(student.state_dict()); original=deepcopy(source.state_dict())
    report=fit(student,source,accept_rollout=lambda _:False)
    assert not report['accepted'] and report['source_weights_restored']
    assert all(torch.equal(v,student.state_dict()[k]) for k,v in initial.items())
    assert all(torch.equal(v,source.state_dict()[k]) for k,v in original.items())
    assert all(p.grad is None for p in source.parameters())


def test_source_storage_aliases_are_rejected_even_with_distinct_parameter_objects():
    source=nn.Linear(2,2);student=nn.Linear(2,2)
    source.weight=nn.Parameter(student.weight.view_as(student.weight))
    with pytest.raises(ValueError,match='alias'):
        fit(student,source)


def test_cancellation_and_source_modes_rng_are_restored():
    source=nn.Linear(2,2).train();student=nn.Linear(2,2).train()
    original=deepcopy(student.state_dict());rng=torch.get_rng_state().clone()
    with pytest.raises(InitializationCancelled):
        fit(student,source,cancelled=lambda:True)
    assert source.training and student.training and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(v,student.state_dict()[k]) for k,v in original.items())


def test_reference_capture_clones_outputs_that_alias_source_weights():
    source=nn.Linear(2,2,bias=False);student=nn.Linear(2,2,bias=False)
    calls=[]
    def reference(n,a,k):
        calls.append(n.weight.detach().clone())
        return n.weight
    receipt=fit(student,source,predict=lambda n,a,k:n.weight,reference_predict=reference)
    assert receipt['accepted'] and len(calls)==2
    assert torch.equal(calls[0],source.weight) and torch.equal(calls[1],source.weight)


def test_irreversible_edits_cannot_use_implicit_topology_bypass():
    from native_unet_initialization_test import Toy
    student=Toy();student._depth_conversion={'removed':[1]}
    with pytest.raises(ValueError,match='explicit unconverted'):
        calibrate_native_unet(student,[],[],None,parameters=[],updates=1,learning_rate=.1,
                              max_relative_rms=None,accept_rollout=lambda _:True)


def test_bf16_selected_weights_use_stochastic_fp32_updates():
    source=nn.Linear(2,2).bfloat16();student=nn.Linear(2,2).bfloat16()
    report=fit(student,source,predict=lambda n,a,k:n(a[0].bfloat16()))
    assert report['accepted'] and all(torch.isfinite(p).all() for p in student.parameters())


@pytest.mark.parametrize('field',['reference_predict','output_contract'])
def test_explicit_source_requires_prediction_contract(field):
    options=dict(reference_predict=lambda n,a,k:n(*a),output_contract='native target clean')
    options[field]=None
    with pytest.raises(ValueError,match='physical output contract'):
        calibrate_native_unet(nn.Linear(2,2),[],[],None,reference_model=nn.Linear(2,2),
            parameters=[],updates=1,learning_rate=.1,max_relative_rms=None,accept_rollout=lambda _:True,**options)


from rewiring_preservation_ports_test import CASES,tensors


@pytest.mark.parametrize('name,classname',CASES)
def test_independent_source_calibration_executes_real_native_port(name,classname):
    module=import_module('backend.tests.dit_rewiring_'+name+'_test')
    source_case=getattr(module,classname)();case=getattr(module,classname)()
    source_case.setUp();case.setUp()
    try:
        arch=case.spec['architecture']
        port=import_module('core.models.zimage_residual_unet' if arch=='zimage' else 'core.models.'+arch+'.residual_unet')
        def owner(c):return c.owner if name=='sensenova' else c.wrapper if name=='minimax_h3_layout' else c.model
        def root(c):return c.model if name=='sensenova' else owner(c)
        port.restore_topology(owner(source_case),None)
        port.restore_topology(owner(case),case.spec)
        source,student=root(source_case),root(case)
        def call(c,n,args,kwargs):
            assert n is root(c)
            value=c.wrapper(**c.args) if name=='minimax_h3_layout' else c.forward()
            return torch.cat([t.reshape(-1) for t in tensors(value)])
        before=deepcopy(source.state_dict())
        report=calibrate_architecture_output(student,source,[FitExample((),{})],[FitExample((),{})],
            lambda n,a,k:call(case,n,a,k),reference_predict=lambda n,a,k:call(source_case,n,a,k),
            output_contract='fixture native prediction, original codec and target',parameters=tuple(student.parameters()),
            updates=1,learning_rate=1e-4,max_relative_rms=None,accept_rollout=lambda _:True)
        assert report['accepted'] and not report['runtime_teacher']
        assert all(torch.equal(v,source.state_dict()[k]) for k,v in before.items())
        assert all(p.grad is None for p in source.parameters())
    finally:
        case.doCleanups();source_case.doCleanups()


@pytest.mark.parametrize('architecture',['qwen_image_21','ming_image_01'])
def test_explicit_source_calibration_on_joint_image_text_ports(architecture):
    if architecture=='qwen_image_21':
        from hybrid_qwen_test import model_and_spec,_forward
        source,spec,_=model_and_spec();student,_,_=model_and_spec()
        x=torch.randn(1,8,12,8)
        call=lambda n,a,k:_forward(n,a[0])
    else:
        from ming_image_01_rewiring_test import config,spec_for
        from core.models.ming_image_01.model_definition import create_transformer
        source=create_transformer(config('zero_masked'),device='cpu',dtype=torch.float32)
        student=deepcopy(source);spec=spec_for(student)
        x=torch.randn(16,1,16,16);text=[torch.randn(5,8)];caption=[torch.randn(3,24)]
        call=lambda n,a,k:n([a[0]],torch.tensor([.4]),text,cap_feats_2=caption).sample[0]
    port=import_module('core.models.'+architecture+'.residual_unet')
    port.restore_topology(source,None);port.restore_topology(student,spec)
    initial=deepcopy(source.state_dict())
    report=calibrate_architecture_output(student,source,[FitExample((x,),{})],[FitExample((x*1.1,),{})],
        call,reference_predict=call,output_contract='native codec prediction',parameters=tuple(student.parameters()),
        updates=1,learning_rate=1e-4,max_relative_rms=None,accept_rollout=lambda _:True)
    assert report['accepted'] and not report['runtime_teacher']
    assert all(torch.equal(value,source.state_dict()[name]) for name,value in initial.items())
