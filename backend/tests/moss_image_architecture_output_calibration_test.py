"""Real MOSS source calibration across irreversible edits, codecs and replay owners."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch
from torch import nn
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
from core.rewiring.fitting import FitExample,InitializationCancelled
from core.rewiring.native_initialization import calibrate_architecture_output,calibrate_native_unet,protected_spec
from core.rewiring.spec import build_spec,OPERATORS
from moss_image_native_test import CONFIG
from moss_image_native_initialization_test import snapshot,restored

CONTRACT='fixture native normalized packed BCHW velocity, codec channels=2, stride=16, sigma=t/1000'


def examples(dtype=torch.float32):
    generator=torch.Generator().manual_seed(455);result=[]
    for index in range(3):
        image=torch.randn(2,8,4,4,generator=generator,dtype=dtype)
        text=torch.randn(2,5,16,generator=generator,dtype=dtype)
        mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,index!=1]],dtype=torch.bool)
        result.append(FitExample((image,torch.tensor([200.+index*100,650.+index*100]),text,mask),{}))
    return result


def prediction(network,args,kwargs):return network(*args,**kwargs)


def models(tmp_path,kind='flat',dtype=torch.float32):
    torch.manual_seed(454);config=dict(CONFIG,num_layers=4)
    if kind=='packed':config.update(dim=256,ffn_dim=256,num_heads=4)
    source=MOSSImageTransformer(**config).to(dtype).eval();student=deepcopy(source)
    if kind in ('remove','insert'):
        from core.depth.conversion import construct
        edit=dict(remove=[1],insert=[]) if kind=='remove' else dict(remove=[],insert=[dict(before=2,donor=1,count=1)])
        student,_=construct(source,'moss_image',edit)
    elif kind in ('cnn','packing'):
        from core.block_ops.ports import install
        install(student,'moss_image',[dict(block=1,kind='cnn_attention' if kind=='cnn' else 'packed_attention',factor=2,rank=4)])
    elif kind in ('parent','gated'):
        if kind=='parent':
            from moss_image_parent_grid_test import parent_spec
            spec=parent_spec(student)
        else:
            spec=protected_spec(build_spec('moss_image',[dict(name='main',block_count=4)],
                [dict(id='r0',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],native_config(student)))
        restore_topology(student,spec)
    elif kind=='packed':
        from core.models.moss_image.conversion import convert_shard
        raw,target=tmp_path/'original.safetensors',tmp_path/'packed.safetensors'
        save_file(student.state_dict(),str(raw))
        convert_shard(raw,target,config,expected_keys=student.state_dict(),provenance={'test':True})
        student=load_transformer(target,dtype=dtype).eval()
    with torch.no_grad():student.final_linear_video.weight.mul_(1.1)
    return source,student


def options(student,**changes):
    return dict(parameters=[student.final_linear_video.weight],updates=2,learning_rate=.01,
        max_relative_rms=None,accept_rollout=lambda _:False,**changes)


@pytest.mark.parametrize('kind',['flat','remove','insert','cnn','packing','parent','gated','packed'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_converted_moss_references_are_original_and_rejection_is_transactional(tmp_path,kind,dtype):
    source,student=models(tmp_path,kind,dtype);rows=examples(dtype)
    source_before=snapshot(source);before=snapshot(student);calls=[];review=[]
    with torch.no_grad():expected=[source(*row.args).sample.float().clone() for row in rows]
    def reference(network,args,kwargs):
        assert network is source
        value=network(*args,**kwargs);torch.testing.assert_close(value.sample.float(),expected[len(calls)],rtol=0,atol=0)
        calls.append(1);return value
    def inspect(network,report):
        assert all(p.grad is None for p in network.parameters())
        assert not torch.equal(network.final_linear_video.weight,before[0]['final_linear_video.weight'])
        review.append(report)
    report=calibrate_architecture_output(student,source,rows[:1],rows[1:],prediction,
        reference_predict=reference,output_contract=CONTRACT,review_candidate=inspect,**options(student))
    assert len(calls)==3 and review and report['reference']=='explicit_source'
    assert report['output_contract']==CONTRACT and not report['accepted'] and report['source_weights_restored']
    restored(student,before);restored(source,source_before)


@pytest.mark.parametrize('kind',['remove','cnn','packing'])
def test_irreversible_moss_edits_refuse_native_bypass_even_if_topology_was_installed(tmp_path,kind):
    _,student=models(tmp_path,kind)
    spec=build_spec('moss_image',[dict(name='main',block_count=len(student.layers))],
        [dict(id='r0',stream='main',parent=None,start_block=1,end_block=2,down_factor=[2,2],**OPERATORS)],native_config(student))
    restore_topology(student,spec)
    with pytest.raises(ValueError,match='explicit unconverted'):
        calibrate_native_unet(student,[],[],prediction,**options(student))


@pytest.mark.parametrize('scope',['head','norm'])
def test_real_moss_generation_gate_controls_publication_without_relaxed_bounds(tmp_path,scope):
    from moss_image_runtime_test import arguments
    from core.models.moss_image.runtime import sample_latents
    source,student=models(tmp_path);rows=examples();held=rows[2];text=held.args[2][:1];mask=held.args[3][:1]
    parameter=student.final_linear_video.weight
    if scope=='norm':
        with torch.no_grad():
            student.final_linear_video.weight.copy_(source.final_linear_video.weight)
            student.final_norm_video.weight.mul_(1.1)
        parameter=student.final_norm_video.weight
    before=snapshot(student);original=snapshot(source)
    def generate(network,seed):
        values=arguments(network,text,text);values.update(height=64,width=64,positive_mask=mask,negative_mask=mask,cfg=1.,uncond_skip_layers=[],steps=2,generator=torch.Generator().manual_seed(seed))
        return sample_latents(**values)
    cached={seed:generate(source,seed).clone() for seed in (81,155)};checked=[]
    def acceptance(network):
        errors=[float((generate(network,seed)-target).abs().max()) for seed,target in cached.items()]
        checked.append(errors);return max(errors)<.01
    report=calibrate_architecture_output(student,source,rows[:1],rows[1:],prediction,reference_predict=prediction,
        output_contract=CONTRACT,parameters=[parameter],updates=256,learning_rate=.001 if scope=='head' else .01,
        max_relative_rms=None,accept_rollout=acceptance)
    (tmp_path/'generation-review.json').write_text(json.dumps(dict(scope=scope,errors=checked,report=report),indent=2))
    assert checked and report['accepted']==(max(checked[0])<.01)
    assert not hasattr(student,'reference_model')
    restored(source,original)
    if scope=='norm':assert report['accepted'],checked
    if not report['accepted']:
        restored(student,before);assert report['candidate_weights_restored'];return
    assert max(report['held_out_after'])<max(report['held_out_before'])
    path=tmp_path/'accepted.safetensors'
    save_file(student.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(student)),**model_topology_metadata(student)))
    loaded=load_transformer(path,dtype=torch.float32).eval()
    with torch.no_grad():torch.testing.assert_close(loaded(*held.args).sample,student(*held.args).sample,rtol=1e-6,atol=1e-6)


def test_source_and_candidate_callbacks_can_declare_clean_coordinates_explicitly(tmp_path):
    source,student=models(tmp_path,'remove');rows=examples();seen=[]
    def clean(network,args,kwargs):
        velocity=network(*args,**kwargs).sample
        return args[0].float()-args[1].reshape(-1,1,1,1)/1000*velocity.float()
    report=calibrate_architecture_output(student,source,rows[:1],rows[1:],clean,reference_predict=clean,
        output_contract=CONTRACT.replace('velocity','clean x0'),progress=lambda item:seen.append(item),**options(student))
    assert len(seen)==2 and not report['accepted'] and 'clean x0' in report['output_contract']


@pytest.mark.parametrize('location',['source','candidate'])
def test_nested_live_moss_conductor_is_refused_before_reference_evaluation(tmp_path,location):
    source,student=models(tmp_path);network=source if location=='source' else student
    network.layers[0]._layer_offload_conductor=SimpleNamespace(_closed=False);rows=examples();called=[]
    with pytest.raises(ValueError,match='resident'):
        calibrate_architecture_output(student,source,rows[:1],rows[1:],prediction,
            reference_predict=lambda *args:called.append(1),output_contract=CONTRACT,**options(student))
    assert not called


def test_frozen_shared_parameters_are_allowed_but_selected_source_buffer_alias_is_refused():
    source=nn.Linear(2,2);student=nn.Linear(2,2);student.weight=source.weight
    rows=[FitExample((torch.ones(1,2),),{}),FitExample((torch.ones(1,2)*2,),{})]
    before=deepcopy(source.state_dict())
    params=dict(parameters=[student.bias],updates=1,learning_rate=.01,max_relative_rms=None,accept_rollout=lambda _:True)
    call=lambda network,args,kwargs:network(*args,**kwargs)
    result=calibrate_architecture_output(student,source,rows[:1],rows[1:],call,reference_predict=call,output_contract='fixture F32 linear output',**params)
    assert result['accepted'] and torch.equal(before['weight'],source.weight) and source.weight.requires_grad
    source.register_buffer('alias',student.bias.detach().view_as(student.bias))
    with pytest.raises(ValueError,match='alias'):
        calibrate_architecture_output(student,source,rows[:1],rows[1:],call,reference_predict=call,output_contract='fixture F32 linear output',**params)


@pytest.mark.parametrize('failure',['raise','cancel'])
def test_multiple_moss_teacher_owners_roll_back_partial_retirement(tmp_path,monkeypatch,failure):
    source=nn.Module();student=nn.Module()
    for name in ('left','right'):
        reference,candidate=models(tmp_path,'gated');source.add_module(name,reference);student.add_module(name,candidate)
    rows=examples();before=snapshot(student);original=snapshot(source)
    import core.rewiring.preservation as preservation
    retire=preservation.retire_teacher;events=[]
    def partial(owner,*args,**kwargs):
        events.append(1)
        if failure=='raise' and len(events)==2:raise RuntimeError('partial retirement fixture')
        return retire(owner,*args,**kwargs)
    monkeypatch.setattr(preservation,'retire_teacher',partial)
    def call(network,args,kwargs):return network.left(*args,**kwargs).sample+network.right(*args,**kwargs).sample
    error=RuntimeError if failure=='raise' else InitializationCancelled
    with pytest.raises(error,match='retirement|cancelled'):
        calibrate_architecture_output(student,source,rows[:1],rows[1:],call,reference_predict=call,output_contract=CONTRACT,
            parameters=[student.left.final_linear_video.weight,student.right.final_linear_video.weight],updates=1,learning_rate=.01,
            max_relative_rms=None,accept_rollout=lambda _:True,cancelled=lambda:failure=='cancel' and bool(events))
    assert events;restored(student,before);restored(source,original)


def test_calibration_does_not_backpropagate_into_caller_owned_input_graphs():
    source=nn.Linear(2,2);student=nn.Linear(2,2)
    leaves=[torch.ones(1,2,requires_grad=True),torch.ones(1,2,requires_grad=True)*2]
    inputs=[value*3 for value in leaves]
    for value in inputs:value.retain_grad()
    rows=[FitExample((value,),{}) for value in inputs]
    call=lambda network,args,kwargs:network(*args,**kwargs)
    report=calibrate_architecture_output(student,source,rows[:1],rows[1:],call,reference_predict=call,
        output_contract='fixture F32 linear output',parameters=[student.bias],updates=2,learning_rate=.01,
        max_relative_rms=None,accept_rollout=lambda _:False)
    assert not report['accepted'] and all(value.grad is None for value in inputs)
    assert leaves[0].grad is None


@pytest.mark.parametrize('which',['source','candidate'])
@pytest.mark.parametrize('dtype',[torch.int64,torch.bool])
def test_physical_prediction_contract_rejects_integer_and_boolean_tensors(which,dtype):
    source=nn.Linear(2,2);student=nn.Linear(2,2)
    original=deepcopy(source.state_dict());before=deepcopy(student.state_dict())
    rows=[FitExample((torch.ones(1,2),),{}),FitExample((torch.ones(1,2)*2,),{})]
    call=lambda network,args,kwargs:network(*args,**kwargs)
    invalid=lambda network,args,kwargs:call(network,args,kwargs).to(dtype)
    with pytest.raises(ValueError,match='floating'):
        calibrate_architecture_output(student,source,rows[:1],rows[1:],invalid if which=='candidate' else call,
            reference_predict=invalid if which=='source' else call,output_contract='fixture continuous prediction',
            parameters=[student.bias],updates=1,learning_rate=.01,max_relative_rms=None,accept_rollout=lambda _:True)
    assert all(torch.equal(value,student.state_dict()[key]) for key,value in before.items())
    assert all(torch.equal(value,source.state_dict()[key]) for key,value in original.items())
    assert all(parameter.grad is None for network in (source,student) for parameter in network.parameters())
