"""MOSS parameter ownership, update cadence and actual CPU diagnostics."""
from types import SimpleNamespace
import math
import pytest
import torch
from core.models.moss_image.parameter_tracking import components,measure,validate
from core.training.parameter_change_tracker import ParameterChangeTracker


@pytest.mark.parametrize('key,value',[("param_tracking",v) for v in (None,0,1,'false')]+[("param_tracking_interval",v) for v in (0,-1,True,1.5,None)])
def test_tracking_preflight_rejects_invalid_options(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training({key:value},method='lora')


def test_inventory_follows_all_optimizers_and_preserves_parameter_identity():
    p=[torch.nn.Parameter(torch.ones(3)*i) for i in range(5)];p[4].requires_grad_(False)
    opt=lambda groups:SimpleNamespace(param_groups=groups)
    owner=SimpleNamespace(fused_optimizer_groups=SimpleNamespace(optimizers=[
        opt([dict(params=[p[0],p[4]],component='controlnet'),dict(params=[p[1]],component='repa_projector')]),
        opt([dict(params=[p[2]],component='text_encoder'),dict(params=[p[3],p[0]],component='adapter')])]))
    result=components(owner)
    assert {key:[id(v) for v in module.parameters()] for key,module in result.items()}==dict(unet=[id(p[0]),id(p[1]),id(p[3])],te1=[id(p[2])])
    owner.fused_optimizer_groups.optimizers[1].param_groups.append(dict(params=[p[0]],component='text_encoder'))
    with pytest.raises(ValueError,match='conflicting'):components(owner)


def test_skipped_updates_never_sample_or_advance_the_counter():
    calls=[];owner=SimpleNamespace(_optimizer_update_step=7,_param_tracker=SimpleNamespace(compute=lambda n:calls.append(n)))
    assert measure(owner,updated=False) is None and not calls
    measure(owner,updated=True);assert calls==[8] and owner._optimizer_update_step==7


def instrument(monkeypatch,*,toggle=False):
    from core.training.base_trainer import BaseTrainer,all_optimizers
    original_init=ParameterChangeTracker.__init__;original_compute=ParameterChangeTracker.compute;original_train=BaseTrainer.train
    owners=[];trackers=[];values={};calls={};events={}
    def initialize(tracker,modules,interval=100):
        original_init(tracker,modules,interval);trackers.append(tracker);calls[id(tracker)]=[];values[id(tracker)]=[]
    def norm(values):return math.sqrt(sum(float(value.double().square().sum()) for value in values))
    def compute(tracker,step):
        calls[id(tracker)].append(step)
        expected=None;diagnostics={}
        if step and step%tracker.interval==0:
            expected=dict(update_norm={},cumulative_drift={})
            for key,module in tracker.components.items():
                current=[p.detach().half().clone() for p in module.parameters() if p.requires_grad]
                previous=tracker._prev[key];reference=tracker._reference[key]
                expected['update_norm'][key]=norm([c.double()-r.double() for c,r in zip(current,previous)])
                reference_norm=norm(reference)
                diagnostics[key]=dict(norm64=reference_norm,norm32=tracker._reference_norms[key])
                expected['cumulative_drift'][key]=norm([c.double()-r.double() for c,r in zip(current,reference)])/reference_norm if reference_norm else 0.
        result=original_compute(tracker,step)
        assert (result is None)==(expected is None)
        if result is not None:
            for metric in result:
                assert result[metric].keys()==expected[metric].keys()
                for key,value in result[metric].items():assert value==pytest.approx(expected[metric][key],rel=1e-11,abs=1e-12),(metric,key,diagnostics[key])
            values[id(tracker)].append((step,result))
        return result
    def train(owner,*args,**kwargs):
        owners.append(owner);kwargs['param_tracking']=not toggle or len(owners)>1;kwargs['param_tracking_interval']=2
        original_scalar=owner.writer.add_scalar;events[id(owner)]=[]
        def scalar(tag,value,*args,**kwargs):
            if tag.startswith('param/'):events[id(owner)].append((tag,float(value),args))
            return original_scalar(tag,value,*args,**kwargs)
        monkeypatch.setattr(owner.writer,'add_scalar',scalar)
        result=original_train(owner,*args,**kwargs)
        tracker=owner._param_tracker
        if tracker is not None:
            actual={id(p) for module in tracker.components.values() for p in module.parameters()}
            owned={id(p) for optimizer in all_optimizers(owner) for group in optimizer.param_groups for p in group['params'] if p.requires_grad}
            assert actual==owned
            control=getattr(owner,'controlnet',None)
            if control is not None:assert {id(p) for p in control.parameters() if p.requires_grad}<=actual
            projector=getattr(owner,'repa_projector',None)
            if projector is not None:assert {id(p) for p in projector.parameters() if p.requires_grad}<=actual
        return result
    monkeypatch.setattr(ParameterChangeTracker,'__init__',initialize)
    monkeypatch.setattr(ParameterChangeTracker,'compute',compute)
    monkeypatch.setattr(BaseTrainer,'train',train)
    return owners,trackers,calls,values,events


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_tracking_owned_parameters_and_pending_resume(tmp_path,monkeypatch,method,packed):
    from moss_image_mnt_sampling_test import run_case
    owners,trackers,calls,values,events=instrument(monkeypatch)
    run_case(tmp_path,monkeypatch,method,'independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    assert len(trackers)==2
    assert calls[id(trackers[0])]==[1,2,3,4,5] and calls[id(trackers[1])]==[2,3,4,5]
    for owner,tracker in zip(owners,trackers):
        assert [step for step,_ in values[id(tracker)]]==[2,4]
        assert set(tracker.components)=={'unet','te1'}
        assert any(result['update_norm']['unet']>0 for _,result in values[id(tracker)])
        assert any(tag=='param/update_norm_unet' for tag,_,_ in events[id(owner)])
        assert any(tag=='param/cumulative_drift_te1' for tag,_,_ in events[id(owner)])
        assert {args[0] for _,_,args in events[id(owner)]}=={6,12}


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_tracking_can_enable_on_resume_without_changing_training(tmp_path,monkeypatch,method):
    from moss_image_mnt_sampling_test import run_case
    owners,trackers,calls,values,events=instrument(monkeypatch,toggle=True)
    run_case(tmp_path,monkeypatch,method,'shared',True)
    assert len(trackers)==1 and owners[0]._param_tracker is None
    assert calls[id(trackers[0])]==[2,3,4,5]


def test_actual_control_repa_projector_is_observed(tmp_path,monkeypatch):
    from moss_image_control_repa_pixels_test import test_actual_control_repa_pixels_and_pending_resume
    owners,trackers,calls,values,events=instrument(monkeypatch)
    test_actual_control_repa_pixels_and_pending_resume(tmp_path,monkeypatch,'random_crop','swap_onthefly','outpaint')
    assert len(trackers)==2 and all(owner.repa_projector is not None for owner in owners)
    assert all(values[id(tracker)] for tracker in trackers)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_tracking_policy_reaches_real_worker(tmp_path,monkeypatch,method):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    from core.models.moss_image import parameter_tracking
    original=parameter_tracking.measure;records=[]
    def record(owner,**kwargs):
        result=original(owner,**kwargs);records.append((owner._param_tracker.interval,result));return result
    monkeypatch.setattr(parameter_tracking,'measure',record)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',
        extra_options=dict(param_tracking=True,param_tracking_interval=1))
    assert len(records)==2 and all(interval==1 and result is not None for interval,result in records)


def test_large_uniform_and_strided_snapshot_norms_match_fp64(monkeypatch):
    from core.models.moss_image.parameter_tracking import sum_squares,CHUNK
    value=torch.full((1024,1024),.001,dtype=torch.float16).t()
    other=value+.00002
    expected=float(value.double().square().sum())
    expected_delta=float((value.double()-other.double()).square().sum())
    counts=[];original=torch.Tensor.to
    def convert(tensor,*args,**kwargs):
        if kwargs.get('dtype')==torch.float64:counts.append(tensor.numel())
        return original(tensor,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'to',convert)
    assert sum_squares(value)==pytest.approx(expected,rel=1e-13)
    assert sum_squares(value,other)==pytest.approx(expected_delta,rel=1e-13)
    assert counts and max(counts)<=CHUNK and len(counts)>2


@pytest.mark.parametrize('method',['full','controlnet'])
def test_actual_grouped_optimizer_inventory_and_tracking(tmp_path,monkeypatch,method):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    owners,trackers,calls,values,events=instrument(monkeypatch)
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method)
    assert len(trackers)==2 and all(values[id(tracker)] for tracker in trackers)
    assert all(owner.fused_optimizer_groups is not None for owner in owners)


def test_fp64_norm_inputs_remain_unchanged():
    from core.models.moss_image.parameter_tracking import sum_squares
    left=torch.arange(9,dtype=torch.float64);right=left/2
    saved_left=left.clone();saved_right=right.clone()
    assert sum_squares(left,right)==float((left-right).square().sum())
    assert torch.equal(left,saved_left) and torch.equal(right,saved_right)
