"""MOSS adaptive-clip state, numerical oracles and probe-only lifecycle."""
from types import SimpleNamespace
import json
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.moss_image import gradient_clip as state
from core.training.optimizers.fused_grad_clip import FusedGradClipper


@pytest.mark.parametrize('magnitude',[1.,1e-15])
def test_first_nonzero_gradient_after_zero_scale_is_not_suppressed(magnitude):
    param=torch.nn.Parameter(torch.zeros(2));clipper=FusedGradClipper(.5,1)
    param.grad=torch.zeros_like(param);clipper.clip(param)
    expected=torch.tensor([3.,4.])*magnitude;param.grad=expected.clone();clipper.clip(param)
    torch.testing.assert_close(param.grad,expected,atol=0,rtol=0)
    assert float(clipper._scale[id(param)])==pytest.approx(5*magnitude,rel=1e-6,abs=0)


@pytest.mark.parametrize('magnitude',[1.,1e-15])
def test_small_nonzero_gradients_use_relative_scale_without_absolute_floor(magnitude):
    param=torch.nn.Parameter(torch.zeros(2));clipper=FusedGradClipper(2.,1)
    param.grad=torch.tensor([3.,4.])*magnitude;clipper.clip(param)
    param.grad=torch.tensor([30.,40.])*magnitude;clipper.clip(param)
    torch.testing.assert_close(param.grad,torch.tensor([6.,8.])*magnitude,atol=0,rtol=1e-6)


@pytest.mark.parametrize('warmup',[1,2,4])
@pytest.mark.parametrize('magnitude',[1.,1e-15])
@pytest.mark.parametrize('monitor',[False,True])
def test_gradient_and_ema_match_independent_fp64_oracle(warmup,magnitude,monitor):
    param=torch.nn.Parameter(torch.zeros(2));clipper=FusedGradClipper(2.,warmup,monitor_only=monitor)
    running=None;seen=0
    for values in ([0.,0.],[3.,4.],[30.,40.],[.03,.04],[12.,16.],[0.,0.]):
        raw=torch.tensor(values,dtype=torch.float64)*magnitude;norm=float(torch.linalg.vector_norm(raw));seen+=1
        cold=running is None or running==0
        if cold:running=norm
        clipped=not cold and not monitor and seen>warmup and norm>2*running
        wanted=raw*(2*running/norm) if clipped else raw
        running=.99*running+.01*(running if clipped else norm)
        param.grad=raw.float();clipper.clip(param)
        torch.testing.assert_close(param.grad.double(),wanted,atol=0,rtol=2e-6)
        assert float(clipper._scale[id(param)])==pytest.approx(running,rel=2e-6,abs=0)
        assert clipper._seen[id(param)]==seen


def owner(*,factor=.75,probe=False):
    params={'body':torch.nn.Parameter(torch.zeros(2)),'gate':torch.nn.Parameter(torch.zeros(()))}
    config=dict(fused_grad_clip_factor=factor,fused_grad_clip_warmup_steps=1,per_parameter_grad_probe=probe,grad_spike_log_factor=0.)
    result=SimpleNamespace(config=config,device=torch.device('cpu'),optimizer=torch.optim.SGD(params.values(),lr=.1),
        _build_ema_param_name_map=lambda:{id(p):name for name,p in params.items()})
    result._fused_grad_clipper=FusedGradClipper(factor,1,monitor_only=probe and factor==0) if factor or probe else None
    return result,params


def tick(trainer,params,step):
    for index,param in enumerate(params.values()):
        param.grad=torch.full_like(param,(index+1)*(step+1.)*1e-5)
        trainer._fused_grad_clipper.clip(param)
    trainer._fused_grad_clipper.take_step_summary()


@pytest.mark.parametrize('factor,probe',[(.75,False),(.75,True),(0.,True)])
def test_named_state_restores_independent_ids_without_rng_draws(factor,probe):
    first,params=owner(factor=factor,probe=probe);tick(first,params,0)
    before=torch.get_rng_state().clone();saved=state.capture(first)
    second,other=owner(factor=factor,probe=probe);state.restore(second,saved)
    assert params['body'] is not other['body'] and torch.equal(before,torch.get_rng_state())
    for step in range(1,5):
        tick(first,params,step);tick(second,other,step)
        for name in params:
            torch.testing.assert_close(params[name].grad,other[name].grad,atol=0,rtol=0)
            torch.testing.assert_close(first._fused_grad_clipper._scale[id(params[name])],second._fused_grad_clipper._scale[id(other[name])],atol=0,rtol=0)
    saved['values']['body']['scale'].zero_()
    assert second._fused_grad_clipper._scale[id(other['body'])]>0


@pytest.mark.parametrize('damage',['missing','format','owner','shape','dtype','nan','negative','count','device','foreign','policy'])
def test_invalid_clip_state_refuses_atomically(damage):
    trainer,params=owner();tick(trainer,params,0);saved=state.capture(trainer)
    if damage=='missing':saved=None
    elif damage=='format':saved['format']='old'
    elif damage=='owner':saved['owners'].pop('gate')
    elif damage=='shape':saved['values']['body']['scale']=torch.ones(1)
    elif damage=='dtype':saved['values']['body']['scale']=torch.ones((),dtype=torch.float64)
    elif damage=='nan':saved['values']['body']['scale'].fill_(float('nan'))
    elif damage=='negative':saved['values']['body']['scale'].fill_(-1)
    elif damage=='count':saved['values']['body']['seen']=True
    elif damage=='device':saved['values']['body']['device']='cuda'
    elif damage=='foreign':saved['values']['new']=saved['values']['body']
    else:saved['policy']['factor']=2.
    original={key:value.clone() for key,value in trainer._fused_grad_clipper._scale.items()}
    with pytest.raises(ValueError,match='MOSS gradient clip'):state.restore(trainer,saved)
    for key,value in original.items():torch.testing.assert_close(value,trainer._fused_grad_clipper._scale[key],atol=0,rtol=0)


def test_inactive_legacy_state_and_probe_toggles_remain_compatible():
    trainer,_=owner(factor=0,probe=False);assert state.capture(trainer) is None and state.recipe(trainer) is None
    state.restore(trainer,None)
    probing,params=owner(factor=0,probe=True);tick(probing,params,0);saved=state.capture(probing)
    state.restore(trainer,saved)
    state.restore(probing,None)


def test_relora_reset_keeps_empty_named_state_valid():
    trainer,params=owner();tick(trainer,params,0);trainer._fused_grad_clipper.reset_scales()
    saved=state.capture(trainer);assert saved['values']=={}
    restored,other=owner();state.restore(restored,saved);tick(restored,other,1)
    assert set(restored._fused_grad_clipper._seen.values())=={1}


@pytest.mark.parametrize('key,value',[(key,value) for key in ('fused_grad_clip_factor','grad_spike_log_factor') for value in (True,-1,float('nan'),float('inf'),'1')]+
    [('fused_grad_clip_warmup_steps',0),('fused_grad_clip_warmup_steps',True),('per_parameter_grad_probe',1)])
def test_invalid_settings_refuse_before_loading(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training({key:value},method='lora')


def test_none_numeric_options_inherit_ssot():
    state.validate({key:None for key in ('fused_grad_clip_factor','fused_grad_clip_warmup_steps','grad_spike_log_factor')})


@pytest.mark.parametrize('factor',[0.,.75])
def test_probe_jsonl_is_independent_of_global_spike_log(tmp_path,factor):
    from core.training.base_trainer import BaseTrainer,setup_fused_grad_clip
    trainer,params=owner(factor=factor,probe=True)
    trainer.is_moss_image=True;trainer.output_dir=tmp_path;trainer.log_prefix='[CPU]';trainer._fused_grad_clipper=None
    setup_fused_grad_clip(trainer,[trainer.optimizer]);BaseTrainer._setup_grad_spike_log(trainer)
    for step in range(1,11):
        for index,p in enumerate(params.values()):p.grad=torch.full_like(p,(index+1)*step*.01)
        raw={key:p.grad.clone() for key,p in params.items()}
        BaseTrainer._clip_nonfused_parameters(trainer)
        if factor==0:
            for key,p in params.items():torch.testing.assert_close(p.grad,raw[key],atol=0,rtol=0)
        BaseTrainer._observe_grad_spike(trainer,1.,step=step,epoch=0,loss=.1,learning_rate=.01,batch=[],timesteps=torch.tensor([.2]))
    rows=[json.loads(line) for line in (tmp_path/'per_parameter_grad_probe.jsonl').read_text().splitlines()]
    assert len(rows)==1 and rows[0]['step']==10 and rows[0]['pre_clip_top_parameters']['by_norm']
    assert not (tmp_path/'grad_spikes.jsonl').exists()


def test_zero_safe_hot_path_does_not_call_item(monkeypatch):
    p=torch.nn.Parameter(torch.zeros(2));clipper=FusedGradClipper(.5,1)
    def forbidden(*a,**k):raise AssertionError('hot-path host sync')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor,'item',forbidden)
        p.grad=torch.zeros_like(p);clipper.clip(p)
        p.grad=torch.ones_like(p);clipper.clip(p)
        p.grad=torch.ones_like(p)*100;clipper.clip(p)


def instrument(monkeypatch,*,factor=.5,probe=True,spike=0.,toggle=False):
    from core.training.base_trainer import BaseTrainer
    original=BaseTrainer.__init__;owners=[];reports=dict(clipped=0,observed=0)
    def initialize(trainer,*args,**kwargs):
        config=dict(kwargs.get('train_config') or {})
        active_probe=probe and (not toggle or kwargs.get('resume_from_checkpoint') is not None)
        config.update(fused_grad_clip_factor=factor,fused_grad_clip_warmup_steps=1,per_parameter_grad_probe=active_probe,grad_spike_log_factor=spike)
        kwargs['train_config']=config;original(trainer,*args,**kwargs);owners.append(trainer)
    monkeypatch.setattr(BaseTrainer,'__init__',initialize)
    original_clip=FusedGradClipper.clip
    def observed(clipper,param,*args,**kwargs):
        raw=None if param.grad is None else param.grad.detach().double().clone()
        previous=clipper._scale.get(id(param));before=None if previous is None else float(previous)
        seen=clipper._seen.get(id(param),0)+1
        if raw is not None:
            norm=float(torch.linalg.vector_norm(raw));cold=before is None or before==0
            expected=raw
            clipped=not cold and not clipper.monitor_only and seen>clipper.warmup_steps and norm>clipper.factor*before
            if clipped:expected=raw*(clipper.factor*before/norm)
        result=original_clip(clipper,param,*args,**kwargs)
        if raw is not None:
            torch.testing.assert_close(param.grad.double(),expected,atol=1e-15,rtol=4e-6)
            reports['observed']+=1;reports['clipped']+=int(clipped)
        return result
    monkeypatch.setattr(FusedGradClipper,'clip',observed)
    return owners,reports


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_clipping_qwen_mnt_pending_resume(tmp_path,monkeypatch,method,packed):
    from moss_image_mnt_sampling_test import run_case
    from moss_image_learning_rates_continuation_test import compare
    from core.training.checkpoint_runtime import RUNTIME_KEY
    owners,reports=instrument(monkeypatch)
    run_case(tmp_path,monkeypatch,method,'independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    assert len(owners)==2 and reports['observed']>0 and reports['clipped']>0
    compare(*owners)
    from core.training.checkpoint_runtime import parameters
    left,right=map(parameters,owners)
    assert left.keys()==right.keys()
    for name,param in left.items():
        if param.grad is None:assert right[name].grad is None
        else:torch.testing.assert_close(param.grad,right[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    a,b=map(state.capture,owners)
    assert a['owners']==b['owners'] and a['values'].keys()==b['values'].keys()
    for name,row in a['values'].items():
        assert row['seen']==b['values'][name]['seen']
        torch.testing.assert_close(row['scale'],b['values'][name]['scale'],atol=1e-12,rtol=4e-6)
    payload=torch.load(owners[0].output_dir/'run_step_000004_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradient_state']['values'] and payload[RUNTIME_KEY]['gradients']
    names=owners[0]._build_ema_param_name_map()
    text_names={names[id(p)] for p in owners[0].text_encoder.parameters() if p.requires_grad}
    assert text_names & payload[RUNTIME_KEY]['gradient_state']['values'].keys()
    if method=='controlnet':
        control_names={names[id(p)] for p in owners[0].controlnet.parameters() if p.requires_grad}
        assert control_names & payload[RUNTIME_KEY]['gradient_state']['values'].keys()
    for trainer in owners:
        assert not (trainer.output_dir/'per_parameter_grad_probe.jsonl').exists()
        assert not (trainer.output_dir/'grad_spikes.jsonl').exists()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_enabling_readonly_probe_on_resume_keeps_training_identical(tmp_path,monkeypatch,method):
    from moss_image_mnt_sampling_test import run_case
    owners,reports=instrument(monkeypatch,factor=0,toggle=True)
    run_case(tmp_path,monkeypatch,method,'shared',True)
    assert owners[0]._fused_grad_clipper is None and owners[1]._fused_grad_clipper.monitor_only
    assert reports['observed']>0 and reports['clipped']==0
    assert not (owners[1].output_dir/'per_parameter_grad_probe.jsonl').exists()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('factor',[0.,.5])
def test_actual_grouped_cpu_hooks_keep_clip_or_probe_state(tmp_path,monkeypatch,method,factor):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    owners,reports=instrument(monkeypatch,factor=factor)
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,method,profile='parent_hybrid',packed=True)
    assert len(owners)==2 and reports['observed']>0
    if factor:assert reports['clipped']>0
    else:assert reports['clipped']==0
    for trainer in owners:
        assert trainer._fused_grad_clipper.monitor_only==(factor==0)
        record=state.capture(trainer);assert record['values'] or method=='relora'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('factor',[0.,.5])
def test_public_clip_and_probe_options_reach_worker(tmp_path,monkeypatch,method,factor):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    from core.training.checkpoint_runtime import RUNTIME_KEY
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=dict(
        fused_grad_clip_factor=factor,fused_grad_clip_warmup_steps=1,per_parameter_grad_probe=True,grad_spike_log_factor=0.))
    payload=torch.load(next((tmp_path/'runs').rglob('*_optimizer.pt')),map_location='cpu',weights_only=True)
    record=payload[RUNTIME_KEY]['gradient_state']
    assert record['mode']==('clip' if factor else 'probe') and record['values']
    if factor:assert record['policy']['factor']==factor and record['policy']['warmup']==1
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_probe_with_gas_writes_at_complete_step_thirty(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    source(tmp_path,'native');owners,reports=instrument(monkeypatch)
    trainer=make_owner(tmp_path,tmp_path/'run',method)
    train(trainer,dataset(tmp_path),num_epochs=20,total_steps=30,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        sample_every_n_steps=0,save_every_n_steps=0,text_encoding_mode='onthefly_gpu',latent_encoding_mode='onthefly_gpu')
    rows=[json.loads(line) for line in (trainer.output_dir/'per_parameter_grad_probe.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows]==[30] and rows[0]['pre_clip_top_parameters']['by_norm']
    assert reports['observed']>0 and reports['clipped']>0
    assert not (trainer.output_dir/'grad_spikes.jsonl').exists() and not torch.cuda.is_initialized()


def test_large_cpu_parameter_norm_is_not_limited_by_fp32_reduction_error():
    from core.training.optimizers.fused_grad_norm import gradient_norm,FusedGradNormAccumulator
    generator=torch.Generator('cpu').manual_seed(17)
    param=torch.nn.Parameter(torch.zeros(393216));param.grad=torch.randn(param.shape,generator=generator)
    expected=torch.linalg.vector_norm(param.grad.double()).float()
    torch.testing.assert_close(gradient_norm(param.grad),expected,atol=0,rtol=0)
    observer=FusedGradNormAccumulator();observer.record(param)
    torch.testing.assert_close(observer.squared(param),param.grad.double().square().sum(),atol=0,rtol=2e-7)

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('damage',['legacy','missing','owner','count','changed_policy'])
def test_invalid_actual_runtime_refuses_before_new_forwards(tmp_path,monkeypatch,method,damage):
    import shutil
    from hashlib import sha256
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.training.ops import moss_image_ops as ops
    source(tmp_path,'parent_hybrid',packed=True)
    config=dict(fused_grad_clip_factor=.5,fused_grad_clip_warmup_steps=1,
        per_parameter_grad_probe=False,full_finetune_dequantize_int8_base=method in ('full','relora'))
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config)
    items=dataset(tmp_path)
    options=dict(num_epochs=8,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=2,text_encoding_mode='onthefly_gpu',latent_encoding_mode='onthefly_gpu')
    train(baseline,items,**options)
    spike_rows=[json.loads(line) for line in (baseline.output_dir/'grad_spikes.jsonl').read_text().splitlines()]
    assert baseline._grad_spike_log.factor==D['grad_spike_log_factor']
    assert any(row.get('clip',{}).get('clipped_parameters',0)>0 and row['batch'] and row['timesteps'] for row in spike_rows)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000004*'):shutil.copy2(path,folder/path.name)
    path=folder/'run_step_000004_optimizer.pt';payload=torch.load(path,map_location='cpu',weights_only=True)
    runtime=payload[RUNTIME_KEY];assert runtime['gradient_state']['values'] and runtime['gradients']
    if damage=='legacy':runtime['recipe'].pop('adaptive_gradient_clip');runtime.pop('gradient_state')
    elif damage=='missing':runtime.pop('gradient_state')
    elif damage=='owner':runtime['gradient_state']['owners'].pop(next(iter(runtime['gradient_state']['owners'])))
    elif damage=='count':next(iter(runtime['gradient_state']['values'].values()))['seen']=0
    else:config['fused_grad_clip_factor']=.9
    torch.save(payload,path)
    fingerprint=lambda:{p.name:sha256(p.read_bytes()).hexdigest() for p in folder.glob('*step_000004*')}
    before=fingerprint();forwards=[];original=ops.train_step
    def observe(*a,**k):forwards.append(True);return original(*a,**k)
    monkeypatch.setattr(ops,'train_step',observe)
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config)
    with pytest.raises(ValueError,match='MOSS gradient clip'):train(restored,items,'latest',**options)
    assert not forwards and not restored._fused_grad_clipper._scale and fingerprint()==before
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('factor,expected',[(0.,False),(1.5,True),(8.,False)])
def test_moss_spike_factor_selects_relative_median_outliers(tmp_path,factor,expected):
    from core.training.base_trainer import BaseTrainer
    trainer,_=owner(factor=0,probe=False);trainer.is_moss_image=True;trainer.output_dir=tmp_path;trainer.log_prefix='[CPU]'
    trainer.config['grad_spike_log_factor']=factor;BaseTrainer._setup_grad_spike_log(trainer)
    context=dict(epoch=0,loss=.1,learning_rate=.001,batch=[(dict(image_path='source.png',caption='caption',width=64,height=32),None)],timesteps=torch.tensor([.25]))
    for step in range(1,51):BaseTrainer._observe_grad_spike(trainer,1.,step=step,**context)
    BaseTrainer._observe_grad_spike(trainer,2.,step=51,**context)
    path=tmp_path/'grad_spikes.jsonl';assert path.exists()==expected
    if expected:
        row=json.loads(path.read_text());assert row['step']==51 and row['ratio']==2.
        assert row['batch'][0]['path']=='source.png' and row['batch'][0]['caption']=='caption' and row['timesteps']==[.25]

@pytest.mark.parametrize('magnitude',[1e-25,1e25])
def test_reusing_recorded_cpu_norm_keeps_relative_clip_identical(magnitude):
    from core.training.optimizers.fused_grad_norm import FusedGradNormAccumulator,attach_grad_norm_accumulator
    params=[torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    plain,recorded=[FusedGradClipper(2.,1) for _ in params]
    optimizer=torch.optim.SGD([params[1]],lr=.1);observer=FusedGradNormAccumulator();attach_grad_norm_accumulator(optimizer,observer)
    for values in ([3.,4.],[30.,40.]):
        for param in params:param.grad=torch.tensor(values)*magnitude
        observer.begin_step(True);observer.record(params[1])
        plain.clip(params[0]);recorded.clip(params[1],optimizer)
        torch.testing.assert_close(params[0].grad,params[1].grad,atol=0,rtol=0)
        torch.testing.assert_close(plain._scale[id(params[0])],recorded._scale[id(params[1])],atol=0,rtol=0)
