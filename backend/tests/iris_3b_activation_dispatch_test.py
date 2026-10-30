"""Iris dispatch policy with virtual telemetry; no physical CUDA transfer claim."""
from contextlib import contextmanager
from types import SimpleNamespace,MethodType
from pathlib import Path
import pytest
import torch
from core.training.base_trainer import BaseTrainer
from iris_3b_full_trainer_test import setup,cpu_threads


def owner(**overrides):
    instance=SimpleNamespace(device='cuda:2',arch=SimpleNamespace(name='iris_3b'),
        activation_dispatch_enable=True,activation_dispatch_allow_batch_reduction=True,
        activation_dispatch_margin_gb=1.,activation_dispatch_seed_coef=.001,
        activation_dispatch_residual_frac=.75,activation_dispatch_threshold_mb=4,
        activation_offload_transfer_mode='sync',activation_offload_pinned_budget_mb=128,
        _activation_async_offloader=None,activation_dispatcher=None,debug_vram=False,
        log_prefix='[Iris oracle]',**overrides)
    instance._actdispatch_workload_key=BaseTrainer._actdispatch_workload_key
    instance._activation_dispatcher_for_family=MethodType(BaseTrainer._activation_dispatcher_for_family,instance)
    return instance


def telemetry(monkeypatch,free=8.,peak=5.):
    events=[];contexts=[];engines=[];gb=1024**3
    def read(name,value):
        def call(device):
            assert torch.device(device)==torch.device('cuda:2'),(name,device)
            events.append(name)
            return value
        return call
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    for name,value in [('memory_allocated',2*gb),('memory_reserved',3*gb),
        ('mem_get_info',(free*gb,24*gb)),('get_device_properties',SimpleNamespace(total_memory=24*gb)),
        ('max_memory_allocated',peak*gb),('reset_peak_memory_stats',None)]:
        monkeypatch.setattr(torch.cuda,name,read(name,value))
    def cap(fraction,device):
        assert device==2
        assert fraction==pytest.approx(min(23,free+2)/24)
        events.append('cap')
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',cap)
    @contextmanager
    def offload(enabled,**kwargs):
        contexts.append((enabled,kwargs))
        try:yield
        finally:
            if enabled:kwargs['stats']['bytes']=2*gb
    monkeypatch.setattr('core.memory_management.offload_activations',offload)
    def engine(budget):
        result=SimpleNamespace(budget=budget);engines.append(result);return result
    monkeypatch.setattr('core.memory_management.AsyncActivationOffloader',engine)
    return events,contexts,engines


def test_unindexed_cuda_sets_default_device_cap(monkeypatch):
    telemetry(monkeypatch)
    current=owner();current.device='cuda'
    # All telemetry accepts the implicit device; the cap API accepts None.
    gb=1024**3
    for name,value in [('memory_allocated',2*gb),('memory_reserved',3*gb),
        ('mem_get_info',(8*gb,24*gb)),('get_device_properties',SimpleNamespace(total_memory=24*gb)),
        ('reset_peak_memory_stats',None)]:
        monkeypatch.setattr(torch.cuda,name,lambda *a,_value=value:_value)
    calls=[]
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',lambda fraction,device:calls.append((fraction,device)))
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    cm.__exit__(None,None,None)
    assert calls==[(pytest.approx(10/24),None)]
    assert current._actdispatch_allocator_capped
    assert not torch.cuda.is_initialized()


def test_failed_allocator_cap_refuses_forward_and_can_retry(monkeypatch):
    events,contexts,_=telemetry(monkeypatch)
    current=owner()
    def fail(*args):raise RuntimeError('driver refused cap')
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',fail)
    with pytest.raises(RuntimeError,match='without a CUDA allocator cap') as error:
        BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    assert str(error.value.__cause__)=='driver refused cap'
    assert not getattr(current,'_actdispatch_allocator_capped',False)
    assert contexts==[]
    telemetry(monkeypatch)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    cm.__exit__(None,None,None)
    assert current._actdispatch_allocator_capped
    assert not torch.cuda.is_initialized()


def test_allocator_cap_tracks_other_clients_and_releases_excess_cache(monkeypatch):
    telemetry(monkeypatch)
    current=owner();calls=[];released=[]
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',lambda fraction,device:calls.append((fraction,device)))
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:released.append(True))
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    cm.__exit__(None,None,None)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(.5*1024**3,24*1024**3))
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    cm.__exit__(None,None,None)
    assert calls==[(pytest.approx(10/24),2),(pytest.approx(2.5/24),2)]
    assert released==[True]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('free,mode,micro',[(8.,'fast',None),(5.5,'offload',None),(2.5,'escalate',2)])
@pytest.mark.parametrize('transfer',['sync','async'])
def test_selected_gpu_policy_context_and_measured_calibration(monkeypatch,free,mode,micro,transfer):
    events,contexts,engines=telemetry(monkeypatch,free)
    current=owner();current.activation_offload_transfer_mode=transfer
    pixels=torch.zeros(4,3,32,48)
    cm,info=BaseTrainer._activation_dispatch_begin(current,pixels)
    assert info[:5]==[32,48,4,mode,micro] and info[9]=='iris_3b'
    assert current.activation_dispatcher.budget==24.
    assert current.activation_dispatcher.base_act(32,48,4)==pytest.approx(4*32*48*.001)
    assert contexts[-1][0]==(mode!='fast')
    options=contexts[-1][1]
    assert options['threshold_bytes']==4*1024**2 and options['transfer_mode']==transfer
    assert options['pinned_budget_bytes']==128*1024**2
    assert len(engines)==int(mode!='fast' and transfer=='async')
    BaseTrainer._activation_dispatch_end(current,cm,info)
    executed=micro or 4
    expected_base=3.*4/executed+(2. if mode!='fast' else 0.)
    assert current.activation_dispatcher.base_act(32,48,4)==pytest.approx(expected_base)
    assert events==['memory_allocated','mem_get_info','memory_reserved','get_device_properties','cap','reset_peak_memory_stats','max_memory_allocated']
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fixed',[True,False])
def test_escalation_preserves_fixed_or_fused_batch_and_excludes_lowered_threshold_fit(monkeypatch,fixed):
    events,contexts,engines=telemetry(monkeypatch,free=2.5)
    current=owner()
    if fixed:current.activation_dispatch_allow_batch_reduction=False
    else:current.fused_optimizer_groups=object()
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    assert info[3:5]==['escalate',None]
    assert contexts[-1][1]['threshold_bytes']==256*1024
    BaseTrainer._activation_dispatch_end(current,cm,info)
    assert current.activation_dispatcher.base_act(32,48,4)==pytest.approx(5.)
    assert current.activation_dispatcher._offload_cache=={}


def test_async_engine_reused_and_predictors_are_family_isolated(monkeypatch):
    events,contexts,engines=telemetry(monkeypatch,free=5.5)
    current=owner();current.activation_offload_transfer_mode='async'
    for _ in range(2):
        cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
        BaseTrainer._activation_dispatch_end(current,cm,info)
    assert len(engines)==1 and contexts[0][1]['async_engine'] is contexts[1][1]['async_engine']
    iris=current._activation_dispatchers['iris_3b']
    other=current._activation_dispatcher_for_family('image',24.)
    assert other is not iris and other._act_cache=={}


def test_cpu_owner_never_reads_cuda_even_when_another_gpu_is_available(monkeypatch):
    current=owner();current.device='cpu'
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    for name in ['memory_allocated','memory_reserved','mem_get_info','get_device_properties','set_per_process_memory_fraction']:
        monkeypatch.setattr(torch.cuda,name,lambda *a,**k:pytest.fail('CPU dispatch read CUDA'))
    assert BaseTrainer._activation_dispatch_begin(current,torch.zeros(2,3,32,48))==(None,None)


@pytest.mark.parametrize('method',['lora','full_finetune'])
def test_api_yaml_edit_actual_constructor_preserves_all_dispatch_options(tmp_path,monkeypatch,method):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    initial,data,root=setup(tmp_path,monkeypatch,'cpu_prefetch');initial.cleanup()
    options=dict(activation_dispatch_enable=True,activation_dispatch_allow_batch_reduction=False,
        activation_dispatch_margin_gb=2.5,activation_dispatch_seed_coef=.001,
        activation_dispatch_residual_frac=.6,activation_dispatch_threshold_mb=2,
        activation_offload_transfer_mode='async',activation_offload_pinned_budget_mb=128)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=1,**options)
    gen=TrainingConfigGenerator();generate=gen.generate_lora_config if method=='lora' else gen.generate_full_finetune_config
    document=yaml.safe_load(generate(request.model_dump(),run_name='dispatch',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[dict(dataset_id=1,path=str(tmp_path))]))
    process=document['config']['process'][0];restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in options.items():assert process['train'][key]==restored[key]==value
    cls=LoRATrainer if method=='lora' else FullParameterTrainer
    trainer=cls(model_path=str(root),output_dir=str(tmp_path/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',train_config=options)
    try:
        for key,value in options.items():assert getattr(trainer,key)==value
        assert trainer._activation_async_offloader is None
        monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
        for name in ['memory_allocated','memory_reserved','mem_get_info','get_device_properties']:
            monkeypatch.setattr(torch.cuda,name,lambda *a,**k:pytest.fail('CPU trainer read CUDA'))
        assert trainer._activation_dispatch_begin(torch.zeros(1,3,32,32))==(None,None)
    finally:trainer.cleanup()


INVALID=[('activation_dispatch_enable','false'),('activation_dispatch_allow_batch_reduction',1),
    ('activation_dispatch_margin_gb',-1.),('activation_dispatch_margin_gb',float('nan')),
    ('activation_dispatch_seed_coef',float('inf')),('activation_dispatch_seed_coef',True),
    ('activation_dispatch_residual_frac',-.1),('activation_dispatch_residual_frac',1.1),
    ('activation_dispatch_threshold_mb',-1),('activation_dispatch_threshold_mb',1.5),
    ('activation_offload_pinned_budget_mb',63),('activation_offload_pinned_budget_mb',16385),
    ('activation_offload_transfer_mode','bad')]


@pytest.mark.parametrize('key,value',INVALID)
def test_raw_and_constructor_refuse_dispatch_settings_before_weight_load(tmp_path,monkeypatch,key,value):
    from core.training.activation_dispatch_config import validate_options
    from core.training.train_runner import _prepare_training_process_config
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    from core.training.full_parameter_trainer import FullParameterTrainer
    options={key:value}
    with pytest.raises(ValueError,match=key):validate_options(options)
    document=dict(config=dict(process=[dict(train=options,datasets=[])]))
    with pytest.raises(ValueError,match=key):_prepare_training_process_config(document,'missing-model')
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'iris.safetensors')
    monkeypatch.setattr('core.models.iris_3b.loader.load_components',lambda *a,**k:pytest.fail('loaded weights'))
    with pytest.raises(ValueError,match=key):
        FullParameterTrainer(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=options)


@pytest.mark.parametrize('key,value',[row for row in INVALID if not isinstance(row[1],bool)
    and row[0] not in {'activation_dispatch_enable','activation_dispatch_allow_batch_reduction'}])
def test_api_refuses_invalid_dispatch_numbers_and_mode(tmp_path,key,value):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError,match=key):
        TrainingRunCreateRequest(base_model_path=str(tmp_path/'missing'),training_method='lora',**{key:value})


def test_dispatch_bounds_and_defaults_match_openapi_and_accept_endpoints():
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.activation_dispatch_config import validate_options
    runtime=TrainingRunCreateRequest.model_json_schema()['properties']
    public=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in ['margin_gb','seed_coef','residual_frac','threshold_mb']:
        name='activation_dispatch_'+key
        assert runtime[name]['default']==public[name]['default']==TRAINING_DEFAULTS[name]
        assert runtime[name]['minimum']==public[name]['minimum']==0
        assert runtime[name]['description']==public[name]['description']
    assert runtime['activation_dispatch_residual_frac']['maximum']==public['activation_dispatch_residual_frac']['maximum']==1
    for fraction in [0.,1.]:
        validate_options(dict(activation_dispatch_margin_gb=0.,activation_dispatch_seed_coef=0.,
            activation_dispatch_residual_frac=fraction,activation_dispatch_threshold_mb=0,
            activation_offload_pinned_budget_mb=64))
    validate_options(dict(activation_offload_transfer_mode='ASYNC',activation_offload_pinned_budget_mb=16384))
