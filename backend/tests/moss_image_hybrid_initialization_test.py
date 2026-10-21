"""Actual CPU Hybrid fitting, immutable native storage and transactional restore."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from api.param_defaults import DIT_HYBRID_INITIALIZATION_DEFAULTS as D
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.rewiring.inspect import inspect_model
from core.rewiring.moss_initialization import initialize_loaded_moss
from core.rewiring.moss_initialization_io import source_info
from core.rewiring.fitting import InitializationCancelled
from core.rewiring.spec import validate_spec
from moss_image_reference_generation_test import equipped


def fixture(root,packed=False,sharded=False):
    parts,*_=equipped(root)
    config=dict(parts['transformer'].config)
    config={key:value for key,value in config.items() if not key.startswith('_')}
    config.update(num_layers=4,dim=256 if packed else 32,ffn_dim=256 if packed else 64,num_heads=4 if packed else 2)
    model=MOSSImageTransformer(**config)
    folder=root/'base'/'transformer';entry=folder/'diffusion_pytorch_model.safetensors'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    if packed:
        from core.models.moss_image.conversion import convert_shard
        original=root/'original.safetensors';save_file(model.state_dict(),str(original));entry.unlink()
        convert_shard(original,entry,config,expected_keys=model.state_dict(),provenance=dict(test=True))
    else:save_file(model.state_dict(),str(entry))
    if sharded:
        from core.models.common.quantized_export import ShardWriter
        with safe_open(str(entry),framework='pt',device='cpu') as handle:
            state={name:handle.get_tensor(name) for name in handle.keys()};metadata=handle.metadata() or {}
        entry.unlink();writer=ShardWriter(str(entry),metadata,200000)
        for name,value in state.items():writer.add(name,value)
        writer.close()
    parts['transformer']=load_transformer(root/'base',dtype=torch.float32)
    items=[]
    for index,color in enumerate(('red','blue')):
        image=root/f'{index}.png';Image.new('RGB',(80,64),color).save(image)
        items.append(dict(image_path=str(image),caption='a cat' if index==0 else 'cat'))
    options=dict(deepcopy(D),output_name='initialized',sample_count=2,holdout_count=1,resolution=64,
        additional_resolutions=[],optimizer='adamw',stochastic_rounding=False,attention_backend='native',teacher_steps=2,
        phases=[dict(kind='data_noising',updates=2,learning_rate=.01,skip_learning_rate_multiplier=1.),
                dict(kind='native_trajectory',updates=2,learning_rate=.01,skip_learning_rate_multiplier=1.)])
    spec=inspect_model(root/'base')['hybrid_default_spec']
    return parts,spec,items,options


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('sharded',[False,True])
@pytest.mark.parametrize('protected',[False,True])
def test_native_fitting_preserves_base_and_restores_loaded_model(tmp_path,monkeypatch,packed,sharded,protected):
    parts,spec,items,options=fixture(tmp_path,packed,sharded)
    if protected and not spec.get('phase_regions'):
        spec=validate_spec(dict(spec,preserve_output='gated_teacher_v1'))
    roots=[parts[key] for key in ('transformer','text_encoder','vae')]
    before=[{name:value.clone() for name,value in root.state_dict().items()} for root in roots]
    modes=[(module,module.training) for root in roots for module in root.modules()]
    flags=[(parameter,parameter.requires_grad) for root in roots for parameter in root.parameters()]
    import core.rewiring.moss_initialization as implementation
    original_fit=implementation.fit_teacher_modules;initial={}
    def observe(model,*args,**kwargs):
        initial.update({key:value.clone() for key,value in model.rewiring_modules.state_dict().items()})
        arguments=list(args);predict=arguments[1];student_calls=[]
        def student(network,*inputs):
            if network is model:
                if model._residual_unet_spec.get('preserve_output'):
                    assert all(bool(gate.coarse_only) for gate in model.rewiring_preservation.regions.values())
                else:assert not hasattr(model,'rewiring_preservation')
                student_calls.append(1)
            return predict(network,*inputs)
        arguments[1]=student
        result=original_fit(model,*arguments,**kwargs)
        assert len(student_calls)==sum(phase['updates'] for phase in options['phases'])
        return result
    monkeypatch.setattr(implementation,'fit_teacher_modules',observe)
    probe=dict(hidden_states=torch.randn(1,8,4,4,generator=torch.Generator().manual_seed(22)),
        timestep=torch.tensor([500.]),encoder_hidden_states=torch.ones(1,3,256),encoder_attention_mask=torch.ones(1,3,dtype=torch.bool))
    expected_prediction={};original_export=implementation.export_initialized_moss
    def inspect_export(model,*args,**kwargs):
        with torch.no_grad():expected_prediction['value']=model(**probe).sample.clone()
        return original_export(model,*args,**kwargs)
    monkeypatch.setattr(implementation,'export_initialized_moss',inspect_export)
    rng=torch.get_rng_state().clone();events=[]
    result=initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,events.append,lambda:False,execution_device='cpu')
    torch.testing.assert_close(torch.get_rng_state(),rng,atol=0,rtol=0)
    for root,expected in zip(roots,before):
        assert root.state_dict().keys()==expected.keys()
        for name,value in root.state_dict().items():torch.testing.assert_close(value,expected[name],atol=0,rtol=0)
    assert all(module.training==mode for module,mode in modes)
    assert all(parameter.requires_grad==flag for parameter,flag in flags)
    assert not hasattr(parts['transformer'],'_residual_unet_spec')
    assert [event['phase'] for event in events if event['stage']=='fitting']==['data_noising']*2+['native_trajectory']*2
    loaded=load_transformer(result['model_path'],dtype=torch.float32)
    assert loaded._hybrid_initialization==result['initialization']
    assert inspect_model(result['model_path'])['initialization']==result['initialization']
    assert loaded._residual_unet_spec==spec
    with torch.no_grad():torch.testing.assert_close(loaded(**probe).sample,expected_prediction['value'],atol=1e-6,rtol=1e-6)
    if spec.get('preserve_output'):
        assert all(float(gate.gate.detach())==0. and not bool(gate.coarse_only)
            for gate in loaded.rewiring_preservation.regions.values())
    else:assert not hasattr(loaded,'rewiring_preservation')
    assert any(not torch.equal(value,initial[name]) for name,value in loaded.rewiring_modules.state_dict().items())
    assert any(torch.count_nonzero(value) for name,value in loaded.rewiring_modules.state_dict().items() if name.endswith('weight'))
    for name,value in before[0].items():torch.testing.assert_close(loaded.state_dict()[name],value,atol=0,rtol=0)
    if packed:
        assert loaded._moss_dit_execution['targets']
        assert not hasattr(parts['transformer'],'_moss_dit_execution')
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.conditioning import decode_latents
    exported=load_components(result['model_path'],torch_dtype=torch.float32)
    with torch.no_grad():
        sampled=sample_latents(exported['transformer'],exported['scheduler'],probe['encoder_hidden_states'],probe['encoder_attention_mask'],
            negative=torch.zeros_like(probe['encoder_hidden_states']),negative_mask=probe['encoder_attention_mask'],height=64,width=64,
            steps=2,cfg=2.,generator=torch.Generator().manual_seed(77),uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,
            sampler='euler',schedule_type='uniform',cancel_check=lambda:None)
        pixels=decode_latents(exported['vae'],sampled)
    assert pixels.shape==(1,3,64,64) and torch.isfinite(pixels).all()
    assert not list(tmp_path.glob('.moss-hybrid-init-*'))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('stage',['encoding_latents','teacher_trajectory','fitting','saving'])
def test_cancel_restores_all_native_owners_without_publication(tmp_path,stage):
    parts,spec,items,options=fixture(tmp_path)
    before={key:value.clone() for key,value in parts['transformer'].state_dict().items()}
    stopped=False
    def progress(event):
        nonlocal stopped
        if event['stage']==stage:stopped=True
    with pytest.raises(InitializationCancelled):
        initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,progress,lambda:stopped,execution_device='cpu')
    assert not (tmp_path/options['output_name']).exists()
    assert not hasattr(parts['transformer'],'_residual_unet_spec')
    for name,value in parts['transformer'].state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)


@pytest.mark.parametrize('damage',['weights','gradient','topology'])
def test_invalid_loaded_source_is_never_mutated(tmp_path,damage):
    parts,spec,items,options=fixture(tmp_path)
    model=parts['transformer'];parameter=next(model.parameters())
    if damage=='weights':parameter.data.add_(1)
    elif damage=='gradient':parameter.grad=torch.ones_like(parameter)
    else:
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model,spec)
    before={key:value.clone() for key,value in model.state_dict().items()}
    with pytest.raises(ValueError):
        initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,lambda event:None,lambda:False,execution_device='cpu')
    assert model.state_dict().keys()==before.keys()
    for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)
    if damage=='gradient':torch.testing.assert_close(parameter.grad,torch.ones_like(parameter))


def test_public_source_contract_and_dispatch_uses_cpu(tmp_path):
    from api import hybrid_initialization_job as job
    parts,spec,items,options=fixture(tmp_path)
    manager=SimpleNamespace(current_model_info=dict(type='moss_image',source=str(tmp_path/'base')),moss_image_components=parts)
    options.update(model_path=str(tmp_path/'base'),spec=spec)
    source,actual,checked=job._checked_source(manager,options)
    result=job.execute(actual,source,checked,items,options,lambda event:None,lambda:False,execution_device='cpu')
    assert Path(result['model_path']).is_file()
    assert 'moss_image' in job.INITIALIZER_ARCHITECTURES

@pytest.mark.parametrize('storage',['gpu','cpu','recompute'])
@pytest.mark.parametrize('detail',[None,'adaptive_parent_v1'])
def test_mixed_resolution_skip_and_detail_initialization(tmp_path,storage,detail):
    from core.models.moss_image.residual_unet import native_config
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.hybrid_spec import default_hybrid_spec,build_hybrid_spec
    parts,_,items,options=fixture(tmp_path)
    base=build_spec('moss_image',[dict(name='main',block_count=4)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],
        native_config(parts['transformer']),detail_skip=detail)
    original=default_hybrid_spec(base,dict(main=32))
    spec=build_hybrid_spec(base,stream_widths=original['stream_widths'],boundaries=original['boundaries'],
        refiners=original['refiners'],skips=[dict(id='skip',stream='main',source_after=0,destination_before=3,rank=8,storage=storage)])
    options['additional_resolutions']=[128]
    for phase in options['phases']:phase['skip_learning_rate_multiplier']=.25
    shapes=[]
    def capture(module,args,kwargs,output):
        if getattr(module,'_residual_unet_spec',None) is not None:shapes.append(kwargs['hidden_states'].shape[-1])
    hook=parts['transformer'].register_forward_hook(capture,with_kwargs=True)
    try:result=initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,lambda e:None,lambda:False,execution_device='cpu')
    finally:hook.remove()
    assert set(shapes)=={4,8}
    loaded=load_transformer(result['model_path'],dtype=torch.float32)
    assert loaded._residual_unet_spec==spec
    assert loaded._hybrid_initialization['recipe']['settings']['additional_resolutions']==[128]
    assert not hasattr(parts['transformer'],'rewiring_detail_gates')
    if detail:assert hasattr(loaded,'rewiring_detail_gates')


@pytest.mark.parametrize('damage',['source','fitted','destination','publication'])
def test_save_failure_restores_native_and_never_overwrites(tmp_path,monkeypatch,damage):
    parts,spec,items,options=fixture(tmp_path)
    state={name:value.clone() for name,value in parts['transformer'].state_dict().items()}
    if damage=='publication':
        import core.rewiring.moss_initialization as implementation
        def fail(*args,**kwargs):raise OSError('publication failed')
        monkeypatch.setattr(implementation,'export_initialized_moss',fail)
    def progress(event):
        if event['stage']!='saving':return
        if damage=='source':
            path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
            with safe_open(str(path),framework='pt',device='cpu') as handle:
                changed={name:handle.get_tensor(name) for name in handle.keys()};metadata=handle.metadata() or {}
            key=next(name for name,value in changed.items() if value.is_floating_point())
            changed[key]=changed[key]+1
            save_file(changed,str(path),metadata=metadata)
        elif damage=='fitted':
            with torch.no_grad():next(parts['transformer'].rewiring_modules.parameters()).add_(1)
        elif damage=='destination':
            target=tmp_path/options['output_name'];target.mkdir();(target/'owner.txt').write_text('keep')
    with pytest.raises((ValueError,FileExistsError,OSError)):
        initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,progress,lambda:False,execution_device='cpu')
    assert not hasattr(parts['transformer'],'rewiring_modules')
    for name,value in state.items():torch.testing.assert_close(parts['transformer'].state_dict()[name],value,atol=0,rtol=0)
    assert not list(tmp_path.glob('.moss-hybrid-init-*'))
    if damage=='destination':assert (tmp_path/'initialized'/'owner.txt').read_text()=='keep'
    else:assert not (tmp_path/'initialized').exists()


@pytest.mark.parametrize('outcome',['complete','cancel','failure'])
def test_real_job_lifecycle_and_cpu_manager_device(tmp_path,monkeypatch,outcome):
    import threading
    from api import hybrid_initialization_job as job,routes
    from core.model_state_coordinator import ModelStateCoordinator,ModelStateBusyError
    parts,spec,items,options=fixture(tmp_path)
    manager=SimpleNamespace(current_model_info=dict(type='moss_image',source=str(tmp_path/'base')),
        moss_image_components=parts,device='cpu',_load_model_lock=threading.Lock())
    options.update(model_path=str(tmp_path/'base'),spec=spec)
    coordinator=ModelStateCoordinator();monkeypatch.setattr(job,'model_state_coordinator',coordinator)
    monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    monkeypatch.setattr(job,'_job',None);monkeypatch.setattr(job,'_thread',None);monkeypatch.setattr(job,'_cancel',threading.Event())
    entered=threading.Event();release=threading.Event();execute=job.execute
    def observe(*args,**kwargs):
        assert kwargs['execution_device']=='cpu';entered.set();assert release.wait(10)
        if outcome=='failure':raise OSError('job failed')
        return execute(*args,**kwargs)
    monkeypatch.setattr(job,'execute',observe)
    snapshot=job.start(manager,options,items)
    try:
        assert entered.wait(10)
        with pytest.raises(ModelStateBusyError):coordinator.begin_generation()
        if outcome=='cancel':job.cancel(snapshot['job_id'])
    finally:release.set();job._thread.join(20)
    assert not job.job_is_running()
    assert job.status()['state']==dict(complete='completed',cancel='cancelled',failure='failed')[outcome]
    assert coordinator.snapshot()['mutation'] is None
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('component',['text_encoder','vae','tokenizer'])
def test_external_component_override_refuses_before_fitting(tmp_path,component):
    parts,spec,items,options=fixture(tmp_path)
    parts['component_paths'][component]=str(tmp_path/'external')
    with pytest.raises(ValueError,match='component paths'):
        initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,lambda event:None,lambda:False,execution_device='cpu')

@pytest.mark.parametrize('packed',[False,True])
def test_bf16_stochastic_rounding_fitting_and_reload(tmp_path,packed):
    parts,spec,items,options=fixture(tmp_path,packed)
    parts['transformer']=load_transformer(tmp_path/'base',dtype=torch.bfloat16)
    options['stochastic_rounding']=True
    before={name:value.clone() for name,value in parts['transformer'].state_dict().items()}
    result=initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,lambda event:None,lambda:False,execution_device='cpu')
    loaded=load_transformer(result['model_path'],dtype=torch.bfloat16)
    assert loaded._hybrid_initialization['recipe']['settings']['stochastic_rounding'] is True
    assert all(torch.isfinite(value).all() for value in loaded.rewiring_modules.parameters())
    for name,value in before.items():torch.testing.assert_close(parts['transformer'].state_dict()[name],value,atol=0,rtol=0)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_stochastic_adamw_matches_native_fp32_update_and_rounding(dtype):
    from core.rewiring.moss_initialization_optimizer import StochasticAdamW
    from core.training.optimizers.stochastic_rounding import copy_stochastic_bf16
    values=[torch.nn.Parameter(torch.tensor([1.,2.,3.],dtype=dtype)),torch.nn.Parameter(torch.tensor([-.1,.2,.7],dtype=dtype))]
    groups=[dict(params=[value],lr=.01*(index+1)) for index,value in enumerate(values)]
    actual=StochasticAdamW(groups,weight_decay=.03)
    expected_values=[torch.nn.Parameter(value.float().clone()) for value in values]
    expected=torch.optim.AdamW([dict(params=[value],lr=.01*(index+1)) for index,value in enumerate(expected_values)],weight_decay=.03,foreach=False)
    for step in range(3):
        for index,(value,reference) in enumerate(zip(values,expected_values)):
            reference.data.copy_(value.float());value.grad=torch.tensor([.1,-.2,.3],dtype=dtype)*(step+1+index)
            reference.grad=value.grad.float()
        expected.step();state=torch.get_rng_state().clone()
        rounded=[]
        for value in expected_values:
            target=torch.empty_like(value,dtype=dtype)
            if dtype==torch.bfloat16:copy_stochastic_bf16(target,value)
            else:target.copy_(value)
            rounded.append(target)
        torch.set_rng_state(state);actual.step()
        for value,reference in zip(values,rounded):torch.testing.assert_close(value,reference,atol=0,rtol=0)
        for value,reference in zip(values,expected_values):
            for key in ('exp_avg','exp_avg_sq','step'):
                torch.testing.assert_close(actual.state[value][key],expected.state[reference][key],atol=0,rtol=0)
    assert actual.param_groups==groups or len(actual.param_groups)==2

@pytest.mark.parametrize('form',['file','index'])
@pytest.mark.parametrize('packed',[False,True])
def test_direct_checkpoint_and_index_sources(tmp_path,form,packed):
    from api import hybrid_initialization_job as job
    from core.models.moss_image.residual_unet import native_config
    parts,spec,items,options=fixture(tmp_path,packed,sharded=form=='index')
    folder=tmp_path/'base'/'transformer'
    source=folder/('diffusion_pytorch_model.safetensors.index.json' if form=='index' else 'diffusion_pytorch_model.safetensors')
    if not packed:
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(parts['transformer'])))
        if form=='file':save_file(parts['transformer'].state_dict(),str(source),metadata=metadata)
        else:
            value=json.loads(source.read_text());value.setdefault('metadata',{}).update(metadata);source.write_text(json.dumps(value))
    manager=SimpleNamespace(current_model_info=dict(type='moss_image',source=str(source)),moss_image_components=parts)
    options.update(model_path=str(source),spec=spec)
    selected,actual,declaration=job._checked_source(manager,options)
    result=job.execute(actual,selected,declaration,items,options,lambda event:None,lambda:False,execution_device='cpu')
    loaded=load_transformer(result['model_path'],dtype=torch.float32)
    assert loaded._hybrid_initialization==result['initialization']
    assert Path(result['model_path']).parent==folder/'initialized'

@pytest.mark.parametrize('damage',['flag_dtype','flag_shape','gate_nonfinite'])
def test_protected_export_refuses_corrupted_structural_state_and_restores_native(tmp_path,monkeypatch,damage):
    parts,spec,items,options=fixture(tmp_path)
    spec=validate_spec(dict(spec,preserve_output='gated_teacher_v1'))
    model=parts['transformer'];before={name:value.clone() for name,value in model.state_dict().items()}
    import core.rewiring.moss_initialization as implementation
    original=implementation.export_initialized_moss
    def corrupt(network,*args,**kwargs):
        gate=next(iter(network.rewiring_preservation.regions.values()))
        if damage=='flag_dtype':gate.coarse_only=torch.tensor(0.)
        elif damage=='flag_shape':gate.coarse_only=torch.tensor([False])
        else:
            with torch.no_grad():gate.gate.fill_(float('nan'))
        return original(network,*args,**kwargs)
    monkeypatch.setattr(implementation,'export_initialized_moss',corrupt)
    with pytest.raises(ValueError,match='scalar booleans|finite floating weights'):
        initialize_loaded_moss(parts,tmp_path/'base',spec,items,options,lambda _:None,lambda:False,execution_device='cpu')
    assert not (tmp_path/options['output_name']).exists() and not list(tmp_path.glob('.moss-hybrid-init-*'))
    assert not hasattr(model,'rewiring_preservation') and not hasattr(model,'rewiring_modules')
    for name,value in before.items():assert torch.equal(model.state_dict()[name],value)
