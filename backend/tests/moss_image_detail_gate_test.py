"""Adaptive MOSS boundaries keep complete structural training and generation state."""
from copy import deepcopy
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config,parameter_counts
from core.rewiring.spec import validate_spec
from core.models.moss_image.detail_adapters import NAME,KEY
from moss_image_native_structural_adapter_test import native_source,assert_generation
from moss_image_reference_training_test import owner as shared_owner
from moss_image_unet_partition_test import data
from moss_image_control_training_test import train


def source(root,profile='residual',*,equipped=False,packed=False):
    old=native_source(root,'hybrid' if profile=='hybrid' else 'residual',packed)
    model=load_transformer(root/'base',dtype=torch.float32)
    if profile=='parent':
        from moss_image_parent_grid_test import parent_spec
        old=parent_spec(model)
    spec=validate_spec(dict(old,detail_skip='adaptive_parent_v1'))
    if equipped:
        restore_topology(model,spec)
        with torch.no_grad():
            for gate in model.rewiring_detail_gates.regions.values():gate.coefficients.copy_(torch.tensor([-.2,.1,.3,-.1]))
        path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        metadata.update(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
        save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)
    return old,spec


def owner(root,folder,method,spec,*,resume=None,model_path=None,dtype='fp32',partition=False):
    return shared_owner(root,folder,method,text=True,resume=resume,model_path=model_path,dtype=dtype,
        use_reference_images=False,use_ema=True,dit_rewiring_mode='inherit' if method=='controlnet' or spec.get('parent_grid') else 'configure',
        dit_rewiring_spec=spec,text_encoding_mode='onthefly_gpu',cfg_uncond_drop_rate=.3,
        dit_partition_training_enabled=partition,dit_partition_mode='fixed',dit_partition_fixed_count=2)


def run(trainer,items,resume=None,**extra):
    train(trainer,items,resume,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=2,text_encoding_mode='onthefly_gpu',base_resolutions=[64],**extra)


@pytest.mark.parametrize('profile',['residual','hybrid','parent'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_moss_identity_live_gate_gradients_and_exact_artifact(tmp_path,profile,dtype):
    old,spec=source(tmp_path,profile)
    model=load_transformer(tmp_path/'base',dtype=dtype);restore_topology(model,old)
    if profile=='parent':
        with torch.no_grad():model.parent_token_io.features.fine_input.weight.normal_(std=.01)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    x=torch.randn(1,8,8,8,dtype=dtype);text=torch.randn(1,5,model.config.text_dim,dtype=dtype)
    t=torch.tensor([400.]);mask=torch.ones(1,5,dtype=torch.bool)
    with torch.no_grad():expected=model(x,t,text,mask).sample
    restore_topology(model,spec)
    actual=model(x,t,text,mask).sample
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.rewiring_detail_gates.parameters())
    with torch.no_grad():
        for p in model.rewiring_detail_gates.parameters():p.copy_(torch.tensor([-.3,.2,.1,.4]))
    state=deepcopy(model.state_dict())
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(state,str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    loaded=load_transformer(tmp_path/'base',dtype=dtype)
    for key,value in state.items():assert torch.equal(value,loaded.state_dict()[key])
    torch.testing.assert_close(model(x,t,text,mask).sample,loaded(x,t,text,mask).sample,atol=0,rtol=0)
    counts=parameter_counts(native_config(model),spec)
    assert counts['topology_parameters']['detail_skip']==4*len(spec['regions'])
    assert all(p.dtype==torch.float32 for p in loaded.rewiring_detail_gates.parameters())


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_detail_training_pending_resume_ema_and_generation(tmp_path,profile,method):
    _,spec=source(tmp_path,profile,equipped=method=='controlnet');items=data(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,spec,partition=profile=='hybrid')
    before=deepcopy(baseline.transformer.rewiring_detail_gates.state_dict())
    run(baseline,items)
    changed=any(not torch.equal(value,baseline.transformer.rewiring_detail_gates.state_dict()[key]) for key,value in before.items())
    assert changed==(method!='controlnet')
    files=[path for path in baseline.output_dir.glob('*step_000002.safetensors') if '_ema_' not in path.name]
    assert len(files)==1
    if method in ('lora','relora'):
        with safe_open(str(files[0]),framework='pt',device='cpu') as handle:
            assert handle.metadata()[KEY]=='1' and any(key.startswith(NAME+'.') for key in handle.keys())
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    model_path=destination/files[0].name if method=='full_finetune' else None
    resumed=owner(tmp_path,destination,method,spec,resume='latest',model_path=model_path,partition=profile=='hybrid')
    run(resumed,items,'latest')
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    for target in ('transformer','text_encoder')+ (('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=2e-6,rtol=2e-6)
    if method in ('lora','relora'):
        path=next(path for path in baseline.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
        assert_generation(tmp_path,baseline,path)


@pytest.mark.parametrize('damage',['missing','shape','nan','undeclared','strength','range','duplicate','cancel'])
def test_adaptive_payload_failure_and_cancel_restore_original_base(tmp_path,damage):
    _,spec=source(tmp_path);items=data(tmp_path);trainer=owner(tmp_path,tmp_path/'run','lora',spec)
    train(trainer,items,total_steps=1,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    path=trainer.output_dir/'run_step_000001.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(path));key=next(key for key in values if key.startswith(NAME+'.'))
    if damage=='missing':values={key:value for key,value in values.items() if not key.startswith(NAME+'.')}
    elif damage=='shape':values[key]=torch.zeros(3)
    elif damage=='nan':values[key]=torch.full_like(values[key],float('nan'))
    elif damage=='undeclared':metadata.pop(KEY)
    bad=tmp_path/'bad.safetensors';save_file(values,str(bad),metadata=metadata)
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    original={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    pointers={name:{key:value.data_ptr() for key,value in parts[name].named_parameters()} for name in original}
    loras=[dict(path=str(bad),strength=.5 if damage=='strength' else 1.)]
    if damage=='range':loras[0]['step_range']=[500,1000]
    if damage=='duplicate':loras.append(dict(path=str(path)))
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    manager=manager_for(parts,tmp_path)
    def cancel(*args):raise RuntimeError('cancel adaptive generation')
    options=dict(progress_callback=cancel) if damage=='cancel' else {}
    message={'missing':'detail payload','shape':'full payload','nan':'full payload|finite','undeclared':'detail payload',
        'strength':'structural detail gates','range':'structural detail gates','duplicate':'Only one MOSS detail',
        'cancel':'cancel adaptive generation'}[damage]
    with pytest.raises(Exception,match='(?i)'+message):
        manager.generate_txt2img(params(width=64,height=64,loras=loras),**options)
    assert getattr(parts['transformer'],'_residual_unet_spec',None) is None
    assert not hasattr(parts['transformer'],'rewiring_detail_gates')
    for name,state in original.items():
        assert state.keys()==parts[name].state_dict().keys()
        for key,value in state.items():
            assert torch.equal(value,parts[name].state_dict()[key])
            if key in pointers[name]:assert parts[name].state_dict()[key].data_ptr()==pointers[name][key]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,decompose,packed',[('lora',False,False),('loha',False,False),('lokr',False,False),
    ('lora',True,False),('lora',False,True),('loha',False,True),('lokr',False,True)])
def test_adaptive_bf16_and_packed_structural_algebras(tmp_path,monkeypatch,algorithm,decompose,packed):
    import moss_image_native_structural_adapter_test as shared
    original=shared.native_source;generation=shared.assert_generation
    def adaptive(*args,**kwargs):return validate_spec(dict(original(*args,**kwargs),detail_skip='adaptive_parent_v1'))
    def verify(root,trainer,path):
        assert all(p.dtype==torch.float32 and torch.count_nonzero(p) for p in trainer.transformer.rewiring_detail_gates.parameters())
        return generation(root,trainer,path)
    monkeypatch.setattr(shared,'native_source',adaptive);monkeypatch.setattr(shared,'assert_generation',verify)
    shared.test_native_structural_algebras_precision_and_pending_continuation(tmp_path,'hybrid',packed,algorithm,decompose,'bf16','fp32')


@pytest.mark.parametrize('parent',[False,True])
def test_explicit_detail_transition_retains_named_optimizer_slots(parent):
    from types import SimpleNamespace
    from moss_image_structure_transition_test import tiny,spec_for,config
    from core.models.moss_image.residual_unet import configure_training_topology
    from core.rewiring.transition import prepare_optimizer
    from core.training.base_trainer import BaseTrainer
    model=tiny();old=spec_for(model,hybrid=not parent,parent=parent)
    policy='preserve_nd' if parent else 'target_native'
    configure_training_topology(model,config(policy,old),resuming=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    for parameter in model.parameters():parameter.grad=torch.ones_like(parameter)*.02
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    saved=deepcopy(optimizer.state_dict());names={id(p):'transformer.'+n for n,p in model.named_parameters()}
    saved['_sushi_param_names']=[[names[id(p)] for p in group['params']] for group in optimizer.param_groups]
    saved['_sushi_opt_class']='AdamW'
    states=torch.randn(1,8,4,4);time=torch.tensor([400.]);text=torch.randn(1,5,16)
    expected=model(states,time,text).sample.detach();before=deepcopy(model.state_dict())
    adaptive=validate_spec(dict(old,detail_skip='adaptive_parent_v1'))
    configure_training_topology(model,config(policy,adaptive),resuming=True)
    torch.testing.assert_close(model(states,time,text).sample,expected,atol=0,rtol=0)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    resumed=torch.optim.AdamW(model.parameters(),lr=1e-4)
    trainer=SimpleNamespace(transformer=model,device='cpu',log_prefix='[test]')
    trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
    migrated=prepare_optimizer(trainer,[resumed],[saved])[0]
    current=[[trainer._build_ema_param_name_map()[id(p)] for p in group['params']] for group in resumed.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,resumed,migrated,migrated['_sushi_param_names'],current,'test')
    by_name={n:saved['state'][i] for names,group in zip(saved['_sushi_param_names'],saved['param_groups']) for n,i in zip(names,group['params'])}
    for name,parameter in model.named_parameters():
        if name.startswith('rewiring_detail_gates.'):assert not resumed.state[parameter]
        else:
            for key in ('exp_avg','exp_avg_sq','step'):assert torch.equal(resumed.state[parameter][key],by_name['transformer.'+name][key])
    model(states,time,text).sample.square().mean().backward();resumed.step();resumed.zero_grad(set_to_none=True)
    assert all(torch.count_nonzero(p) for p in model.rewiring_detail_gates.parameters())
    configure_training_topology(model,config('target_native'),resuming=True)
    assert not hasattr(model,'rewiring_detail_gates')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_adaptive_public_jobs_and_model_inspection(tmp_path,monkeypatch,method):
    _,spec=source(tmp_path,equipped=method=='controlnet')
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(dit_rewiring_mode='inherit' if method=='controlnet' else 'configure',dit_rewiring_spec=spec))
    from core.rewiring.inspect import inspect_model
    from api.rewiring_routes import rewiring_schema
    from api.param_defaults import DIT_REWIRING_REGION_DEFAULTS
    info=inspect_model(str(tmp_path/'base'))
    assert info['initial_spec']['detail_skip']==DIT_REWIRING_REGION_DEFAULTS['detail_skip']=='adaptive_parent_v1'
    assert rewiring_schema()['region_defaults']==DIT_REWIRING_REGION_DEFAULTS
    if method=='controlnet':assert info['parameter_counts']['topology_parameters']['detail_skip']==4


@pytest.mark.parametrize('method',['lora','relora'])
def test_empty_parent_regions_need_no_structural_payload(tmp_path,method):
    _,spec=source(tmp_path,'parent');spec=validate_spec(dict(spec,regions=[]))
    model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,spec)
    base=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(base),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',method,spec)
    train(trainer,data(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    assert NAME not in trainer.lora_layers
    path=trainer.output_dir/'run_step_000001.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:assert KEY not in handle.metadata()
    from core.models.moss_image.loader import load_components
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32);manager=manager_for(parts,tmp_path)
    assert manager.generate_txt2img(params(width=64,height=64,loras=[dict(path=str(path))]))[0]
    assert parts['transformer']._residual_unet_spec==spec
    assert not list(parts['transformer'].rewiring_detail_gates.parameters())


def test_fixed_native_adaptive_body_survives_qwen_structural_relora(tmp_path,monkeypatch):
    import moss_image_native_relora_test as shared
    original=shared.native
    def adaptive(*args,**kwargs):return validate_spec(dict(original(*args,**kwargs),detail_skip='adaptive_parent_v1'))
    monkeypatch.setattr(shared,'native',adaptive)
    shared.test_native_structural_relora_fixed_qwen_learning_resume_generation(tmp_path,monkeypatch,'gated','cpu',False)


@pytest.mark.parametrize('method',['lora','full_finetune','controlnet'])
def test_cpu_bf16_autocast_keeps_gate_masters_and_control_ownership(tmp_path,method):
    _,spec=source(tmp_path,equipped=method in ('full_finetune','controlnet'));items=data(tmp_path)
    config=dict(seed=17,use_reference_images=False,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        gradient_checkpointing=True,moss_image_max_sequence_length=128,use_ema=False,
        dit_rewiring_mode='inherit' if method=='controlnet' else 'configure',dit_rewiring_spec=spec)
    common=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'amp'),device='cpu',weight_dtype='bf16',
        training_dtype='bf16',vae_dtype='fp32',mixed_precision=True,train_text_encoder=False,train_config=config)
    if method=='lora':
        from core.training.lora_trainer import LoRATrainer
        trainer=LoRATrainer(**common,lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    elif method=='full_finetune':
        from core.training.full_parameter_trainer import FullParameterTrainer
        trainer=FullParameterTrainer(**common,output_dtype='bf16')
    else:
        from core.training.controlnet_trainer import ControlNetTrainer
        trainer=ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    module=trainer.transformer.rewiring_detail_gates
    before=deepcopy(module.state_dict());contexts=[];gradients=[]
    if method in ('full_finetune','controlnet'):
        assert all(torch.equal(value,torch.tensor([-.2,.1,.3,-.1])) for value in before.values())
    for gate in module.regions.values():
        gate.register_forward_hook(lambda layer,args,output:contexts.append((torch.is_autocast_enabled('cpu'),output.dtype)))
        if gate.coefficients.requires_grad:gate.coefficients.register_hook(lambda value:gradients.append(value.detach().clone()))
    train(trainer,items,total_steps=2,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    assert contexts and all(active and dtype==torch.float32 for active,dtype in contexts)
    assert all(parameter.dtype==torch.float32 for parameter in module.parameters())
    if method=='controlnet':assert all(torch.equal(value,module.state_dict()[key]) for key,value in before.items()) and not gradients
    else:
        assert gradients and all(value.dtype==torch.float32 and torch.isfinite(value).all() for value in gradients)
        assert any(not torch.equal(value,module.state_dict()[key]) for key,value in before.items())
        checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
        with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
            keys=[key for key in handle.keys() if key.startswith(('rewiring_detail_gates.',NAME+'.'))]
            assert keys and all(handle.get_tensor(key).dtype==torch.float32 for key in keys)


def test_preview_counts_both_adaptive_and_teacher_parameters(tmp_path):
    _,spec=source(tmp_path);spec=validate_spec(dict(spec,preserve_output='gated_teacher_v1'))
    model=load_transformer(tmp_path/'base',dtype=torch.float32)
    from core.rewiring.spec import preview_plan
    plan=preview_plan(spec,8,8);counts=parameter_counts(native_config(model),spec)
    assert plan['detail_skip_parameters']==4 and plan['preservation_parameters']==1
    assert counts['added']==5
    assert counts['topology_parameters']==dict(hybrid=0,detail_skip=4,preservation=1)
