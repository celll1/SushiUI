"""MOSS mean/detail regions retain joint-caption mass, gradients and structure."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.rewiring.spec import validate_spec,preview_plan
from moss_image_native_structural_adapter_test import native_source


def source(root,profile='residual'):
    old=native_source(root,profile)
    phase=validate_spec(dict(old,phase_regions=[r['id'] for r in old['regions']]))
    return old,phase


@pytest.mark.parametrize('profile',['residual','hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_phase_initial_prediction_gradients_and_strict_reload(tmp_path,profile,dtype):
    old,spec=source(tmp_path,profile);model=load_transformer(tmp_path/'base',dtype=dtype);restore_topology(model,old)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    if profile=='hybrid':
        with torch.no_grad():
            for name,p in model.rewiring_modules.named_parameters():
                if 'expand' in name or 'restore' in name:p.normal_(std=.03)
    gen=torch.Generator().manual_seed(77)
    x=torch.randn(2,8,8,8,generator=gen,dtype=dtype);text=torch.randn(2,5,model.config.text_dim,generator=gen,dtype=dtype)
    mask=torch.tensor([[True,False,True,True,False],[True,True,True,True,True]])
    time=torch.tensor([400.,600.])
    with torch.no_grad():expected=model(x,time,text,mask).sample
    restore_topology(model,spec)
    actual=model(x,time,text,mask).sample
    tolerance={torch.float32:3e-6,torch.bfloat16:.012,torch.float16:.002}[dtype]
    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.rewiring_phase_lift.parameters())
    with torch.no_grad():
        for p in model.rewiring_phase_lift.parameters():p.fill_(.4)
    state=deepcopy(model.state_dict())
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(state,str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    restored=load_transformer(tmp_path/'base',dtype=dtype)
    for key,value in state.items():assert torch.equal(value,restored.state_dict()[key])
    with torch.no_grad():torch.testing.assert_close(model(x,time,text,mask).sample,restored(x,time,text,mask).sample,atol=0,rtol=0)


def test_haar_detail_roundtrip_and_mean_match_independent_grid():
    from core.rewiring.phase import mean,broadcast,detail_coefficients,detail_image
    value=torch.arange(2*8*12*5,dtype=torch.float32).sin().reshape(2,8*12,5)
    grid=value.reshape(2,4,2,6,2,5).permute(0,1,3,2,4,5).reshape(2,24,4,5)
    expected=grid.mean(2)
    assert torch.equal(mean(value,8,12),expected)
    torch.testing.assert_close(broadcast(expected,8,12)+detail_image(detail_coefficients(value,8,12),8,12),value,atol=2e-7,rtol=1e-6)


def test_preview_and_checkpoint_cost_use_fine_grid(tmp_path):
    from core.rewiring.checkpoint_policy import checkpoint_indices
    old,spec=source(tmp_path)
    before=preview_plan(old,8,8);after=preview_plan(spec,8,8)
    for block in after['blocks']:assert block['tokens']==64
    assert any(block['tokens']==16 for block in before['blocks'])
    assert checkpoint_indices(4,2,spec,policy='token_grid')==checkpoint_indices(4,2,None,policy='token_grid')


@pytest.mark.parametrize('damage',['missing','nan','shape'])
def test_damaged_phase_structural_weights_refuse(tmp_path,damage):
    _,spec=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,spec)
    state=deepcopy(model.state_dict());key=next(k for k in state if k.startswith('rewiring_phase_lift.'))
    if damage=='missing':state.pop(key)
    elif damage=='nan':state[key].fill_(float('nan'))
    else:state[key]=torch.zeros(3)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(state,str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    with pytest.raises((ValueError,RuntimeError)):load_transformer(tmp_path/'base',dtype=torch.float32)

@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_phase_depth_conversion_fitting_publish_and_gate_remap(tmp_path,profile):
    from core.depth.conversion import construct
    from core.depth.artifacts import publish,describe_source
    from core.depth.fitting import fit
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    old,_=source(tmp_path,profile);teacher=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(teacher,old)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(teacher.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(teacher)),**model_topology_metadata(teacher)))
    regions=[r['id'] for r in old['regions']]
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[],phase_regions=regions))
    x=torch.randn(1,8,8,8);text=torch.randn(1,3,teacher.config.text_dim);t=torch.tensor([400.])
    row=dict(args=(x,t,text),kwargs={},prompt=0,ordinal=0)
    with torch.no_grad():row['target']=teacher(*row['args']).sample
    held=deepcopy(row);held['prompt']=1
    options=dict(DEPTH_CONVERSION_DEFAULTS,local_updates=1,global_updates=1,student_rollouts=False,max_relative_rms=.1)
    fit(teacher,student,plan,[row],[held],options,lambda m,a,k:m(*a,**k).sample)
    assert plan['fitted_parameters'] and all(n.startswith('rewiring_phase_lift.') for n in plan['fitted_parameters'])
    result=publish(student,teacher,describe_source(path,'moss_image'),plan,'lifted.safetensors')
    loaded=load_transformer(result['model_path'],dtype=torch.float32)
    with torch.no_grad():torch.testing.assert_close(student(*row['args']).sample,loaded(*row['args']).sample,atol=0,rtol=0)
    region=loaded._residual_unet_spec['regions'][0];donor=region['start_block'];before=donor+1
    if profile=='residual':
        lifted,next_plan=construct(loaded,'moss_image',dict(remove=[],insert=[dict(before=before,donor=donor,count=1)]))
        assert next_plan['parameter_map'][f'rewiring_phase_lift.inputs.{before}']==f'rewiring_phase_lift.inputs.{before+1}'
        with torch.no_grad():torch.testing.assert_close(loaded(*row['args']).sample,lifted(*row['args']).sample,atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_full_training_pending_boundary_resume_with_phase_and_ema(tmp_path,profile):
    import shutil
    from moss_image_detail_gate_test import owner,run
    from moss_image_unet_partition_test import data
    _,spec=source(tmp_path,profile);items=data(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run','full_finetune',spec)
    before=deepcopy(baseline.transformer.rewiring_phase_lift.state_dict())
    run(baseline,items)
    assert any(not torch.equal(v,baseline.transformer.rewiring_phase_lift.state_dict()[k]) for k,v in before.items())
    files=[p for p in baseline.output_dir.glob('*step_000002.safetensors') if '_ema_' not in p.name];assert len(files)==1
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for p in baseline.output_dir.glob('*step_000002*'):shutil.copy2(p,destination/p.name)
    resumed=owner(tmp_path,destination,'full_finetune',spec,resume='latest',model_path=destination/files[0].name)
    run(resumed,items,'latest')
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=2e-6,rtol=2e-6)


def test_phase_api_schema_and_validation(tmp_path):
    from api.depth_routes import DepthPreviewRequest,DepthConversionRequest,schema
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    import yaml
    assert schema()['phase_region_architectures']==['anima','moss_image']
    assert DepthPreviewRequest(model_path='source').phase_regions==DEPTH_CONVERSION_DEFAULTS['phase_regions']
    with pytest.raises(ValueError):DepthConversionRequest(model_path='source',output_name='dest',phase_regions=['middle'],compensation='none')
    api=yaml.safe_load(__import__('pathlib').Path('openapi.yaml').read_text(encoding='utf-8'))
    for name in ('DepthPreviewRequest','DepthConversionRequest'):assert 'phase_regions' in api['components']['schemas'][name]['properties']


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_fresh_phase_configuration_requires_full_but_inheritance_is_allowed(tmp_path,method):
    from core.rewiring.training import validate_training_features
    _,spec=source(tmp_path)
    with pytest.raises(ValueError,match='full-parameter'):
        validate_training_features(dict(training_method=method,dit_rewiring_mode='configure',dit_rewiring_spec=spec),'moss_image')
    validate_training_features(dict(training_method=method,dit_rewiring_mode='inherit',dit_rewiring_spec=spec),'moss_image')

@pytest.mark.parametrize('operation',['txt','mask','out'])
def test_streamed_phase_with_control_nag_lora_and_edit_corrections(tmp_path,monkeypatch,operation):
    import moss_image_generation_offload_test as helper
    install=helper.install;generate=helper.generate;seen=[];receipts=[]
    def phase_install(root,profile):
        owner=install(root,'hybrid');model=owner.moss_image_components['transformer'];old=model._residual_unet_spec
        spec=validate_spec(dict(old,phase_regions=[r['id'] for r in old['regions']]))
        restore_topology(model,spec)
        with torch.no_grad():
            for p in model.rewiring_phase_lift.parameters():p.fill_(.3)
        seen.append(owner)
        return owner
    def record(owner,operation,values,**kw):
        result=generate(owner,operation,values,**kw);receipts.append(values['dit_rewiring_actual']);return result
    monkeypatch.setattr(helper,'install',phase_install);monkeypatch.setattr(helper,'generate',record)
    helper.test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'hybrid',operation,False,
        guidance_override=dict(nag_enable=True,nag_negative_prompt='bad',region_prompt='a cat cat',seam_structure_strength=.3,inpaint_fill_mode='noise',vae_drift_correction=True))
    assert seen and receipts and all(item['spec']['phase_regions'] for item in receipts) and not torch.cuda.is_initialized()


def test_phase_anima_shared_runtime_initialization_and_gradients():
    from depth_test_models import case
    from core.depth.ports import port_for
    from core.rewiring.spec import build_spec,OPERATORS
    model,forward=case('anima');port=port_for('anima')
    spec=build_spec('anima',[dict(name='main',block_count=6)],[dict(id='middle',stream='main',parent=None,start_block=2,end_block=4,down_factor=[2,2],**OPERATORS)],port.config(model))
    port.topology_port().restore_topology(model,spec)
    with torch.no_grad():expected=forward(model)
    port.topology_port().restore_topology(model,dict(spec,phase_regions=['middle']))
    actual=forward(model)
    torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_phase_lift.parameters())


def test_phase_hybrid_activation_inventory_matches_stored_coarse_skips(tmp_path):
    old,spec=source(tmp_path,'hybrid');plan=preview_plan(spec,8,8)
    entries=plan['hybrid_activation_layout']['entries'];regions={r['id']:r for r in spec['regions']}
    for region in regions.values():
        selected=[item for item in entries if item['id']==region['id']]
        width=spec['stream_widths'][region['stream']]
        assert {item['kind']:item['elements'] for item in selected}==dict(bypass=64*width,low_input=16*width,phase_initial_detail=48*width,phase_live_detail=48*width)


def test_caption_copy_mass_is_required_for_pretrained_mean(tmp_path,monkeypatch):
    old,spec=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,old)
    x=torch.randn(1,8,8,8);text=torch.randn(1,5,model.config.text_dim);time=torch.tensor([400.])
    with torch.no_grad():expected=model(x,time,text).sample
    restore_topology(model,spec)
    with torch.no_grad():actual=model(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    for key in model.rewiring_phase_lift.inputs:
        layer=model.layers[int(key)];forward=layer.forward
        def missing_mass(value,rope,modulation,forward=forward,**kw):
            indices=torch.cat((torch.arange(64),64+4*torch.arange(5)))
            out=forward(value[:,indices],rope[:,indices],modulation,**kw)
            return torch.cat((out[:,:64],out[:,64:].repeat_interleave(4,1)),1)
        monkeypatch.setattr(layer,'forward',missing_mass)
    with torch.no_grad():bad=model(x,time,text).sample
    assert (bad-expected).abs().max()>1e-5


def test_public_cpu_phase_job_and_preview_restore_owner(tmp_path,monkeypatch):
    from depth_api_test import request
    from api import depth_job
    old,_=source(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,old)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    # Install the prepared model without replacing its source fixture.
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from api import routes
    owner=DiffusionPipelineManager();owner.device='cpu';parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    owner._install_moss_image(parts,model_id='phase-source',source_type='directory',source=str(tmp_path/'base'))
    monkeypatch.setattr('core.pipeline.pipeline_manager',owner);monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    body=dict(model_path=str(tmp_path/'base'),output_name='phase.safetensors',output_directory=str(tmp_path),remove=[],insert=[],phase_regions=[r['id'] for r in old['regions']],prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,local_updates=1,global_updates=1,precision='fp32',max_relative_rms=.1,student_rollouts=False)
    preview=request('POST','/models/depth/preview',json={k:body[k] for k in ('model_path','remove','insert','phase_regions')})
    assert preview.status_code==200,preview.text
    assert preview.json()['target_topology']['phase_regions']==body['phase_regions']
    original=owner.moss_image_components['transformer'];weights=deepcopy(original.state_dict())
    started=request('POST','/models/depth/convert',json=body);assert started.status_code==202,started.text
    depth_job._thread.join(30);assert not depth_job._thread.is_alive()
    result=request('GET','/models/depth/convert').json();assert result['state']=='completed',result
    loaded=load_transformer(result['result']['model_path'],dtype=torch.float32)
    assert loaded._residual_unet_spec['phase_regions']==body['phase_regions']
    assert owner.moss_image_components['transformer'] is original
    assert all(torch.equal(v,original.state_dict()[k]) for k,v in weights.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_equipped_phase_inherits_frozen_gates_for_adapter_training(tmp_path,method):
    from moss_image_reference_training_test import owner
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    _,spec=source(tmp_path)
    model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,spec)
    with torch.no_grad():
        for p in model.rewiring_phase_lift.parameters():p.fill_(.3)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,use_reference_images=False,dit_rewiring_mode='inherit')
    before=deepcopy(trainer.transformer.rewiring_phase_lift.state_dict())
    train(trainer,data(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    assert all(not p.requires_grad for p in trainer.transformer.rewiring_phase_lift.parameters())
    for key,value in before.items():assert torch.equal(value,trainer.transformer.rewiring_phase_lift.state_dict()[key])

@pytest.mark.parametrize('kind',['tread','combined','folded'])
def test_phase_checkpoint_replay_preserves_depth_transform_predictions_and_gradients(tmp_path,kind):
    from core.models.moss_image import training_depth as depth
    from moss_image_partition_test import owner
    from moss_image_partition_depth_test import options
    _,spec=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(model,spec);model.train()
    with torch.no_grad():
        for p in model.rewiring_phase_lift.parameters():p.fill_(.3)
    reference=deepcopy(model);model.gradient_checkpointing=True;reference.gradient_checkpointing=False
    config=dict(options(kind),tread_start_block=1,tread_end_block=3,repa_enable=False)
    x=torch.randn(1,8,8,8);text=torch.randn(1,5,model.config.text_dim);time=torch.tensor([400.])
    rng=torch.get_rng_state();results=[];gradients=[]
    for value in (reference,model):
        torch.set_rng_state(rng)
        with depth.training_forward(owner(value,config)):result=value(x,time,text).sample
        result.square().mean().backward();results.append(result)
        gradients.append({name:p.grad.clone() if p.grad is not None else None for name,p in value.named_parameters()})
    torch.testing.assert_close(results[0],results[1],atol=2e-6,rtol=2e-6)
    for key,a in gradients[0].items():
        b=gradients[1][key]
        if a is None:assert b is None,key
        else:torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6,msg=key)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_convrot_source_phase_preserves_packed_weights_and_reload(tmp_path,dtype):
    from safetensors import safe_open
    old=native_source(tmp_path,'residual',True);spec=validate_spec(dict(old,phase_regions=[r['id'] for r in old['regions']]))
    model=load_transformer(tmp_path/'base',dtype=dtype);restore_topology(model,spec)
    with torch.no_grad():
        for p in model.rewiring_phase_lift.parameters():p.fill_(.3)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    state=deepcopy(model.state_dict());metadata.update(model_topology_metadata(model));save_file(state,str(path),metadata=metadata)
    restored=load_transformer(tmp_path/'base',dtype=dtype)
    for key,value in state.items():assert torch.equal(value,restored.state_dict()[key]),key
    x=torch.randn(1,8,4,4,dtype=dtype);text=torch.randn(1,5,model.config.text_dim,dtype=dtype);time=torch.tensor([400.])
    with torch.no_grad():torch.testing.assert_close(model(x,time,text).sample,restored(x,time,text).sample,atol=0,rtol=0)


def test_real_aot_phase_generation_preserves_pixels_and_restores_forwards(tmp_path,monkeypatch):
    import numpy as np
    from moss_image_compile_test import backend
    from moss_image_generation_backend_test import params
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    _,spec=source(tmp_path,'hybrid');parts=load_components(tmp_path/'base',torch_dtype=torch.float32);model=parts['transformer'];restore_topology(model,spec)
    with torch.no_grad():
        for p in model.rewiring_phase_lift.parameters():p.fill_(.3)
    owner=DiffusionPipelineManager();owner.device='cpu';owner._install_moss_image(parts,model_id='phase-aot',source_type='directory',source=str(tmp_path/'base'))
    values=params(width=64,height=64,steps=3);expected=owner.generate_txt2img(deepcopy(values))[0]
    graphs,calls=backend(monkeypatch);values['use_torch_compile']=True;actual=owner.generate_txt2img(values)[0]
    assert graphs and calls and values['moss_image_actual']['torch_compile']['applied'] and values['dit_rewiring_actual']['spec']['phase_regions']
    for a,b in zip(expected,actual):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1
    assert all('forward' not in layer.__dict__ for layer in model.layers)

@pytest.mark.parametrize('packed',[False,True])
def test_phase_native_teacher_initialization_exports_all_structural_gates(tmp_path,monkeypatch,packed):
    import moss_image_hybrid_initialization_test as helper
    fixture=helper.fixture;load=helper.load_transformer;seen=[]
    def prepared(*args,**kw):
        parts,spec,items,options=fixture(*args,**kw)
        spec=deepcopy(spec);spec.pop('preserve_output',None)
        spec=validate_spec(dict(spec,phase_regions=[r['id'] for r in spec['regions']]))
        return parts,spec,items,options
    def capture(*args,**kw):
        model=load(*args,**kw)
        if (getattr(model,'_residual_unet_spec',None) or {}).get('phase_regions'):seen.append(model)
        return model
    monkeypatch.setattr(helper,'fixture',prepared);monkeypatch.setattr(helper,'load_transformer',capture)
    helper.test_native_fitting_preserves_base_and_restores_loaded_model(tmp_path,monkeypatch,packed,False,False)
    assert seen and all(hasattr(model,'rewiring_phase_lift') for model in seen)


def test_anima_phase_initialized_export_reloads_all_gates(tmp_path):
    import hashlib
    from depth_test_models import case
    from core.depth.ports import port_for
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.hybrid_spec import build_hybrid_spec
    from core.rewiring.fitting import FitExample,FitPhase,fit_teacher_modules
    from core.rewiring.initialized_export import export_initialized_anima
    from core.models.anima.anima_loader import load_anima_dit
    model,forward=case('anima');port=port_for('anima');config=port.config(model)
    source_file=tmp_path/'source.safetensors';save_file(model.state_dict(),str(source_file),metadata=dict(transformer_config=json.dumps(config),model_type='anima'))
    base=build_spec('anima',[dict(name='main',block_count=6)],[dict(id='middle',stream='main',parent=None,start_block=2,end_block=4,down_factor=[2,2],**dict(OPERATORS,position_policy='parent_average'))],config)
    spec=build_hybrid_spec(base,stream_widths={'main':24},boundaries=[dict(id='boundary',region='middle',rank=4,kernel=3)],refiners=[],skips=[])
    spec=validate_spec(dict(spec,phase_regions=['middle']));port.topology_port().restore_topology(model,spec)
    fit_teacher_modules(model,[FitPhase('data_noising',1,.001,[FitExample((),{})],1.)],lambda m,a,k:forward(m),lambda parameters,lr:torch.optim.AdamW(parameters,lr=lr),source_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest(),calibration_sha256='2'*64,sample_count=1,seed=77,clip_norm=1.)
    result=export_initialized_anima(model,source_file,'initialized.safetensors');loaded=load_anima_dit(result['model_path'],dtype=torch.float32)
    assert loaded._residual_unet_spec['phase_regions']==['middle']
    for name,value in model.state_dict().items():assert torch.equal(value,loaded.state_dict()[name]),name
    model.eval()
    with torch.no_grad():torch.testing.assert_close(forward(model),forward(loaded),atol=2e-6,rtol=2e-6)
