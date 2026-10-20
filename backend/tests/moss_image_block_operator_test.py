"""Independent joint-attention operators, phase caption measure and saved state."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from core.block_ops.modules import SpatialOperator
from core.block_ops.ports import install,metadata
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from moss_image_phase_region_test import source


def attend(q,k,v,valid):
    score=q@k.T/np.sqrt(q.shape[-1]);score=np.where(valid,score,-np.inf);score-=score.max(-1,keepdims=True)
    weight=np.exp(score);weight/=weight.sum(-1,keepdims=True)
    return weight@v


@pytest.mark.parametrize('factor',[2,3,4])
@pytest.mark.parametrize('origin',[(0,0),(1,2)])
def test_packed_joint_matches_independent_phase_attention_with_ragged_caption(factor,origin):
    gen=np.random.default_rng(91);h,w,prefix,heads,d=5,7,3,2,4
    q,k,v=[gen.normal(size=(2,prefix+h*w,heads,d)).astype('float32') for _ in range(3)]
    valid=np.ones((2,prefix+h*w),dtype=bool);valid[1,2]=False
    expected=np.empty_like(v)
    for b in range(2):
        for head in range(heads):
            expected[b,:prefix,head]=attend(q[b,:prefix,head],k[b,:,head],v[b,:,head],valid[b])
            for y in range(h):
                for x in range(w):
                    chosen=[i for i in range(prefix)]+[prefix+yy*w+xx for yy in range(h) for xx in range(w) if (yy+origin[0])%factor==(y+origin[0])%factor and (xx+origin[1])%factor==(x+origin[1])%factor]
                    expected[b,prefix+y*w+x,head]=attend(q[b,prefix+y*w+x,head],k[b,chosen,head],v[b,chosen,head],valid[b,chosen])
    operator=SpatialOperator(heads*d,dict(kind='packed_attention',factor=factor,rank=4))
    actual=operator(*map(torch.tensor,(q,k,v)),(h,w,prefix,origin),torch.tensor(valid)[:,None,None,:])
    np.testing.assert_allclose(actual.detach().numpy(),expected.reshape(2,prefix+h*w,heads*d),atol=8e-7,rtol=2e-6)


@pytest.mark.parametrize('kind',['cnn_attention','phase_cnn_attention'])
def test_cnn_keeps_dense_caption_update_and_independent_local_recipe(kind):
    gen=np.random.default_rng(19);h,w,prefix,heads,d=4,6,3,2,4
    q,k,v=[gen.normal(size=(2,prefix+h*w,heads,d)).astype('float32') for _ in range(3)]
    valid=np.ones((2,prefix+h*w),bool);valid[1,2]=False
    expected=np.empty_like(v);images=v[:,prefix:].reshape(2,h,w,heads*d).astype('float64')
    spatial=np.zeros_like(images)
    factor=2 if kind=='phase_cnn_attention' else 1
    for sy in range(factor):
        for sx in range(factor):
            grid=images[:,sy::factor,sx::factor];padded=np.pad(grid,((0,0),(1,1),(1,1),(0,0)));smooth=np.zeros_like(grid)
            for dy in range(3):
                for dx in range(3):smooth+=padded[:,dy:dy+grid.shape[1],dx:dx+grid.shape[2]]/9
            spatial[:,sy::factor,sx::factor]=.5*smooth+.5*grid.mean((1,2),keepdims=True)
    for b in range(2):
        for head in range(heads):
            expected[b,:prefix,head]=attend(q[b,:prefix,head],k[b,:,head],v[b,:,head],valid[b])
            expected[b,prefix:,head]=spatial[b].reshape(h*w,heads,d)[:,head]+attend(q[b,prefix:,head],k[b,:prefix,head],v[b,:prefix,head],valid[b,:prefix])
    operator=SpatialOperator(heads*d,dict(kind=kind,factor=2,rank=4))
    actual=operator(*map(torch.tensor,(q,k,v)),(h,w,prefix,(0,0)),torch.tensor(valid)[:,None,None,:])
    np.testing.assert_allclose(actual.detach().numpy(),expected.reshape(2,prefix+h*w,heads*d),atol=8e-7,rtol=3e-6)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_phase_packed_preserves_pooled_joint_mean_with_caption_copies(tmp_path,dtype):
    old,phase=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=dtype);restore_topology(model,old)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    x=torch.randn(2,8,8,8,dtype=dtype);text=torch.randn(2,5,model.config.text_dim,dtype=dtype);t=torch.tensor([400.,600.]);mask=torch.tensor([[1,0,1,1,0],[1,1,1,1,1]],dtype=torch.bool)
    with torch.no_grad():expected=model(x,t,text,mask).sample
    restore_topology(model,phase)
    specs=[dict(block=int(i),kind='packed_attention',factor=2,rank=4) for i in model.rewiring_phase_lift.inputs]
    install(model,'moss_image',specs);actual=model(x,t,text,mask).sample
    tol=4e-6 if dtype==torch.float32 else .012
    torch.testing.assert_close(actual,expected,atol=tol,rtol=tol)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_phase_lift.parameters())


@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_operator_strict_reload_keeps_native_projection_paths_and_gradients(tmp_path,kind,dtype):
    old,phase=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=dtype);restore_topology(model,phase)
    specs=[dict(block=int(i),kind=kind,factor=2,rank=4) for i in model.rewiring_phase_lift.inputs];install(model,'moss_image',specs)
    x=torch.randn(1,8,8,8,dtype=dtype);text=torch.randn(1,4,model.config.text_dim,dtype=dtype);t=torch.tensor([400.])
    actual=model(x,t,text).sample;actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for i in model.rewiring_phase_lift.inputs for p in model.layers[int(i)].spatial_operator.parameters())
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors';state=deepcopy(model.state_dict())
    md=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    save_file(state,str(path),metadata=md)
    loaded=load_transformer(tmp_path/'base',dtype=dtype)
    assert loaded._block_operators==specs
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model);align_cpu_storage(loaded)
    model.eval();loaded.eval()
    for key,value in state.items():assert torch.equal(value,loaded.state_dict()[key]),key
    with torch.no_grad():torch.testing.assert_close(model(x,t,text).sample,loaded(x,t,text).sample,atol=0,rtol=0)

@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
@pytest.mark.parametrize('phase',[False,True])
def test_public_conversion_recipe_ridge_ffn_freeze_and_publish(tmp_path,kind,phase):
    from core.depth.conversion import construct
    from core.depth.fitting import fit
    from core.depth.artifacts import publish,describe_source
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    from core.rewiring.inspect import inspect_model
    old,_=source(tmp_path);teacher=load_transformer(tmp_path/'base',dtype=torch.float32);restore_topology(teacher,old)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(teacher.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(teacher)),**model_topology_metadata(teacher)))
    selected=old['regions'][0]['start_block'];operations=dict(remove=[],insert=[],replace=[dict(block=selected,kind=kind,factor=2,rank=4)],phase_regions=[r['id'] for r in old['regions']] if phase else [])
    student,plan=construct(teacher,'moss_image',operations);original={name:p.clone() for name,p in student.named_parameters() if 'ffn' in name}
    rows=[]
    for index in range(3):
        row=dict(args=(torch.randn(1,8,8,8),torch.tensor([400.+index*100]),torch.randn(1,3,teacher.config.text_dim)),kwargs={},prompt=index,ordinal=0)
        with torch.no_grad():row['target']=teacher(*row['args']).sample
        rows.append(row)
    options=dict(DEPTH_CONVERSION_DEFAULTS,local_updates=1,global_updates=1,student_rollouts=False,max_relative_rms=1.,linear_rank=8,linear_tokens_per_example=16)
    fit(teacher,student,plan,rows[:2],rows[2:],options,lambda m,a,k:m(*a,**k))
    assert plan['operator_linear_folds'] and plan['fitted_parameters']
    assert not any('ffn' in name for name in plan['fitted_parameters'])
    for name,p in student.named_parameters():
        if name in original:assert torch.equal(p,original[name]),name
    result=publish(student,teacher,describe_source(path,'moss_image'),plan,'converted.safetensors')
    loaded=load_transformer(result['model_path'],dtype=torch.float32)
    assert loaded._block_operators==plan['target_operators']
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(student);align_cpu_storage(loaded)
    student.eval();loaded.eval()
    for name,value in student.state_dict().items():assert torch.equal(value,loaded.state_dict()[name]),name
    info=inspect_model(result['model_path'])
    assert info['parameter_counts']['total']==sum(p.numel() for p in student.parameters())
    assert info['parameter_counts']['topology_parameters']['block_operators']>0
    with torch.no_grad():torch.testing.assert_close(student(*rows[2]['args']).sample,loaded(*rows[2]['args']).sample,atol=0,rtol=0)


def test_operator_public_schema_defaults_and_no_aliasing():
    from api.depth_routes import DepthPreviewRequest,DepthConversionRequest,schema
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS,BLOCK_OPERATOR_DEFAULTS
    import yaml
    from pathlib import Path
    response=schema();assert response['operator_architectures']==['moss_image'] and response['operator_defaults']==BLOCK_OPERATOR_DEFAULTS
    a=DepthPreviewRequest(model_path='source');b=DepthPreviewRequest(model_path='source');a.replace.append('local');assert not b.replace
    with pytest.raises(ValueError):DepthConversionRequest(model_path='source',output_name='dest',replace=[dict(block=0,kind='cnn_attention')],compensation='none')
    api=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    assert set(api['components']['schemas']['DepthConversionRequest']['properties'])==set(DepthConversionRequest.model_fields)
    assert DEPTH_CONVERSION_DEFAULTS['operator_linear'] is True


@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
def test_query_chunks_preserve_full_keys_and_values(kind):
    op=SpatialOperator(8,dict(kind=kind,factor=2,rank=4));q,k,v=[torch.randn(2,27,2,4) for _ in range(3)]
    mask=torch.ones(2,1,1,27,dtype=torch.bool);mask[1,...,2]=False
    expected=op(q,k,v,(4,6,3,(0,0)),mask)
    actual=op(q,k,v,(4,6,3,(0,0)),mask,query_chunk_tokens=2)
    torch.testing.assert_close(actual,expected,atol=8e-7,rtol=2e-6)

def equipped(root,kind='cnn_attention'):
    old,spec=source(root)
    model=load_transformer(root/'base',dtype=torch.float32);restore_topology(model,spec)
    install(model,'moss_image',[dict(block=1,kind=kind,factor=2,rank=4)])
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    return old,spec


@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
def test_operator_actual_full_pending_resume_and_ema(tmp_path,monkeypatch,kind):
    import moss_image_phase_region_test as helper
    monkeypatch.setattr(helper,'source',lambda root,profile='residual':equipped(root,kind))
    helper.test_full_training_pending_boundary_resume_with_phase_and_ema(tmp_path,'residual')


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_operator_inherited_frozen_weights_and_bound_artifact(tmp_path,method):
    from moss_image_reference_training_test import owner
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    from safetensors import safe_open
    from core.block_ops.ports import read,validate_binding
    equipped(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,use_reference_images=False,dit_rewiring_mode='inherit')
    before={key:value.clone() for key,value in trainer.transformer.state_dict().items() if '.spatial_operator.' in key}
    train(trainer,data(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    assert before and all(not p.requires_grad for n,p in trainer.transformer.named_parameters() if '.spatial_operator.' in n)
    for key,value in before.items():assert torch.equal(value,trainer.transformer.state_dict()[key])
    artifact=next(p for p in trainer.output_dir.glob('*step_000002.safetensors') if '_ema_' not in p.name)
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:md=handle.metadata()
    assert read(md,'moss_image')==trainer.transformer._block_operators
    validate_binding(md,trainer.transformer)
    other=deepcopy(trainer.transformer);other._block_operators=[]
    with pytest.raises(ValueError,match='matching converted base'):validate_binding(md,other)
    validate_binding({},other)


@pytest.mark.parametrize('damage',['missing','nan','undeclared'])
def test_operator_damaged_state_refuses(tmp_path,damage):
    from core.block_ops.ports import META,HASH
    equipped(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32)
    md=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model));state=deepcopy(model.state_dict())
    key=next(k for k in state if '.spatial_operator.local.' in k)
    if damage=='missing':state.pop(key)
    elif damage=='nan':state[key].fill_(float('nan'))
    else:md.pop(META);md.pop(HASH)
    save_file(state,str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),metadata=md)
    with pytest.raises((ValueError,RuntimeError)):load_transformer(tmp_path/'base',dtype=torch.float32)


@pytest.mark.parametrize('kind',['stochastic','folded'])
def test_operator_checkpointed_depth_prediction_and_gradients(tmp_path,kind):
    from core.models.moss_image import training_depth as depth
    from moss_image_partition_test import owner
    from moss_image_partition_depth_test import options
    equipped(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32);model.train()
    # Exercise the flat depth path as well as the equipped region path.
    restore_topology(model,None)
    reference=deepcopy(model);model.gradient_checkpointing=True
    reference.gradient_checkpointing=False
    x=torch.randn(1,8,8,8);text=torch.randn(1,5,model.config.text_dim);time=torch.tensor([400.]);results=[];gradients=[]
    rng=torch.get_rng_state()
    for value in (reference,model):
        torch.set_rng_state(rng)
        with depth.training_forward(owner(value,options(kind))):result=value(x,time,text).sample
        result.square().mean().backward();results.append(result)
        gradients.append({n:p.grad.clone() if p.grad is not None else None for n,p in value.named_parameters()})
    torch.testing.assert_close(results[0],results[1],atol=2e-6,rtol=2e-6)
    for n,a in gradients[0].items():
        b=gradients[1][n]
        if a is None:assert b is None,n
        else:torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6,msg=n)


def test_operator_tread_refuses_before_native_call(tmp_path):
    from core.models.moss_image import training_depth as depth
    from moss_image_partition_test import owner
    from moss_image_partition_depth_test import options
    equipped(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32)
    with pytest.raises(ValueError,match='complete image grids'):
        with depth.training_forward(owner(model,options('tread'))):raise AssertionError('must refuse first')

@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
def test_real_convrot_conversion_keeps_operator_and_phase_metadata(tmp_path,kind):
    from moss_image_loader_test import saved_components
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.conversion import convert_shard
    from safetensors import safe_open
    from core.rewiring.spec import build_spec,OPERATORS,validate_spec
    saved_components(tmp_path)
    model=MOSSImageTransformer(dim=256,ffn_dim=256,freq_dim=8,latent_channels=8,num_heads=4,num_layers=4,rope_base=10000.,text_dim=256)
    config=native_config(model)
    spec=build_spec('moss_image',[dict(name='main',block_count=4)],[dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],config)
    spec=validate_spec(dict(spec,phase_regions=['middle']))
    restore_topology(model,spec);install(model,'moss_image',[dict(block=1,kind=kind,factor=2,rank=4)])
    folder=tmp_path/'base'/'transformer';path=folder/'diffusion_pytorch_model.safetensors'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
    md=dict(model_type='moss_image',moss_image_config=json.dumps(config),**model_topology_metadata(model));state=model.state_dict()
    save_file(state,str(path),metadata=md)
    target=folder/'converted.safetensors'
    assert convert_shard(path,target,config,expected_keys=state,provenance={'test':True})['layers']
    target.replace(path)
    restored=load_transformer(tmp_path/'base',dtype=torch.float32)
    assert restored._block_operators==model._block_operators and restored._residual_unet_spec==spec
    for key,value in state.items():
        if '.spatial_operator.' in key or key.startswith('rewiring_phase_lift.'):assert torch.equal(value,restored.state_dict()[key]),key
    x=torch.randn(1,8,4,4);text=torch.randn(1,3,256);time=torch.tensor([400.])
    with torch.no_grad():expected=restored(x,time,text).sample
    with safe_open(str(path),framework='pt',device='cpu') as handle:quant_md=handle.metadata();quant_state={k:handle.get_tensor(k) for k in handle.keys()}
    save_file(quant_state,str(path),metadata=quant_md)
    again=load_transformer(tmp_path/'base',dtype=torch.float32)
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(restored);align_cpu_storage(again)
    with torch.no_grad():torch.testing.assert_close(restored(x,time,text).sample,again(x,time,text).sample,atol=0,rtol=0)


def test_public_operator_worker_preserves_loaded_owner(tmp_path,monkeypatch):
    import depth_api_test as api
    import moss_image_phase_region_test as helper
    request=api.request;seen=[]
    def replacement(method,path,**kw):
        if method=='POST' and path in ('/models/depth/preview','/models/depth/convert'):
            kw['json']=dict(kw['json'],replace=[dict(block=1,kind='packed_attention',factor=2,rank=4)])
        response=request(method,path,**kw)
        if method=='GET' and response.status_code==200:
            body=response.json()
            if body.get('state')=='completed':seen.append(load_transformer(body['result']['model_path'],dtype=torch.float32))
        return response
    monkeypatch.setattr(api,'request',replacement)
    helper.test_public_cpu_phase_job_and_preview_restore_owner(tmp_path,monkeypatch)
    assert seen and seen[-1]._block_operators[0]['kind']=='packed_attention'


def test_operator_depth_remap_and_reconfigure_ownership(tmp_path):
    from core.depth.conversion import construct
    equipped(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32)
    student,plan=construct(model,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    assert [item['block'] for item in student._block_operators]==[1,2]
    assert plan['parameter_map']['layers.1.spatial_operator.local.weight']=='layers.1.spatial_operator.local.weight'
    changed,recipe=construct(model,'moss_image',dict(remove=[],insert=[],replace=[dict(block=1,kind='packed_attention',factor=3,rank=7)]))
    assert recipe['parameter_map']['layers.1.spatial_operator.local.weight'] is None
    assert 'layers.1.spatial_operator.local.weight' in recipe['fresh_parameters']
    assert changed.layers[1].spatial_operator.rank==7


def test_operator_actual_aot_generation(tmp_path,monkeypatch):
    import moss_image_phase_region_test as helper
    import core.models.moss_image.loader as loader
    original=loader.load_components
    def converted(*args,**kw):
        parts=original(*args,**kw);install(parts['transformer'],'moss_image',[dict(block=1,kind='packed_attention',factor=2,rank=4)])
        return parts
    monkeypatch.setattr(loader,'load_components',converted)
    helper.test_real_aot_phase_generation_preserves_pixels_and_restores_forwards(tmp_path,monkeypatch)


def test_operator_host_streaming_with_control_nag_and_lora(tmp_path,monkeypatch):
    import moss_image_phase_region_test as helper
    import moss_image_generation_offload_test as generation
    original=generation.install
    def converted(*args,**kw):
        owner=original(*args,**kw);install(owner.moss_image_components['transformer'],'moss_image',[dict(block=1,kind='cnn_attention',factor=2,rank=4)])
        return owner
    monkeypatch.setattr(generation,'install',converted)
    helper.test_streamed_phase_with_control_nag_lora_and_edit_corrections(tmp_path,monkeypatch,'txt')
