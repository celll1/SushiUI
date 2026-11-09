"""CPU architecture restoration, global-position and public generation contracts."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None
torch.set_num_threads(1)

from anima_stagewise_test import model_for_test
from core.models.anima.stagewise_config import configure_training,add_position,validate,KEY
from core.training.partition import PartitionBox


def configure(model,scale=0.):
    return configure_training(model,dict(anima_partition_execution='stagewise',anima_stagewise_position_scale=scale))


@pytest.mark.parametrize('scale',[0.,.01,.2])
def test_checkpoint_roundtrip_and_parameter_identity(tmp_path,scale):
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config,model_topology_metadata
    model=model_for_test(False).eval()
    names={n:id(p) for n,p in model.named_parameters()}
    declaration=configure(model,scale)
    assert names=={n:id(p) for n,p in model.named_parameters()}
    path=tmp_path/'synthetic.safetensors'
    save_file({'net.'+k:v.contiguous() for k,v in model.state_dict().items()},str(path),
        metadata=dict(model_topology_metadata(model),transformer_config=json.dumps(native_config(model))))
    restored=load_anima_dit(str(path),dtype=torch.float32).eval()
    assert restored._anima_stagewise==declaration
    assert configure_training(restored,{})==declaration
    image=torch.randn(1,4,1,16,16);sigma=torch.tensor([.5]);text=torch.randn(1,3,12)
    mask=torch.zeros(1,1,16,16)
    with torch.no_grad():
        full=model(image,sigma,text,padding_mask=mask)
        torch.testing.assert_close(full,restored(image,sigma,text,padding_mask=mask),rtol=0,atol=0)
        graph=restored(image,sigma,text,padding_mask=mask,stagewise_boxes=[PartitionBox(0,0,8,8)])
        torch.testing.assert_close(graph.predict(0),full.squeeze(2),rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_fixed_positions_are_identical_on_overlap_and_zero_is_noop(dtype):
    model=model_for_test(False)
    hidden=torch.randn(2,1,8,12,24,dtype=dtype)
    configure(model)
    assert add_position(model,hidden) is hidden
    model._anima_stagewise['position_scale']=.2
    full=add_position(model,hidden)
    box=PartitionBox(2,4,6,10)
    local=add_position(model,hidden[:,:,2:6,4:10],box,(8,12))
    torch.testing.assert_close(local,full[:,:,2:6,4:10],rtol=0,atol=0)
    assert not torch.equal(full,hidden)


@pytest.mark.parametrize('length',[1,2,4,8,16,32,64,80,128,256])
def test_new_position_band_remains_below_each_canvas_nyquist(length):
    from core.models.anima.stagewise_config import frequency_ceiling
    ceiling=frequency_ceiling('fixed_normalized_fourier_v2',length)
    assert 0<=ceiling<length/2 and ceiling<=16
    model=model_for_test(False)
    configure(model,.2)
    assert model._anima_stagewise['position_encoding']=='fixed_normalized_fourier_v2'
    hidden=torch.zeros(1,1,length,4,24)
    assert torch.isfinite(add_position(model,hidden)).all()


def test_legacy_position_encoding_is_retained_without_silent_conversion():
    model=model_for_test(False)
    configure(model,.2)
    model._anima_stagewise['position_encoding']='fixed_normalized_fourier_v1'
    hidden=torch.randn(1,1,8,12,24)
    before=add_position(model,hidden)
    assert configure_training(model,{})['position_encoding']=='fixed_normalized_fourier_v1'
    torch.testing.assert_close(before,add_position(model,hidden),rtol=0,atol=0)
    with pytest.raises(ValueError,match='encoding or coefficient'):configure(model,.2)


@pytest.mark.parametrize('field,value',[('schema_version',True),('algorithm','future'),
    ('entry_graph','drop'),('position_encoding','unknown'),('position_scale',float('nan')),
    ('position_scale',float('inf')),('position_scale',-.1),('position_scale',True)])
def test_invalid_architecture_refuses(field,value):
    model=model_for_test(False)
    declaration=configure(model)
    declaration[field]=value
    with pytest.raises(ValueError,match='declaration'):validate(declaration)


def test_generation_executes_shared_middle_and_honors_cancellation():
    from core.models.anima.partition_generation import AnimaPartitionExecutor
    model=model_for_test(False).eval();configure(model)
    image=torch.randn(1,4,1,16,16);sigma=torch.tensor([.5]);text=torch.randn(1,3,12)
    options={}
    settings=dict(mode='manual',layout=dict(axis='y',ratio=.5,first=None,second=None),halo_tokens=0)
    executor=AnimaPartitionExecutor(model,settings,options=options)
    actual=executor(image,sigma,text,padding_mask=torch.zeros(1,1,16,16))
    assert actual.shape==image.shape and torch.isfinite(actual).all()
    assert options['anima_partition_actual']['execution']=='stagewise_v1'
    assert options['anima_partition_actual']['global_adapter'] is False
    def cancelled():raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError,match='cancelled'):
        AnimaPartitionExecutor(model,settings,cancelled=cancelled)(image,sigma,text,padding_mask=torch.zeros(1,1,16,16))


@pytest.mark.parametrize('mode', ['auto', 'manual'])
def test_generation_blends_fine_halo_with_one_shared_middle(mode):
    from core.models.anima.partition_generation import generation_model

    model = model_for_test(False).eval()
    configure(model)
    image, sigma, text = torch.randn(1, 4, 1, 32, 32), torch.tensor([.5]), torch.randn(1, 3, 12)
    mask = torch.zeros(1, 1, 32, 32)
    layout = dict(axis='y', ratio=.5, first=None, second=None) if mode == 'manual' else None
    saved = dict(mode=mode, max_target_tokens=192, layout=layout, halo_tokens=4)
    options = dict(anima_partition=saved)
    expected = generation_model(model, dict(anima_partition={**saved, 'halo_tokens': 0}))(
        image, sigma, text, padding_mask=mask)
    calls = {0: [], 2: [], 5: []}
    hooks = [model.blocks[index].register_forward_pre_hook(
        lambda _, args, index=index: calls[index].append(tuple(args[0].shape[2:4]))) for index in calls]
    try:
        actual = generation_model(model, options)(image, sigma, text, padding_mask=mask)
    finally:
        for hook in hooks:
            hook.remove()
    fine_shape = (12, 16) if mode == 'manual' else (16, 12)
    assert calls == {0: [fine_shape] * 2, 2: [(8, 8)], 5: [fine_shape] * 2}
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    assert not torch.equal(actual, expected)
    assert saved['halo_tokens'] == 4
    plan = options['anima_partition_actual']
    assert plan['requested_halo_tokens'] == plan['effective_halo_tokens'] == 4
    assert plan['largest_input_tokens'] == 192 and len(plan['regions']) == 2
    assert all(region['input'] != region['core'] for region in plan['regions'])


def test_stagewise_feather_normalizes_irregular_tile_junctions():
    from core.models.anima.stagewise_overlap import FineOverlap
    from core.inference.qwen_image_21_partition import resolve_partition_plan

    layout = dict(axis='y', ratio=.5, first=dict(axis='x', ratio=.5, first=None, second=None), second=None)
    plan = resolve_partition_plan(dict(mode='manual', layout=layout, halo_tokens=4), 16, 20)
    overlap = FineOverlap(plan, 4, 2, 'cpu')
    features = torch.zeros(1, 16, 20, 3)
    predictions = torch.zeros(1, 4, 1, 32, 40)
    for index, box in enumerate(plan.inputs):
        overlap.add_features(features, index, torch.ones(1, box.height, box.width, 3, dtype=torch.bfloat16))
        overlap.add_prediction(predictions, index, torch.ones(1, 4, 1, box.height*2, box.width*2))
    torch.testing.assert_close(features, torch.ones_like(features))
    torch.testing.assert_close(predictions, torch.ones_like(predictions))


@pytest.mark.parametrize('fault',['method','halo','legacy_position','partition'])
def test_request_gate_and_server_default_parity(fault):
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.anima.stagewise_config import validate_request
    config=dict(anima_partition_execution='stagewise',dit_partition_training_enabled=True,
        dit_partition_halo_tokens=0,train_unet=True)
    method='full_finetune'
    if fault=='method':method='lora'
    if fault=='halo':config['dit_partition_halo_tokens']=2
    if fault=='legacy_position':config['anima_partition_position_enabled']=True
    if fault=='partition':config['dit_partition_training_enabled']=False
    with pytest.raises(ValueError,match='Stagewise'):validate_request(config,method=method)
    assert TRAINING_DEFAULTS['anima_partition_execution']=='local'


def test_api_config_openapi_and_named_optimizer_continuation(tmp_path):
    from unittest.mock import patch
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    from core.training.base_trainer import BaseTrainer
    from types import SimpleNamespace
    request_values=dict(base_model_path='synthetic-anima.safetensors',training_method='full_finetune',
        total_steps=1,train_unet=True,dit_partition_training_enabled=True,dit_partition_halo_tokens=0,
        anima_partition_execution='stagewise',anima_stagewise_position_scale=0.,torch_compile='off')
    with patch('core.model_loader.ModelLoader.detect_model_type',return_value='anima'):
        request=TrainingRunCreateRequest(**request_values)
    config=_build_train_section(request.model_dump(),total_steps=1,epochs=None,train_unet=True,train_text_encoder=False,arch='anima')
    assert config['anima_partition_execution']=='stagewise' and config['anima_stagewise_position_scale']==0
    schema=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    properties=schema['components']['schemas']['TrainingRunCreateRequest']['properties']
    from api.param_defaults import TRAINING_DEFAULTS
    for key in ('anima_partition_execution','anima_stagewise_position_scale'):
        assert properties[key]['default']==TRAINING_DEFAULTS[key]
        assert TrainingRunCreateRequest.model_fields[key].default==TRAINING_DEFAULTS[key]
    model=model_for_test(False)
    named=list(model.named_parameters());optimizer=torch.optim.AdamW([p for _,p in named],lr=7e-7)
    for _,p in named:p.grad=torch.ones_like(p)
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    saved=copy.deepcopy(optimizer.state_dict());configure(model)
    live=list(reversed(list(model.named_parameters())))
    current=torch.optim.AdamW([p for _,p in live],lr=7e-7)
    proxy=SimpleNamespace(log_prefix='[stagewise]',_optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    assert BaseTrainer._load_optimizer_state_by_parameter_name(proxy,current,saved,
        [[n for n,_ in named]],[[n for n,_ in live]],'synthetic')
    assert not proxy._optimizer_fresh_param_ids.get(id(current),set())
    for name,p in live:
        for key,value in optimizer.state[dict(named)[name]].items():
            torch.testing.assert_close(current.state[p][key],value,rtol=0,atol=0)


def test_stagewise_admission_separates_scope_and_reserves_full_grid_cuts():
    from anima_partition_experiments_test import owner
    from core.models.anima.partition_training import activation_workload
    model=model_for_test(False)
    config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_halo_tokens=0,anima_cfg_penalty_enabled=True,anima_cfg_pair_probability=.5)
    trainer=owner(config,model)
    trainer.training_dtype=torch.bfloat16
    clean=torch.randn(3,4,16,16)
    local=activation_workload(trainer,clean)
    configure(model)
    stage=activation_workload(trainer,clean)
    assert stage.scope!=local.scope and stage.height==stage.width==16
    assert stage.batch==5 and stage.cold_extra_bytes>local.cold_extra_bytes
    pending=sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    assert stage.cold_extra_bytes==pending+3*5*8*8*24*4
    assert stage.use_cross_bucket_fit is False


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('route',['txt2img','img2img','inpaint'])
@pytest.mark.parametrize('halo',[0,2])
def test_lora_style_guide_controls_compose_in_stagewise_sampler(tmp_path,dtype,route,halo):
    from anima_control_lllite_test import control_file,entry,sampler_args
    from core.models.anima.control_lllite import control_scope,load_control
    from core.models.anima import anima_pipeline_ops as ops
    from core.inference.reference_style import StyleTransferConfig
    from core.inference.partition_conditioning import FlowGuide
    from core.pipeline_backends.anima import AnimaMixin
    from core.models.anima.residual_unet import model_topology_metadata
    model=model_for_test(False).eval();configure(model)
    model._preprocess_text_embeds=lambda context,*args:context
    control=tmp_path/'control.safetensors';control_file(model,control)
    key='lora_unet_blocks_0_self_attn_q_proj'
    path=tmp_path/'adapter.safetensors'
    save_file({key+'.lora_down.weight':torch.randn(2,24)*.1,
        key+'.lora_up.weight':torch.randn(24,2)*.1,key+'.alpha':torch.tensor(2.)},str(path),metadata=model_topology_metadata(model))
    backend=AnimaMixin();backend.anima_components={'transformer':model}
    assert backend._load_lora_anima([dict(path=str(path),strength=.7)])>0
    model.to(dtype)
    args=sampler_args(model,route,True)
    sampler=getattr(ops,'sample_'+route)
    args['spectrum_params']['anima_partition']['halo_tokens']=halo
    args['dtype']=dtype
    args['cond_embeds']['prompt_embeds']=args['cond_embeds']['prompt_embeds'].to(dtype)
    args.update(style_cfg=StyleTransferConfig(block_range=(0,6),adain_strength=.1),
        style_ref_x0=torch.randn(1,4,1,8,12).to(dtype),style_eps_ref=torch.randn(1,4,1,8,12).to(dtype))
    module=load_control(control,model)
    with control_scope(model,[(module,entry(control))]):actual=sampler(**args)
    assert torch.isfinite(actual).all() and model._style_ctx is None
    clean=torch.randn_like(actual)
    args['generator'].manual_seed(17)
    with control_scope(model,[(module,entry(control))]):
        guided=sampler(**args,reference_guides=[FlowGuide(clean,torch.randn_like(clean),.2,1.,1.)])
    torch.testing.assert_close(guided,actual*.8+clean*.2,rtol=0,atol=0)
    assert all(not m._forward_pre_hooks for m in model.modules())
    backend._unload_lora_anima()
    assert not torch.cuda.is_initialized()


def test_control_geometry_survives_checkpoint_backward(tmp_path):
    from anima_control_lllite_test import control_file,entry
    from core.models.anima.control_lllite import control_scope,load_control
    from core.inference.control_scope import control_step,control_progress
    from core.inference.partition_context import current_spatial_execution
    model=model_for_test(True)
    configure(model)
    reference=copy.deepcopy(model)
    for block in reference.blocks:block.gradient_checkpoint_mode='none'
    path=tmp_path/'control.safetensors';control_file(model,path)
    image=torch.randn(1,4,1,16,16);time=torch.tensor([.5]);text=torch.randn(1,3,12)
    boxes=[PartitionBox(0,0,4,8),PartitionBox(4,0,8,8)]
    values=[]
    for target,handoff in ((reference,False),(model,True)):
        module=load_control(path,target)
        with control_scope(target,[(module,entry(path))]):
            control_step(1,3)
            graph=target(image,time,text,padding_mask=torch.zeros(1,1,16,16),
                         stagewise_boxes=boxes,stagewise_handoff=handoff)
            losses=[]
            for i in range(len(boxes)):
                loss=graph.predict(i).float().square().mean()/len(boxes)
                losses.append(loss.detach())
                if handoff:graph.backward_tile(i,loss)
                else:
                    if i==0:total=loss
                    else:total=total+loss
            if handoff:graph.finish_backward()
            else:total.backward()
            values.append(torch.stack(losses))
        assert current_spatial_execution() is None and control_progress() is None
    torch.testing.assert_close(*values,rtol=0,atol=0)
    for name,p in model.named_parameters():
        expected=dict(reference.named_parameters())[name]
        assert (p.grad is None)==(expected.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,expected.grad,rtol=3e-4,atol=2e-6,msg=name)


def test_native_conditioner_gradients_and_single_update_boundary():
    from anima_partition_experiments_test import owner
    from anima_experiments_test import runtime
    from core.models.anima.anima_models import LLMAdapter
    from core.models.anima.partition_training import backward_regions,training_plan
    model=model_for_test(True,depth=28,detail=True)
    model.use_llm_adapter=True
    model.llm_adapter=LLMAdapter(12,12,16,num_layers=1,num_heads=2,
        embed=torch.nn.Embedding(16,12),self_attn=True)
    from core.models.anima.residual_unet import native_config
    from core.rewiring.spec import digest
    model._residual_unet_spec['base_config_sha256']=digest(native_config(model))
    configure(model)
    reference=copy.deepcopy(model)
    config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',
        dit_partition_fixed_count=2,dit_partition_halo_tokens=0,anima_mlp_constraint_enabled=True)
    trainer=owner(config,model)
    trainer.optimizer=torch.optim.AdamW(model.parameters(),lr=7e-7)
    rt=runtime(config)
    rt.targets={id(p):(name,p) for name,p in model.named_parameters()
        if any(name==f'blocks.{i}.mlp.layer{j}.weight' for i in range(6,22) for j in (1,2))}
    rt.references={key:p.detach().clone() for key,(_,p) in rt.targets.items()}
    rt._install_projection(trainer)
    trainer._anima_experiments=rt
    clean=torch.randn(1,4,16,16);noise=torch.randn_like(clean);sigma=torch.tensor([.4])
    text=torch.randn(1,5,12,requires_grad=True)
    aux=dict(source_mask=torch.ones(1,5,dtype=torch.long),
        t5_input_ids=torch.arange(7)[None],t5_attn_mask=torch.ones(1,7,dtype=torch.long))
    before={name:p.detach().clone() for name,p in model.named_parameters()}
    plan=training_plan(trainer,clean)
    backward_regions(trainer,clean=clean,noise=noise,sigma=sigma,prompt_embeds=text,
        anima_aux=aux,plan=plan,backward_scale=1.)
    actual_text_grad=text.grad.clone();text.grad=None
    canvas=.6*clean+.4*noise
    graph=reference(canvas.unsqueeze(2),sigma,text,padding_mask=torch.zeros(1,1,16,16),
        target_input_ids=aux['t5_input_ids'],target_attention_mask=aux['t5_attn_mask'],
        source_attention_mask=aux['source_mask'],stagewise_boxes=[r.core for r in plan.regions])
    total=0
    for index,region in enumerate(plan.regions):
        b=region.core
        target=(noise-clean)[...,2*b.top:2*b.bottom,2*b.left:2*b.right]
        total=total+(graph.predict(index)-target).square().mean()*b.tokens/plan.full_tokens
    total.backward()
    torch.testing.assert_close(actual_text_grad,text.grad,rtol=3e-4,atol=2e-6)
    for name,p in model.named_parameters():
        torch.testing.assert_close(p,before[name],rtol=0,atol=0)
        other=dict(reference.named_parameters())[name]
        assert (p.grad is None)==(other.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,other.grad,rtol=3e-4,atol=2e-6,msg=name)
    assert not trainer.optimizer.state and not rt.projections
    assert model.llm_adapter.out_proj.weight.grad.norm()>0
    steps=[]
    trainer.optimizer.register_step_post_hook(lambda *args:steps.append(1))
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    assert torch.isfinite(norm)
    trainer.optimizer.step()
    assert steps==[1] and len(rt.projections)==32 and set(rt.projections.values())=={1}
    assert all(int(state['step'])==1 for state in trainer.optimizer.state.values())
    assert not torch.cuda.is_initialized()
