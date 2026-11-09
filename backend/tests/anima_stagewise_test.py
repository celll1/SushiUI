"""CPU gradient handoff against an independently retained stage graph."""
import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(1)

from core.training.partition import PartitionBox
from core.models.anima.stagewise import hidden_graph


def model_for_test(checkpoint, compact=True, *,depth=7,detail=False):
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import native_config, restore_topology
    from core.rewiring.spec import OPERATORS, build_spec
    from core.rewiring.hybrid_spec import build_hybrid_spec, validate_hybrid_spec
    torch.manual_seed(319)
    model = Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=4,out_channels=4,
        model_channels=24,num_blocks=depth,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
    first,last=(2,5) if depth==7 else (6,22)
    base = build_spec('anima',[dict(name='main',block_count=depth)],
        [dict(id='middle',stream='main',parent=None,start_block=first,end_block=last,down_factor=[2,2],**OPERATORS)],native_config(model))
    if depth==28:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(base,{'main':24})
    else:
        spec = build_hybrid_spec(base,stream_widths={'main':24},
            boundaries=[dict(id='boundary',region='middle',rank=6,kernel=3,fusion='full_rank')],
            refiners=[dict(id='local'+str(i),stream='main',after_block=i,rank=6,kernel=3) for i in range(7)],
            skips=[dict(id='fine',stream='main',source_after=0,destination_before=6,rank=6),
                   dict(id='coarse',stream='main',source_after=2,destination_before=4,rank=6)])
    if detail:
        spec['detail_skip']='adaptive_parent_v1'
    if compact:
        spec['multiscale_regions']=[dict(region='middle',width=8)]
    spec = validate_hybrid_spec(spec)
    restore_topology(model,spec)
    from core.rewiring.multiscale import install
    install(model,spec)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim>=2:p.normal_(0,.03)
        if detail:
            for gate in model.rewiring_detail_gates.regions.values():gate.coefficients.fill_(.1)
    if checkpoint:
        model.enable_gradient_checkpointing()
        if isinstance(checkpoint,str):
            for block in model.blocks:block.gradient_checkpoint_mode=checkpoint
    return model


def setup(model, count=2):
    hidden=torch.randn(2,1,8,8,24,requires_grad=True)
    source=torch.randn(2,3,12,requires_grad=True)
    sigma=torch.tensor([.3,.8],requires_grad=True)
    embedding,adaln=model.t_embedder(sigma[:,None])
    embedding=model.t_embedding_norm(embedding)
    text=source*1.1
    from core.models.anima import anima_attention as attention
    attention_params = attention.AttentionParams.create_attention_params(
        model.attn_mode,model.split_attn,attention.AttentionMode.TRAINING)
    boxes=[PartitionBox(0,0,4,8),PartitionBox(4,0,8,8)] if count==2 else [
        PartitionBox(y,x,y+4,x+4) for y in (0,4) for x in (0,4)]
    return hidden,source,sigma,embedding,text,adaln,boxes,attention_params


@pytest.mark.parametrize('checkpoint',[False,True,'cpu_offload','async_cpu_offload'])
@pytest.mark.parametrize('compact',[False,True])
@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('autocast',[False,True])
def test_handoff_matches_retained_graph(checkpoint,compact,count,autocast):
    first=model_for_test(checkpoint,compact)
    second=copy.deepcopy(first)
    states=[]
    losses=[]
    for model,handoff in ((first,False),(second,True)):
        torch.manual_seed(921)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=autocast):
            h,source,sigma,time,text,adaln,boxes,attn=setup(model,count)
            rotary=model.pos_embedder(h)
            graph=hidden_graph(model,h,time,text,attn,False,rotary,adaln,boxes,handoff=handoff)
            outputs=[]
            for i,box in enumerate(boxes):
                output=graph.suffix(i,lambda value,box,conditions:value*conditions[0][:,None,:, :])
                outputs.append(output.detach())
                loss=(output.float().square().mean()+.03*output.float().mean())/len(boxes)
                if handoff:graph.backward_tile(i,loss)
                else:losses.append(loss)
            if handoff:graph.finish_backward()
            else:sum(losses).backward()
        states.append((outputs,{n:None if p.grad is None else p.grad.clone() for n,p in model.named_parameters()},h.grad,source.grad,sigma.grad))
    for a,b in zip(states[0][0],states[1][0]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for name,a in states[0][1].items():
        b=states[1][1][name]
        assert (a is None)==(b is None),name
        if a is not None:
            if autocast:
                assert torch.isfinite(b).all(),name
                relative=(a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-12)
                assert relative < .02,(name,float(relative))
            else:torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6,msg=name)
    for a,b in zip(states[0][2:],states[1][2:]):
        if autocast:
            assert (a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-12) < .02
        else:torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('checkpoint',[False,True])
def test_one_tile_matches_existing_native_hybrid(checkpoint):
    from core.models.anima.residual_unet import run_rewired_anima
    model=model_for_test(checkpoint)
    h,_,_,time,text,adaln,_,attn=setup(model)
    rotary=model.pos_embedder(h)
    expected=run_rewired_anima(model,h,time,text,attn,False,rotary,adaln,None,model._residual_unet_spec)
    graph=hidden_graph(model,h,time,text,attn,False,rotary,adaln,[PartitionBox(0,0,8,8)])
    actual=graph.suffix(0,lambda v,b,c:v)
    torch.testing.assert_close(actual,expected[:,0],rtol=0,atol=0)


def test_consumed_middle_is_released_before_prefix_backward(monkeypatch):
    import weakref
    from core.rewiring import stagewise
    model=model_for_test(True)
    h,_,_,time,text,adaln,boxes,attn=setup(model)
    graph=hidden_graph(model,h,time,text,attn,False,model.pos_embedder(h),adaln,boxes,handoff=True)
    middle,leaf=weakref.ref(graph.middle),weakref.ref(graph.middle_leaf)
    for index in range(len(boxes)):
        graph.backward_tile(index,graph.suffix(index,lambda v,b,c:v).square().mean()/len(boxes))
    original=stagewise._propagate
    calls=[]
    def propagate(values,gradients):
        if calls:
            assert graph.middle is None and graph.middle_leaf is None
            assert middle() is None and leaf() is None
        calls.append(1)
        return original(values,gradients)
    monkeypatch.setattr(stagewise,'_propagate',propagate)
    graph.finish_backward()
    assert len(calls)==4 and graph.closed and not graph.entries


def test_28_block_topology_and_adaptive_detail_gradient_handoff():
    model=model_for_test(True,depth=28,detail=True)
    reference=copy.deepcopy(model)
    results=[]
    for target,handoff in ((reference,False),(model,True)):
        torch.manual_seed(313)
        h,source,sigma,time,text,adaln,boxes,attn=setup(target)
        graph=hidden_graph(target,h,time,text,attn,False,target.pos_embedder(h),adaln,boxes,handoff=handoff)
        losses=[]
        for index in range(len(boxes)):
            loss=graph.suffix(index,lambda value,box,conditions:value).square().mean()/len(boxes)
            losses.append(loss)
            if handoff:graph.backward_tile(index,loss)
        if handoff:graph.finish_backward()
        else:sum(losses).backward()
        results.append(torch.stack([v.detach() for v in losses]))
    torch.testing.assert_close(*results,rtol=0,atol=0)
    for name,p in model.named_parameters():
        other=dict(reference.named_parameters())[name]
        assert (p.grad is None)==(other.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,other.grad,rtol=3e-4,atol=2e-6,msg=name)


def test_block_counts_and_full_canvas_coarse_context():
    model=model_for_test(False)
    h,_,_,time,text,adaln,boxes,attn=setup(model)
    calls={i:[] for i in range(7)}
    handles=[block.register_forward_pre_hook(lambda m,args,i=i:calls[i].append(tuple(args[0].shape[2:4])))
             for i,block in enumerate(model.blocks)]
    graph=hidden_graph(model,h,time,text,attn,False,model.pos_embedder(h),adaln,boxes)
    for i in range(2):graph.suffix(i,lambda v,b,c:v)
    for handle in handles:handle.remove()
    assert all(calls[i]==[(4,8),(4,8)] for i in (0,1,5,6))
    assert all(calls[i]==[(4,4)] for i in (2,3,4))


@pytest.mark.parametrize('boxes',[
    [],[PartitionBox(0,0,8,6)],
    [PartitionBox(0,0,6,8),PartitionBox(4,0,8,8)],
    [PartitionBox(0,0,3,8),PartitionBox(3,0,8,8)]])
def test_invalid_tiles_fail_before_execution(boxes):
    model=model_for_test(False)
    h,_,_,time,text,adaln,_,attn=setup(model)
    with pytest.raises(ValueError,match='Stagewise'):
        hidden_graph(model,h,time,text,attn,False,model.pos_embedder(h),adaln,boxes)


@pytest.mark.parametrize('q',[.05,.5,1.])
@pytest.mark.parametrize('jitter',['off','mismatch','aligned'])
@pytest.mark.parametrize('autocast',[False,True])
def test_production_loss_and_cfg_survey_match_stitched_graph(q,jitter,autocast,tile_budget=None):
    from anima_partition_experiments_test import owner
    from core.models.anima.partition_training import training_plan,backward_regions
    from core.training.anima_experiments import prepare_pairs,split_pair_prediction,paired_flow_losses,penalty,jitter_inputs
    model=model_for_test(True)
    model._preprocess_text_embeds=lambda context,*args:context
    from core.models.anima.stagewise_config import configure_training
    configure_training(model,{'anima_partition_execution':'stagewise'})
    reference=copy.deepcopy(model)
    config=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_halo_tokens=0,anima_cfg_penalty_enabled=True,anima_cfg_pair_probability=q,
        anima_cfg_penalty_weight=.01,anima_input_jitter_mode=jitter,anima_input_jitter_strength=.4)
    if tile_budget is not None:
        config.update(dit_partition_mode='tile_budget',dit_partition_full_frame_max_tokens=1,
                      anima_partition_execution='stagewise', enable_bucketing=True,
                      anima_partition_tile_budgets=[dict(max_tokens=tile_budget,weight=1)])
    if q==.5:
        config['anima_cfg_penalty_max_rms']=1e-4
    trainer=owner(config,model)
    trainer.reconstruction_loss_weight=.15 if q==.5 else 0.
    trainer.mixed_precision=autocast
    trainer.training_dtype=torch.bfloat16 if autocast else torch.float32
    trainer._guidance_null_encoding=(torch.zeros(512,12),{
        key:torch.ones(512,dtype=torch.long) for key in ('source_mask','t5_input_ids','t5_attn_mask')})
    teacher=owner(config,reference)
    teacher._guidance_null_encoding=trainer._guidance_null_encoding
    torch.manual_seed(671)
    clean=torch.randn(3,4,16,16).to(trainer.training_dtype);noise=torch.randn_like(clean)
    sigma=torch.tensor([.1,.5,.9],dtype=trainer.training_dtype)
    text=(torch.randn(3,512,12,dtype=trainer.training_dtype)+1).requires_grad_()
    aux={k:torch.ones(3,512,dtype=torch.long) for k in ('source_mask','t5_input_ids','t5_attn_mask')}
    dropped=torch.tensor([True,False,True])
    plan=training_plan(trainer,clean)
    scale=.125
    actual=backward_regions(trainer,clean=clean,noise=noise,sigma=sigma,prompt_embeds=text,
        anima_aux=aux,plan=plan,backward_scale=scale,cfg_drop_mask=dropped)
    actual_text_grad=text.grad.clone();text.grad=None
    canvas,labels,physical=jitter_inputs(clean,noise,sigma,mode=jitter,strength=.4,
        draws=teacher._anima_experiments.draws['jitter'] if jitter!='off' else None)
    pair=prepare_pairs(teacher,text,aux,dropped)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=autocast):
        graph=reference(x=pair.expand(canvas).unsqueeze(2),timesteps=pair.expand(labels),context=pair.context,
            padding_mask=canvas.new_zeros(len(pair.context),1,16,16),
            target_input_ids=pair.auxiliary['t5_input_ids'],stagewise_boxes=[r.core for r in plan.regions])
        stitched=canvas.new_empty(len(pair.context),4,16,16)
        for i,region in enumerate(plan.regions):
            b=region.core
            stitched[...,2*b.top:2*b.bottom,2*b.left:2*b.right]=graph.predict(i)
    primary,triple=split_pair_prediction(stitched,pair,len(clean))
    flow=paired_flow_losses(primary,noise-clean,triple,.1,dropped=pair.dropped).mean()
    cap,_=penalty(triple[1],triple[2],probability=q,full_batch=len(clean),scale=7,step=.05,
        maximum=config.get('anima_cfg_penalty_max_rms',.025))
    if q==.5:assert float(cap.detach())>0
    recovered=canvas.float()-physical.float()*primary.float()
    recon=(recovered-clean.float()).square().mean()
    weight=trainer.reconstruction_loss_weight
    expected=(1-weight)*flow+weight*recon+.01*cap
    (expected*scale).backward()
    assert actual[0]==pytest.approx(float(expected.detach()),rel=2e-5,abs=2e-6)
    assert trainer._anima_experiments.counters=={'pair':1,'jitter':int(jitter!='off')}
    if autocast:
        assert (actual_text_grad.float()-text.grad.float()).norm()/text.grad.float().norm().clamp_min(1e-12) < .02
    else:torch.testing.assert_close(actual_text_grad,text.grad,rtol=3e-4,atol=2e-6)
    for name,p in model.named_parameters():
        other=dict(reference.named_parameters())[name]
        assert (p.grad is None)==(other.grad is None),name
        if p.grad is not None:
            if autocast:
                assert torch.isfinite(p.grad).all(),name
                relative=(p.grad-other.grad).float().norm()/other.grad.float().norm().clamp_min(1e-12)
                assert relative < .02,(name,float(relative),float(p.grad.norm()),float(other.grad.norm()))
            else:
                torch.testing.assert_close(p.grad,other.grad,rtol=3e-4,atol=2e-6,msg=name)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('budget',[24,12])
def test_adaptive_partition_cfg_checkpoint_backward(budget):
    test_production_loss_and_cfg_survey_match_stitched_graph(.5,'mismatch',True,tile_budget=budget)
