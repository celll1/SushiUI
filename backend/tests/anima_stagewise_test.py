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


def model_for_test(checkpoint, compact=True):
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import native_config, restore_topology
    from core.rewiring.spec import OPERATORS, build_spec
    from core.rewiring.hybrid_spec import build_hybrid_spec, validate_hybrid_spec
    torch.manual_seed(319)
    model = Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=4,out_channels=4,
        model_channels=24,num_blocks=7,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
    base = build_spec('anima',[dict(name='main',block_count=7)],
        [dict(id='middle',stream='main',parent=None,start_block=2,end_block=5,down_factor=[2,2],**OPERATORS)],native_config(model))
    spec = build_hybrid_spec(base,stream_widths={'main':24},
        boundaries=[dict(id='boundary',region='middle',rank=6,kernel=3,fusion='full_rank')],
        refiners=[dict(id='local'+str(i),stream='main',after_block=i,rank=6,kernel=3) for i in range(7)],
        skips=[dict(id='fine',stream='main',source_after=0,destination_before=6,rank=6),
               dict(id='coarse',stream='main',source_after=2,destination_before=4,rank=6)])
    if compact:
        spec['multiscale_regions']=[dict(region='middle',width=8)]
        spec = validate_hybrid_spec(spec)
    restore_topology(model,spec)
    from core.rewiring.multiscale import install
    install(model,spec)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim>=2:p.normal_(0,.03)
    if checkpoint:model.enable_gradient_checkpointing()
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


@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('compact',[False,True])
@pytest.mark.parametrize('count',[2,4])
def test_handoff_matches_retained_graph(checkpoint,compact,count):
    first=model_for_test(checkpoint,compact)
    second=copy.deepcopy(first)
    states=[]
    losses=[]
    for model,handoff in ((first,False),(second,True)):
        torch.manual_seed(921)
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
        if a is not None:torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6,msg=name)
    for a,b in zip(states[0][2:],states[1][2:]):torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)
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
