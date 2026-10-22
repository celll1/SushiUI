"""Numerical reference-style kernel acceptance; public sampler wiring is separate."""
from types import SimpleNamespace
import pytest
import torch
from core.inference.reference_style import StyleContext
from core.models.iris_3b.style_attention import configuration,dispatch_style,style_scope
from core.models.iris_3b.attention import attention_backend
from iris_3b_native_test import fixture_model
from iris_3b_full_trainer_test import cpu_threads


def config(**values):
    return configuration(dict(block_range=[0,2],ref_k_strength=.8,adain_strength=.4)|values,3,16)


def sdpa(q,k,v,**kwargs):
    return torch.nn.functional.scaled_dot_product_attention(q,k,v,**kwargs)


@pytest.mark.parametrize("progress",[0.,.4,1.])
def test_frequency_scale_tracks_native_interwoven_pairs(progress):
    cfg=config()
    vector=cfg.get_freq_scale_vector(16,progress,torch.device("cpu"),torch.float32)
    high=cfg.high_scale_start+(cfg.high_scale_end-cfg.high_scale_start)*progress
    low=cfg.low_scale_start+(cfg.low_scale_end-cfg.low_scale_start)*progress
    expected=high+(low-high)*torch.linspace(0,1,4)**cfg.beta
    torch.testing.assert_close(vector,expected.repeat_interleave(4))


@pytest.mark.parametrize("key,value",[("adain_strength",1.1),("ref_k_strength",float("nan")),
    ("beta",-1),("rope_offset",1),("style_guidance_scale",1),("end_step",1001),
    ("block_range",[0,3]),("value_mode","bad")])
def test_config_refuses_unimplemented_or_invalid_contracts(key,value):
    with pytest.raises(ValueError):config(**{key:value})


@pytest.mark.parametrize("heads,kv_heads",[(4,4),(4,2)])
@pytest.mark.parametrize("first,count",[(0,1),(1,1),(0,3)])
@pytest.mark.parametrize("mask_kind",[None,"bool","float"])
def test_capture_injection_preserves_nonconditional_outputs(heads,kv_heads,first,count,mask_kind):
    torch.manual_seed(87)
    q=torch.randn(3,heads,7,16);k=torch.randn(3,kv_heads,7,16);v=torch.randn_like(k)
    mask=None
    if mask_kind is not None:
        mask=torch.ones(3,1,7,7,dtype=torch.bool);mask[:,:,:,1]=False
        if mask_kind=="float":mask=torch.zeros_like(mask,dtype=torch.float32).masked_fill(~mask,float("-inf"))
    cfg=config();capture=StyleContext("capture",cfg)
    module=SimpleNamespace(_iris_style_info=(capture,0,3,7,0,1))
    rq,rk,rv=q[:1]*.7,k[:1]*.3,v[:1]+.4
    dispatch_style(module,sdpa,rq,rk,rv,enable_gqa=kv_heads!=heads)
    saved=capture.store[0]
    assert saved[0].shape==(1,4,heads,16) and saved[1].shape==(1,4,kv_heads,16)
    assert not saved[0].requires_grad and saved[0].data_ptr()!=rq.data_ptr()
    inject=StyleContext("inject",cfg,store=capture.store,progress=.4)
    module._iris_style_info=(inject,0,3,7,first,count)
    result=dispatch_style(module,sdpa,q,k,v,attn_mask=mask,enable_gqa=kv_heads!=heads)
    baseline=sdpa(q,k,v,attn_mask=mask,enable_gqa=kv_heads!=heads)
    assert result.shape==baseline.shape and torch.isfinite(result).all()
    assert not torch.equal(result[first:first+count],baseline[first:first+count])
    if first:assert torch.equal(result[:first],baseline[:first])
    if first+count<3:assert torch.equal(result[first+count:],baseline[first+count:])


def test_zero_style_is_one_dispatch_with_original_tensors():
    cfg=config(ref_k_strength=0,adain_strength=0);ctx=StyleContext("inject",cfg,store={0:None})
    module=SimpleNamespace(_iris_style_info=(ctx,0,3,7,1,1));calls=[]
    q=torch.randn(3,2,7,16)
    def dispatch(q_,k_,v_,**kw):calls.append((q_,k_,v_));return q_
    assert dispatch_style(module,dispatch,q,q,q) is q
    assert len(calls)==1 and all(t is q for t in calls[0])


@pytest.mark.parametrize("combine",["stack","common_concept"])
def test_multi_reference_ordered_collection_works_with_gqa(combine):
    q=torch.randn(2,4,7,16);k=torch.randn(2,2,7,16);v=torch.randn_like(k)
    cfg=config();refs=[]
    for multiplier in (.2,1.3):
        capture=StyleContext("capture",cfg)
        module=SimpleNamespace(_iris_style_info=(capture,0,3,7,0,1))
        dispatch_style(module,sdpa,q[:1]*multiplier,k[:1]*multiplier,v[:1]*multiplier,enable_gqa=True)
        refs.append((capture.store,cfg))
    context=StyleContext("inject",cfg,refs=refs,combine_mode=combine)
    module._iris_style_info=(context,0,3,7,1,1)
    result=dispatch_style(module,sdpa,q,k,v,enable_gqa=True)
    assert torch.isfinite(result).all()
    assert torch.equal(result[:1],sdpa(q[:1],k[:1],v[:1],enable_gqa=True))


@torch.no_grad()
def test_real_native_capture_excludes_text_and_pixel_and_restores_after_error():
    model,cfg,positive,_=fixture_model();model.eval()
    head_dim=cfg.model.hidden_size//cfg.model.num_heads
    style=configuration(dict(block_range=[0,len(model.blocks)-1]),len(model.blocks),head_dim)
    context=StyleContext("capture",style)
    pixels=torch.randn(2,3,12,8);time=torch.ones(2)
    original_hooks=[len(module._forward_pre_hooks) for module in model.modules()]
    with attention_backend(model,"normal"):
        baseline=model(pixels,time,positive.embeddings,y_mask=positive.mask).x
        with pytest.raises(RuntimeError,match="capture failure"):
            with style_scope(model,context):
                output=model(pixels,time,positive.embeddings,y_mask=positive.mask).x
                assert torch.equal(output,baseline)
                raise RuntimeError("capture failure")
    assert set(context.store)==set(range(len(model.blocks)))
    for entry in context.store.values():assert entry[0].shape[1]==6
    assert all(not hasattr(module,"_iris_style_info") for module in model.modules())
    assert original_hooks==[len(module._forward_pre_hooks) for module in model.modules()]


def test_training_scope_is_refused():
    model,_,_,_=fixture_model()
    with pytest.raises(ValueError,match="inference-only"):
        with style_scope(model,StyleContext("capture",config())):pass

@pytest.mark.parametrize("topology",["native","residual","hybrid"])
@torch.no_grad()
def test_actual_main_stream_injection_changes_only_selected_batch(topology):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=fixture()
    if topology!="native":
        if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
        restore_topology(model,spec)
    _,_,positive,_=fixture_model();model.eval()
    style=configuration(dict(block_range=[0,len(model.blocks)-1]),len(model.blocks),
                        cfg.model.hidden_size//cfg.model.num_heads)
    pixels=torch.randn(2,3,16,16);time=torch.ones(2)
    context=StyleContext("capture",style)
    with attention_backend(model,"normal"):
        baseline=model(pixels,time,positive.embeddings,y_mask=positive.mask).x
        with style_scope(model,context,first=0,count=1):
            model(pixels*.5,time,positive.embeddings,y_mask=positive.mask)
        inject=StyleContext("inject",style,store=context.store,progress=.3)
        with style_scope(model,inject,first=1,count=1):
            result=model(pixels,time,positive.embeddings,y_mask=positive.mask).x
    assert torch.equal(result[:1],baseline[:1])
    assert not torch.equal(result[1:],baseline[1:])
    assert torch.isfinite(result).all()
    assert all(not hasattr(module,"_iris_style_info") for module in model.modules())
