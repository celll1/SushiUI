"""CPU semantics and integration contracts; mocked kernels are not GPU evidence."""
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from core.attention import AttentionMode, dispatch_attention
from core.attention import sparse
from core.attention.sol_reference import sol_attention_reference


@pytest.mark.parametrize("value", [[], "[]", "{", {"oops": 1}, {"tau": float("nan")},
    {"method":"sla"}, {"topk_ratio":0}, {"min_tokens":True}, {"dense_layers":[-1]},
    {"failure_policy":"silent"}])
def test_strict_options(value):
    with pytest.raises(ValueError): sparse.parse_options(value)


def test_defaults_and_canonical():
    from api.param_defaults import GENERATION_DEFAULTS as D, SPARSE_ATTENTION_DEFAULTS
    assert sparse.parse_options(D["sparse_attention"]) == SPARSE_ATTENTION_DEFAULTS
    assert sparse.canonical_options("") == ""
    options=sparse.parse_options({"method":"sol", "dense_layers":[2,0,2]})
    assert options["dense_layers"] == [0,2]
    assert sparse.parse_options(sparse.canonical_options(options)) == options


def qkv(tokens=65, heads=2, dim=128):
    g=torch.Generator().manual_seed(327)
    return [torch.randn(1,tokens,heads,dim,generator=g) for _ in range(3)]


@pytest.mark.parametrize("layout", ["BSHD", "BHSD"])
def test_cpu_no_cuda_and_byte_identical(layout,monkeypatch):
    def forbidden(*a,**k): raise AssertionError("CUDA touched on CPU")
    monkeypatch.setattr(torch.cuda,"_lazy_init",forbidden)
    q,k,v=qkv()
    if layout=="BHSD":q,k,v=[x.transpose(1,2) for x in (q,k,v)]
    with torch.no_grad():
        expected=dispatch_attention(q,k,v,layout=layout)
        with sparse.sparse_scope({"method":"sol", "min_tokens":64}) as state:
            actual=dispatch_attention(q,k,v,layout=layout,sparse_site="spatial")
    assert torch.equal(actual,expected)
    assert state["calls"]=={"dense:device_or_dtype":1}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("change,reason", [
    ({},"undeclared_or_exact_component"),({"sparse_site":"spatial","attn_mask":True},"mask_causal_or_dropout"),
    ({"sparse_site":"spatial","is_causal":True},"mask_causal_or_dropout"),
    ({"sparse_site":"spatial","mode":AttentionMode.TRAINING},"training_or_autograd"),
    ({"sparse_site":"spatial","short":True},"short_sequence"),
    ({"sparse_site":"spatial","gqa":True},"cross_gqa_or_appended_kv"),
    ({"sparse_site":"spatial","dim":64},"head_dim"),
])
def test_protected_components(change,reason):
    change=change.copy();q,k,v=qkv(dim=change.pop("dim",128))
    if change.pop("short",False):q,k,v=[x[:,:63] for x in (q,k,v)]
    if change.pop("gqa",False):k,v=k[:,:,:1],v[:,:,:1]
    if change.get("attn_mask") is True:change["attn_mask"]=torch.ones(1,1,1,k.shape[1],dtype=torch.bool)
    with torch.no_grad(), sparse.sparse_scope({"method":"sol","min_tokens":64}) as state:
        out=dispatch_attention(q,k,v,**change)
    assert out.shape==q.shape
    assert state["calls"]["dense:"+reason]==1


def test_autograd_never_approximates():
    q,k,v=[x.requires_grad_() for x in qkv()]
    with sparse.sparse_scope({"method":"sol","min_tokens":64}) as state:
        dispatch_attention(q,k,v,sparse_site="spatial").sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert state["calls"]=={"dense:training_or_autograd":1}


def test_shared_sol_sink_and_exact_rows(monkeypatch):
    from core.attention import sol
    q,k,v=qkv(tokens=129)
    received=[]
    def kernel(q,k,v,**kwargs):
        received.append(kwargs)
        return sol_attention_reference(q,k,v,tau=kwargs["tau"],sink_start=kwargs["sink_start"],
            sink_tokens=kwargs["sink_tokens"]).output
    monkeypatch.setattr(sparse,"_device_eligible",lambda q:True)
    monkeypatch.setattr(sol,"_validate_sol_qkv",lambda *a:None)
    monkeypatch.setattr(sol,"_load_sol_attention",lambda:kernel)
    with torch.no_grad(), sparse.sparse_scope({"method":"sol","min_tokens":64}) as state:
        actual=dispatch_attention(q,k,v,sparse_site="joint",sparse_exact=(121,8))
        dense=dispatch_attention(q,k,v)
        dense_rows=dispatch_attention(q[:,121:],k,v)
    assert torch.equal(actual[:,121:],dense_rows)
    torch.testing.assert_close(actual[:,121:],dense[:,121:],rtol=1e-5,atol=2e-6)
    assert received[0]["sink_start"]==121 and received[0]["sink_tokens"]==8
    assert state["calls"]["sparse:sol"]==1


@pytest.mark.parametrize("policy",["fallback","error"])
def test_missing_kernel_policy_no_repeated_attempt(monkeypatch,policy):
    from core.attention import sol
    monkeypatch.setattr(sparse,"_device_eligible",lambda q:True)
    def broken(*a,**k):raise RuntimeError("missing optional package")
    monkeypatch.setattr(sol,"run_sol_kernel",broken)
    q,k,v=qkv()
    with torch.no_grad(), sparse.sparse_scope({"method":"sol","min_tokens":64,"failure_policy":policy}) as state:
        if policy=="error":
            with pytest.raises(RuntimeError,match="missing optional"):dispatch_attention(q,k,v,sparse_site="spatial")
        else:
            for _ in range(2):dispatch_attention(q,k,v,sparse_site="spatial")
            assert state["calls"]["dense:kernel_failure"]==1
            assert state["calls"]["dense:kernel_disabled_after_failure"]==1
    assert state["disabled"].startswith("RuntimeError:")


def test_scope_exception_thread_isolation():
    def run(index):
        with sparse.sparse_scope({"method":"sol","tau":index}) as state:
            assert sparse._ACTIVE.get() is state
            return state["options"]["tau"]
    with ThreadPoolExecutor(2) as pool:assert list(pool.map(run,range(4)))==list(range(4))
    with pytest.raises(RuntimeError):
        with sparse.sparse_scope({"method":"sol"}):raise RuntimeError("cancel")
    assert sparse._ACTIVE.get() is None


def test_generation_receipt_and_compile_refusal():
    class Owner:
        @sparse.sparse_generation
        def run(self,params):
            with torch.no_grad():dispatch_attention(*qkv(),sparse_site="spatial")
            return 7
    p={"sparse_attention":'{"method":"sol","min_tokens":64}'}
    assert Owner().run(p)==7
    assert p["sparse_attention_actual"]["calls"]["dense:device_or_dtype"]==1
    with pytest.raises(ValueError,match="capture gate"):Owner().run({**p,"use_torch_compile":True})
    assert sparse._ACTIVE.get() is None


def test_api_contract():
    from api.routes import GenerationParams,Txt2VidRequest,generate_txt2img,generate_img2img,generate_inpaint,generate_outpaint
    from api.param_defaults import GENERATION_DEFAULTS as D
    for model in (GenerationParams,Txt2VidRequest):assert model.model_fields["sparse_attention"].default==D["sparse_attention"]
    for function in (generate_txt2img,generate_img2img,generate_inpaint,generate_outpaint):
        assert inspect.signature(function).parameters["sparse_attention"].default.default==D["sparse_attention"]
    import yaml
    spec=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8-sig"))
    assert spec["components"]["schemas"]["Txt2VidRequest"]["properties"]["sparse_attention"]["default"]==D["sparse_attention"]


def test_moss_declares_image_suffix_only(monkeypatch):
    from core.models.moss_image.vendor.pipeline_moss_image import _Block,_TextBlock
    from core.models.moss_image.attention import install_attention
    captured=[]
    def capture(q,k,v,**kwargs):captured.append(kwargs);return torch.zeros_like(q)
    monkeypatch.setattr("core.attention.dispatch_attention",capture)
    block=_Block(128,256,1).eval()
    install_attention(block,"native",training=False)
    with torch.no_grad():block(torch.randn(1,66,128),torch.zeros(1,66,128),torch.randn(1,6,128),operator_grid=(8,8,2,(0,0)))
    assert captured[0]["sparse_site"]=="joint" and captured[0]["sparse_exact"]==(64,2)
    text=_TextBlock(128,256,1).eval();install_attention(text,"native",training=False)
    with torch.no_grad():text(torch.randn(1,66,128),torch.zeros(1,66,128))
    assert "sparse_site" not in captured[-1]


def test_ltx_video_instance_restores_and_leaves_audio_cross(monkeypatch):
    from core.attention.instance_sites import declared_instance_sites, _VideoProcessor
    from diffusers.models.transformers.transformer_ltx2 import LTX2Attention
    video=LTX2Attention(query_dim=128, heads=1, kv_heads=1, dim_head=128, bias=True).eval()
    audio=LTX2Attention(query_dim=128, heads=1, kv_heads=1, dim_head=128, bias=True).eval()
    block=SimpleNamespace(attn1=video,audio_attn1=audio)
    owner=SimpleNamespace(is_ltx2_model=True,_ltx2_lora_transformer=lambda:SimpleNamespace(transformer_blocks=[block]))
    original,original_audio=video.processor,audio.processor
    values=torch.randn(1,65,128)
    with torch.no_grad(): baseline=video(values)
    with torch.no_grad(), sparse.sparse_scope({"method":"sol","min_tokens":64}) as state:
        with declared_instance_sites(owner,state):
            assert isinstance(video.processor,_VideoProcessor)
            assert audio.processor is original_audio
            actual=video(values)
    assert torch.equal(actual,baseline)
    assert video.processor is original
    assert state["calls"]["dense:device_or_dtype"]==1




def test_float64_autocast_preserves_sdpa_contract():
    values=[x.double() for x in qkv()]
    with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
        actual=dispatch_attention(*values)
    assert actual.dtype==torch.float64


def test_topk_adapter_contract_and_full_keep_oracle(monkeypatch):
    import sys
    q,k,v=qkv(tokens=129)
    seen={}
    def kernel(q,k,v,*,tau,topk_ratio,scale,sink_blocks,tail):
        seen.update(topk_ratio=topk_ratio,sink_blocks=sink_blocks,tail=tail)
        return q
    monkeypatch.setitem(sys.modules,"comfy_kitchen",SimpleNamespace(sol_attn=kernel,sol_attn_is_available=lambda d:True))
    assert sparse._topk_kernel(q,k,v,tau=1,topk_ratio=.25,start=65,count=64,scale=None) is q
    assert seen==dict(topk_ratio=.25,sink_blocks=[1,3],tail=True)
    oracle=sol_attention_reference(q,k,v,topk_ratio=1).output
    with torch.no_grad():dense=dispatch_attention(q,k,v)
    torch.testing.assert_close(oracle,dense,rtol=1e-5,atol=2e-6)


def test_flux_prefix_scope_on_exception_is_request_local():
    from core.attention.instance_sites import declared_instance_sites,joint_prefix
    class Root(torch.nn.Module):
        def forward(self,hidden_states,encoder_hidden_states=None,fail=False):
            assert joint_prefix()==encoder_hidden_states.shape[1]
            if fail:raise RuntimeError("cancel")
            return hidden_states
    root=Root();owner=SimpleNamespace(is_flux2_model=True,flux2_components={"transformer":root})
    with sparse.sparse_scope({"method":"sol"}) as state:
        with declared_instance_sites(owner,state):
            with pytest.raises(RuntimeError,match="cancel"):root(torch.ones(1,4,2),torch.ones(1,3,2),fail=True)
            assert joint_prefix() is None
            root(torch.ones(1,4,2),torch.ones(1,3,2))
    assert not root._forward_pre_hooks and not root._forward_hooks
    assert joint_prefix() is None


def test_disabled_reused_request_drops_old_sparse_receipt():
    class Owner:
        @sparse.sparse_generation
        def run(self,params):return 1
    p={"sparse_attention":"{\"method\":\"sol\"}"}
    Owner().run(p)
    assert "sparse_attention_actual" in p
    p["sparse_attention"]="   "
    Owner().run(p)
    assert "sparse_attention_actual" not in p
