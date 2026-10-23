"""Physical CUDA gates; no full-checkpoint architecture quality claim."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from core.attention import dispatch_attention
from core.attention.sparse import sparse_scope

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="physical CUDA required")


@pytest.mark.parametrize("layout",["BSHD","BHSD"])
def test_shared_physical_sol_and_exact_conditioning(layout):
    q,k,v=[torch.randn(1,129,2,128,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
    values=[x.transpose(1,2) for x in (q,k,v)] if layout=="BHSD" else [q,k,v]
    with torch.no_grad(),sparse_scope({"method":"sol","min_tokens":64,"failure_policy":"error"}) as state:
        out=dispatch_attention(*values,layout=layout,sparse_site="joint",sparse_exact=(121,8))
    actual=out.transpose(1,2) if layout=="BHSD" else out
    with torch.no_grad():expected=dispatch_attention(q[:,121:],k,v)
    assert torch.equal(actual[:,121:],expected)
    assert torch.isfinite(actual).all() and state["calls"]["sparse:sol"]==1


def test_real_moss_joint_uses_shared_kernel():
    from core.models.moss_image.vendor.pipeline_moss_image import _Block
    from core.models.moss_image.attention import install_attention
    block=_Block(128,256,1).to(device="cuda",dtype=torch.bfloat16).eval()
    install_attention(block,"native",training=False)
    with torch.no_grad(),sparse_scope({"method":"sol","min_tokens":64,"failure_policy":"error"}) as state:
        out=block(torch.randn(1,130,128,device="cuda",dtype=torch.bfloat16),
            torch.zeros(1,130,128,device="cuda",dtype=torch.bfloat16),
            torch.randn(1,6,128,device="cuda",dtype=torch.bfloat16),operator_grid=(8,16,2,(0,0)))
    assert torch.isfinite(out).all() and state["calls"]["sparse:sol"]==1


def test_real_iris_joint_uses_shared_kernel():
    from core.models.iris_3b.vendor.nn.attention import JointAttention
    from core.models.iris_3b.attention import attention_backend
    module=JointAttention(128,1).to(device="cuda",dtype=torch.bfloat16).eval()
    from core.models.iris_3b.vendor.nn.rope import rope_2d
    x=torch.randn(1,128,128,device="cuda",dtype=torch.bfloat16)
    y=x[:,:2].clone()
    rope=rope_2d(128,8,16).to("cuda")
    with torch.no_grad(),attention_backend(module,"native"),sparse_scope({"method":"sol","min_tokens":64,"failure_policy":"error"}) as state:
        out=module(x,y,rope_img=rope)
    assert torch.isfinite(out[0]).all() and state["calls"]["sparse:sol"]==1


def test_real_ltx_video_processor_only():
    from types import SimpleNamespace
    from diffusers.models.transformers.transformer_ltx2 import LTX2Attention
    from core.attention.instance_sites import declared_instance_sites
    video=LTX2Attention(128,heads=1,kv_heads=1,dim_head=128).to(device="cuda",dtype=torch.bfloat16).eval()
    original=video.processor
    owner=SimpleNamespace(is_ltx2_model=True,_ltx2_lora_transformer=lambda:SimpleNamespace(transformer_blocks=[SimpleNamespace(attn1=video)]))
    with torch.no_grad(),sparse_scope({"method":"sol","min_tokens":64,"failure_policy":"error"}) as state:
        with declared_instance_sites(owner,state):out=video(torch.randn(1,129,128,device="cuda",dtype=torch.bfloat16))
    assert torch.isfinite(out).all() and state["calls"]["sparse:sol"]==1
    assert video.processor is original


def test_anima_spatial_never_cross():
    from core.models.anima.anima_attention import attention
    values=[torch.randn(1,129,2,128,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
    with torch.no_grad(),sparse_scope({"method":"sol","min_tokens":64,"failure_policy":"error"}) as state:
        result=attention(list(values),sparse_spatial=True)
        attention(list(values))
    assert torch.isfinite(result).all() and state["calls"]["sparse:sol"]==1
    assert state["calls"]["dense:undeclared_or_exact_component"]==1
