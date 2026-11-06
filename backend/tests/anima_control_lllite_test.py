"""Synthetic v2 control artifacts through native, partition and hybrid samplers."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

torch.cuda.get_device_capability=lambda *a,**k:(8,9)
torch.cuda._lazy_init=lambda *a,**k:None
torch._C._cuda_init=lambda *a,**k:None
torch.set_num_threads(1)

from core.models.anima.control_lllite import AnimaControl,load_control,control_scope,condition_image
from core.inference.control_scope import control_step,control_progress,owned_control_hooks
from anima_partition_position_test import tiny_model
from hybrid_anima_test import native


def control_file(model,path,channels=3):
    names=[f'lllite_dit_blocks_{i}_{kind}' for i in range(len(model.blocks))
        for kind in ('self_attn_q_proj','self_attn_k_proj','self_attn_v_proj','cross_attn_q_proj','mlp_layer1')]
    spec=dict(cond_dim=8,cond_emb_dim=4,mlp_dim=6,n_resblocks=1,use_aspp=False,aspp_dilations=(1,2),
        cond_in_channels=channels,inpaint_masked_input=channels==4,targets=names)
    module=AnimaControl(model,spec)
    with torch.no_grad():
        for param in module.parameters():param.normal_(0,.15)
    meta={'lllite.version':'2',**{'lllite.'+k:str(v).lower() for k,v in spec.items()
        if k not in ('targets','aspp_dilations','n_resblocks')}}
    meta.update({'lllite.cond_resblocks':'1','lllite.aspp_dilations':'1,2'})
    save_file(module.state_dict(),str(path),metadata=meta)
    return module


def entry(path,**values):
    return dict(model_path=str(path),strength=.7,start_step=0,end_step=1000,
        image=Image.new('RGB',(48,32),'white'),enable_preprocessor=False,**values)


def sampler_args(model,route,partition):
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from anima_partition_generation_test import settings
    cond=dict(prompt_embeds=torch.randn(1,3,12),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    args=dict(transformer=model,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,uncond_embeds=cond,
        num_inference_steps=2,guidance_scale=2.,device='cpu',dtype=torch.float32,
        spectrum_params=dict(anima_partition=settings() if partition else dict(mode='off')),
        generator=torch.Generator().manual_seed(17))
    if route=='txt2img':args.update(height=128,width=192)
    else:args.update(init_latents=torch.randn(1,4,1,8,12),denoising_strength=1.)
    if route=='inpaint':args['mask_latents']=torch.ones(1,1,1,8,12)
    return args


@pytest.mark.parametrize('partition',[False,True])
@pytest.mark.parametrize('route',['txt2img','img2img','inpaint'])
def test_public_samplers_apply_control_and_release_hooks(tmp_path,route,partition):
    from core.models.anima import anima_pipeline_ops as ops
    model,_=tiny_model();model.eval()
    model.anima_partition_global_adapter.enable_position()
    path=tmp_path/'control.safetensors';control_file(model,path)
    original={k:p.clone() for k,p in model.state_dict().items()}
    args=sampler_args(model,route,partition)
    torch.manual_seed(9)
    expected=getattr(ops,'sample_'+route)(**args)
    args['generator'].manual_seed(17)
    actual=getattr(ops,'sample_'+route)(**args,control_conditions=[entry(path)])
    assert torch.isfinite(actual).all() and not torch.equal(actual,expected)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in original.items())
    assert all(not m._forward_pre_hooks for m in model.modules()) and control_progress() is None
    args['generator'].manual_seed(17)
    again=getattr(ops,'sample_'+route)(**args)
    torch.testing.assert_close(again,expected,rtol=0,atol=0)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_hybrid_position_lora_style_and_controls_compose_and_cleanup(native,tmp_path,dtype):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.partition_global import configure_training
    from core.inference.reference_style import StyleTransferConfig
    from core.pipeline_backends.anima import AnimaMixin
    from core.adapters import CompositeAdapterLayer
    model,_=native;model.eval()
    global_adapter=configure_training(model,dict(dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=4,dit_partition_global_tokens=2,anima_partition_position_enabled=True))
    with torch.no_grad():global_adapter.position.weight.normal_(0,.1)
    path=tmp_path/'control.safetensors';control_file(model,path)
    # The real generation session installs the selected file over the live tiny DiT.
    lora=tmp_path/'adapter.safetensors'
    key='lora_unet_blocks_0_self_attn_q_proj'
    from core.models.anima.residual_unet import model_topology_metadata
    save_file({key+'.lora_down.weight':torch.randn(2,24)*.1,
        key+'.lora_up.weight':torch.randn(24,2)*.1,key+'.alpha':torch.tensor(2.)},str(lora),metadata=model_topology_metadata(model))
    backend=AnimaMixin();backend.anima_components={'transformer':model}
    assert backend._load_lora_anima([dict(path=str(lora),strength=.7)])>0
    model.to(dtype)
    args=sampler_args(model,'txt2img',True)
    args['dtype']=dtype
    args['cond_embeds']['prompt_embeds']=args['cond_embeds']['prompt_embeds'].to(dtype)
    cfg=StyleTransferConfig(block_range=(0,6),adain_strength=.1)
    args.update(style_cfg=cfg,style_ref_x0=torch.randn(1,4,1,8,12).to(dtype),
        style_eps_ref=torch.randn(1,4,1,8,12).to(dtype))
    observed=[]
    module=load_control(path,model)
    handle=module.lllite_conditioning1.register_forward_hook(lambda m,a,o:observed.append(o.shape))
    try:
        with control_scope(model,[(module,entry(path)),(load_control(path,model),entry(path))]):
            actual=ops.sample_txt2img(**args)
        assert torch.isfinite(actual).all() and observed==[torch.Size([1,actual.shape[-2]*actual.shape[-1]//4,4])]
        assert isinstance(model.blocks[0].self_attn.q_proj,CompositeAdapterLayer)
        assert model._style_ctx is None and all(not m._forward_pre_hooks for m in model.modules())
        from core.inference.partition_conditioning import FlowGuide
        clean=torch.randn_like(actual)
        args['generator'].manual_seed(17)
        with control_scope(model,[(module,entry(path)),(load_control(path,model),entry(path))]):
            guided=ops.sample_txt2img(**args,reference_guides=[FlowGuide(clean,torch.randn_like(clean),.2,1.,1.)])
        torch.testing.assert_close(guided,actual*.8+clean*.2,rtol=0,atol=0)
        fault=model.blocks[0].register_forward_pre_hook(lambda *a:(_ for _ in ()).throw(RuntimeError('injected')))
        try:
            with pytest.raises(RuntimeError,match='injected'):
                with control_scope(model,[(module,entry(path))]):ops.sample_txt2img(**args)
            assert len(model.blocks[0]._forward_pre_hooks)==1 and not model._forward_pre_hooks
        finally:fault.remove()
    finally:
        handle.remove()
        backend._unload_lora_anima()
    assert not isinstance(model.blocks[0].self_attn.q_proj,CompositeAdapterLayer)


def test_v2_equation_matches_independent_formula_and_strict_weight_loading(tmp_path):
    model,_=tiny_model();path=tmp_path/'control.safetensors'
    original=control_file(model,path);restored=load_control(path,model)
    for key,value in original.state_dict().items():assert torch.equal(value,restored.state_dict()[key])
    branch=restored.get_submodule(restored.spec['targets'][0])
    x=torch.randn(2,1,2,3,24);condition=torch.randn(1,6,4)
    cond=condition+branch.depth_embed
    gamma,beta=torch.nn.functional.linear(cond,branch.cond_to_film.weight,branch.cond_to_film.bias).chunk(2,-1)
    hidden=torch.nn.functional.silu(torch.nn.functional.linear(x.flatten(1,3),branch.down.weight,branch.down.bias))
    middle=torch.nn.functional.linear(torch.cat((cond.expand(2,-1,-1),hidden),-1),branch.mid.weight,branch.mid.bias)
    expected=torch.nn.functional.linear(torch.nn.functional.silu(middle*(1+gamma)+beta),branch.up.weight,branch.up.bias)
    torch.testing.assert_close(branch(x,condition),expected.reshape_as(x),rtol=3e-6,atol=5e-8)
    broken=original.state_dict();broken.pop(next(iter(broken)))
    from safetensors import safe_open
    with safe_open(path,framework='pt') as source:meta=source.metadata()
    save_file(broken,str(tmp_path/'bad.safetensors'),metadata=meta)
    with pytest.raises(RuntimeError,match='Missing key'):load_control(tmp_path/'bad.safetensors',model)
    image=Image.new('RGBA',(32,32),(255,255,255,0))
    pixels=condition_image(image,2,2,dict(cond_in_channels=4,inpaint_masked_input=True),'cpu',torch.float32)
    assert pixels.shape==(1,4,32,32) and torch.count_nonzero(pixels[:,:3])==0 and torch.all(pixels[:,3]==1)
    assert not torch.cuda.is_initialized()


def test_shared_hook_scope_nesting_owns_only_its_handles():
    model=torch.nn.Linear(2,2)
    outer=model.register_forward_pre_hook(lambda *a:None)
    with pytest.raises(RuntimeError):
        with owned_control_hooks() as first:
            first.append(model.register_forward_pre_hook(lambda *a:None));control_step(0,2)
            with owned_control_hooks() as second:
                second.append(model.register_forward_pre_hook(lambda *a:None));control_step(1,2)
            assert control_progress()==0 and len(model._forward_pre_hooks)==2
            raise RuntimeError()
    assert control_progress() is None and len(model._forward_pre_hooks)==1
    outer.remove()


def test_partition_control_features_keep_global_origin_and_encode_once(tmp_path):
    from core.training.partition import PartitionBox
    model,_=tiny_model();model.eval()
    path=tmp_path/'control.safetensors';control_file(model,path)
    control=load_control(path,model)
    pixels=Image.new('RGB',(96,64),'blue');pixels.paste((230,30,10),(0,32,96,64))
    record=entry(path);record['image']=pixels
    with torch.no_grad():
        full=control.lllite_conditioning1(condition_image(pixels,4,6,control.spec,'cpu',torch.float32)).reshape(1,4,6,4)
    observed=[];encodes=[]
    branch=control.get_submodule('lllite_dit_blocks_0_self_attn_q_proj')
    capture=branch.register_forward_pre_hook(lambda m,a:observed.append(a[1].detach().clone()))
    counter=control.lllite_conditioning1.register_forward_hook(lambda *a:encodes.append(1))
    source=torch.randn(1,4,1,8,12)
    try:
        with torch.no_grad(),control_scope(model,[(control,record)]):
            control_step(0,2)
            for top,bottom in ((0,2),(2,4)):
                box=PartitionBox(top,0,bottom,6)
                model(source[...,top*2:bottom*2,:],torch.tensor([.5]),torch.randn(1,3,12),
                    partition_box=box,partition_full_latents=source,padding_mask=torch.zeros(1,1,(bottom-top)*2,12))
    finally:capture.remove();counter.remove()
    assert encodes==[1] and len(observed)==2
    torch.testing.assert_close(observed[0],full[:,:2].flatten(1,2),rtol=0,atol=0)
    torch.testing.assert_close(observed[1],full[:,2:].flatten(1,2),rtol=0,atol=0)
    assert not torch.equal(observed[0],observed[1])
