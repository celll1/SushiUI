"""Iris trunk/PiT feature fusion independent oracle and public artifact paths."""
from copy import deepcopy
from types import MethodType
import pytest
import torch
import torch.nn.functional as F
from iris_3b_initialization_test import prepared as original_prepared, cpu_threads, cpu_only
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.residual_unet import restore_topology, stream_widths
from core.rewiring.hybrid_spec import build_hybrid_spec,default_hybrid_spec,legacy_topology


def with_fusion(spec):
    return build_hybrid_spec(legacy_topology(spec),stream_widths=spec['stream_widths'],
        boundaries=[dict(item,fusion='full_rank') for item in spec['boundaries']],
        refiners=spec['refiners'],skips=spec['skips'])


def prepared_fusion(tmp_path,format='float'):
    model,cfg,native,phases,kwargs=original_prepared(tmp_path,format)
    spec=with_fusion(model._residual_unet_spec)
    restore_topology(model,None);restore_topology(model,spec)
    return model,cfg,native,phases,kwargs


def independent_oracle(model,weights):
    model.fusion_parameters=torch.nn.ParameterDict({k:torch.nn.Parameter(v.detach().clone()) for k,v in weights.items()})
    saved={}
    def pool(tokens):return F.avg_pool2d(tokens.transpose(1,2).reshape(1,-1,4,4),2).flatten(2).transpose(1,2)
    def restore(tokens,kind):
        high,low=saved[kind]
        fine=high.transpose(1,2).reshape(1,-1,4,4)
        low_in=low.transpose(1,2).reshape(1,-1,2,2)
        low_out=tokens.transpose(1,2).reshape(1,-1,2,2)
        fields=torch.cat([fine,F.interpolate(low_in,size=(4,4),mode='bilinear',align_corners=False),
            F.interpolate(low_out,size=(4,4),mode='bilinear',align_corners=False)],dim=1)
        fusion=F.conv2d(fields,model.fusion_parameters['downup_'+kind])
        update=F.interpolate(low_out-low_in,size=(4,4),mode='bilinear',align_corners=False)
        return (fine+update+fusion).flatten(2).transpose(1,2)
    def trunk(index,block):
        def forward(_,image,text,cond,rope,rope_text=None):
            if index==1:
                high=image;image=pool(image);saved['trunk']=(high,image)
            if index==3:image=restore(image,'trunk')
            grid=(2,2) if index in (1,2) else (4,4)
            return type(block).forward(block,image,text,cond,model._fetch_rope_img(grid,image.device),rope_text)
        return MethodType(forward,block)
    def pixel(index,block):
        def forward(_,pixels,cond,rope,grid):
            if index==1:
                high=pixels.reshape(1,16,-1);low=pool(high);saved['head']=(high,low)
                pixels=low.reshape(4,16,8);cond=pool(cond.reshape(1,16,-1)).reshape(4,-1)
            if index==2:pixels=restore(pixels.reshape(1,4,-1),'head').reshape(16,16,8)
            grid=(2,2) if index==1 else (4,4)
            return type(block).forward(block,pixels,cond,model._fetch_rope_pix(grid,pixels.device),grid)
        return MethodType(forward,block)
    for i,block in enumerate(model.blocks):block.forward=trunk(i,block)
    for i,block in enumerate(model.pixel_blocks):block.forward=pixel(i,block)
    return model


@pytest.mark.parametrize('mode',['none','normal','blocking','pinned'])
def test_trunk_pixel_fusion_independent_all_gradient_oracle(mode):
    from core.models.iris_3b.checkpointing import configure
    model,cfg,base=fixture();native=deepcopy(model)
    old=default_hybrid_spec(base,stream_widths(cfg.model));spec=with_fusion(old)
    restore_topology(model,spec)
    model.train();model.activation_checkpointing='none' if mode=='none' else 'full'
    configure(model,dict(cpu_offload_checkpointing=mode=='blocking',async_cpu_offload_checkpointing=mode=='pinned'))
    for module in model.rewiring_modules.features.values():module.weight.data.normal_(std=.001)
    weights={k:v.weight for k,v in model.rewiring_modules.features.items()}
    reference=independent_oracle(native,weights)
    source=torch.randn(1,3,16,16);time=torch.tensor([400.]);text=torch.randn(1,8,2,32)
    mask=torch.tensor([[1]*6+[0]*2]);x=source.clone().requires_grad_();y=source.clone().requires_grad_()
    left=reference(x,time,text,y_mask=mask).x;right=model(y,time,text,y_mask=mask).x
    torch.testing.assert_close(right,left,rtol=1e-5,atol=1e-7)
    left.square().mean().backward();right.square().mean().backward()
    torch.testing.assert_close(y.grad,x.grad,rtol=1e-4,atol=1e-7)
    actual=dict(model.named_parameters())
    for name,p in reference.named_parameters():
        if name.startswith('fusion_parameters.'):
            key=name.split('.',1)[1];q=actual['rewiring_modules.features.'+key+'.weight']
            assert q.grad is not None and q.grad.abs().sum()>0
        else:q=actual[name]
        if p.grad is None:assert q.grad is None,name
        else:torch.testing.assert_close(q.grad,p.grad,rtol=1e-4,atol=1e-7,msg=name)


@pytest.mark.parametrize('native_resume',[False,True])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True),('loha',True),('lokr',True)])
def test_fitted_feature_lora_update_resume_generation(tmp_path,monkeypatch,algorithm,decompose,native_resume):
    import iris_3b_hybrid_lora_test as cases
    monkeypatch.setattr(cases,'prepared',prepared_fusion)
    cases.test_fitted_hybrid_adapter_update_resume_and_generation(tmp_path,algorithm,decompose,native_resume)


@pytest.mark.parametrize('resume',['explicit','latest'])
def test_actual_feature_lora_optimizer_continuation(tmp_path,monkeypatch,resume):
    import iris_3b_hybrid_lora_test as cases
    monkeypatch.setattr(cases,'prepared',prepared_fusion)
    cases.test_shared_dataset_hybrid_lora_optimizer_continuation(tmp_path,monkeypatch,resume)


@pytest.mark.parametrize('format',['float','int8','int8_convrot'])
def test_actual_feature_full_training_restore_origin(tmp_path,monkeypatch,format):
    import iris_3b_initialization_test as cases
    monkeypatch.setattr(cases,'prepared',prepared_fusion)
    cases.test_initialized_full_training_and_optimizer_resume_retain_origin(tmp_path,monkeypatch,format)


def test_feature_schema_build_preview_validation_http(tmp_path):
    import asyncio,httpx
    from fastapi import FastAPI
    from api.rewiring_routes import router
    from core.models.iris_3b.loader import save_model
    from core.rewiring.hybrid_spec import hybrid_parameter_counts
    model,cfg,base=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            schema=await client.get('/api/v1/schema/dit-rewiring');assert schema.status_code==200
            assert schema.json()['hybrid_defaults']['boundary_fusion']=='none'
            inspected=await client.post('/api/v1/models/rewiring/inspect',json={'model_path':str(root)})
            assert inspected.status_code==200
            old=default_hybrid_spec(base,stream_widths(cfg.model));spec=with_fusion(old)
            assert inspected.json()['hybrid_default_spec']['stream_widths']==old['stream_widths']
            body=dict(base_spec=old,stream_widths=spec['stream_widths'],boundaries=spec['boundaries'],
                refiners=spec['refiners'],skips=spec['skips'])
            built=await client.post('/api/v1/models/rewiring/hybrid/build',json=body)
            assert built.status_code==200 and built.json()['spec']==spec
            checked=await client.post('/api/v1/models/rewiring/validate',json=dict(spec=spec,token_height=4,token_width=4))
            assert checked.status_code==200
            counts=hybrid_parameter_counts(spec)
            assert counts['added']-hybrid_parameter_counts(old)['added']==3*(64**2+128**2)
            work={row['stream']:row['elements'] for row in checked.json()['plan']['feature_fusion_workspace']}
            assert work==dict(main=6*16*64,pixel=6*16*128)
            bad=deepcopy(body);bad['boundaries'][0]['fusion']='invalid'
            assert (await client.post('/api/v1/models/rewiring/hybrid/build',json=bad)).status_code==422
    asyncio.run(check())


@pytest.mark.parametrize('sharded',[False,True])
def test_native_feature_full_artifact_exact_optimizer_continuation(tmp_path,monkeypatch,sharded):
    import iris_3b_rewiring_test as cases
    make=cases.default_hybrid_spec
    monkeypatch.setattr(cases,'default_hybrid_spec',lambda *a,**kw:with_fusion(make(*a,**kw)))
    cases.test_artifact_restore_and_optimizer_continuation(tmp_path,True,sharded)


def test_public_feature_generation_and_cancel_preserve_ownership(tmp_path,monkeypatch):
    import iris_3b_rewiring_test as cases
    make=cases.default_hybrid_spec;restore=cases.restore_topology
    monkeypatch.setattr(cases,'default_hybrid_spec',lambda *a,**kw:with_fusion(make(*a,**kw)))
    def learned(model,spec):
        restore(model,spec)
        with torch.no_grad():
            for module in model.rewiring_modules.features.values():module.weight.normal_(std=.001)
    monkeypatch.setattr(cases,'restore_topology',learned)
    cases.test_public_generation_rewired_artifact_and_cancel_preserve_ownership(tmp_path,True)



def learned_case(monkeypatch):
    import iris_3b_rewiring_test as cases
    make=cases.default_hybrid_spec;restore=cases.restore_topology
    monkeypatch.setattr(cases,'default_hybrid_spec',lambda *a,**kw:with_fusion(make(*a,**kw)))
    def learned(model,spec):
        restore(model,spec)
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            torch.manual_seed(63)
            for module in model.rewiring_modules.features.values():module.weight.normal_(std=.001)
    monkeypatch.setattr(cases,'restore_topology',learned)
    return cases


def test_nested_batched_rectangular_feature_gradient_and_cpu_skips(monkeypatch):
    learned_case(monkeypatch).test_nested_rectangular_batched_streams_checkpoint_gradient_and_cpu_skips()


@pytest.mark.parametrize('checkpoint_mode',['none','full','selective_layer'])
def test_feature_encoder_replay_text_pixel_capture_all_gradients(monkeypatch,checkpoint_mode):
    learned_case(monkeypatch).test_encoder_replay_preserves_native_text_pixel_capture_and_all_gradients(checkpoint_mode)
