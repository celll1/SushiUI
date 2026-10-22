"""MOSS learned hybrid branches retain native and parent-grid execution."""
import json
from pathlib import Path
from dataclasses import replace
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
from core.rewiring.hybrid_spec import default_hybrid_spec,build_hybrid_spec
from moss_image_native_test import CONFIG
from moss_image_parent_grid_test import parent_spec


def graph(model,parent,storage='gpu'):
    if parent:base=parent_spec(model)
    else:
        from core.rewiring.spec import build_spec,OPERATORS
        base=build_spec('moss_image',[dict(name='main',block_count=len(model.layers))],
            [dict(id='middle',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS)],native_config(model))
    preset=default_hybrid_spec(base,{'main':model.config.dim})
    return build_hybrid_spec(base,stream_widths=preset['stream_widths'],boundaries=[dict(item,fusion='full_rank') for item in preset['boundaries']],
        refiners=preset['refiners'],skips=[dict(item,storage=storage) for item in preset['skips']])


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('storage',['gpu','cpu','recompute'])
def test_hybrid_preserves_baseline_then_trains_every_added_parameter(dtype,parent,checkpoint,storage,device='cpu'):
    from core.rewiring.hybrid_spec import legacy_topology
    torch.manual_seed(99)
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(device=device,dtype=dtype).eval()
    spec=graph(model,parent,storage)
    restore_topology(model,legacy_topology(spec))
    if parent:
        with torch.no_grad():
            model.parent_token_io.features.fine_input.weight.normal_(std=.01)
            model.parent_token_io.features.phase.normal_(std=.01)
    x=torch.randn(2,8,4,6,device=device,dtype=dtype);text=torch.randn(2,5,16,device=device,dtype=dtype)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],device=device,dtype=torch.bool);time=torch.tensor([200.,700.],device=device)
    with torch.no_grad():expected=model(x,time,text,mask).sample
    identities={name:id(value) for name,value in model.named_parameters()}
    rng=torch.get_rng_state()
    restore_topology(model,spec)
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(id(dict(model.named_parameters())[name])==identity for name,identity in identities.items())
    with torch.no_grad():torch.testing.assert_close(model(x,time,text,mask).sample,expected,atol=0,rtol=0)
    model.train()
    if checkpoint:model.enable_gradient_checkpointing()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True);model(x,time,text,mask).sample.float().square().mean().backward();optimizer.step()
    for name,value in model.rewiring_modules.named_parameters():
        assert value.grad is not None and torch.isfinite(value.grad).all() and torch.count_nonzero(value.grad),name
        assert value in optimizer.state,name


@pytest.mark.parametrize('method',['lora','full'])
def test_shared_hybrid_training_preview_save_reload_resume(tmp_path,monkeypatch,method,algorithm="lora",decompose=False):
    import moss_image_training_public_test as shared
    original=shared.topology
    monkeypatch.setattr(shared,'topology',lambda model:default_hybrid_spec(original(model),{'main':model.config.dim}))
    shared.test_shared_unet_updates_samples_and_reload(tmp_path,method,algorithm=algorithm,decompose=decompose)


def equip(tmp_path,parent):
    from moss_image_training_public_test import package
    model=package(tmp_path);restore_topology(model,graph(model,parent))
    save_file({key:value.detach().cpu().contiguous() for key,value in model.state_dict().items()},
        str(tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    return model._residual_unet_spec


def test_parent_hybrid_lora_updates_preview_generation_and_resume(tmp_path,monkeypatch):
    import moss_image_parent_lora_test as shared
    monkeypatch.setattr(shared,'equip_unet',lambda root,**kwargs:equip(root,True))
    load_session=shared.load_session
    def structural_session(session,configs,*args):
        if configs[0]['strength']==0:
            with pytest.raises(ValueError,match='strength one'):load_session(session,configs,*args)
        else:load_session(session,configs,*args)
    monkeypatch.setattr(shared,'load_session',structural_session)
    shared.test_parent_lora_updates_previews_generation_and_base_identity(tmp_path,True)


@pytest.mark.parametrize('parent',[False,True])
def test_inherited_hybrid_control_training_and_continuation(tmp_path,monkeypatch,parent):
    import moss_image_control_training_test as shared
    monkeypatch.setattr(shared,'equip_unet',lambda root,**kwargs:equip(root,parent))
    shared.test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,1,1,4,1,unet=True,parent=parent)


def test_parent_hybrid_strict_full_artifact_and_inspection(tmp_path):
    from core.rewiring.inspect import inspect_model
    equip(tmp_path,True)
    loaded=load_transformer(tmp_path/'base',dtype=torch.float32)
    assert loaded._residual_unet_spec['method']=='hybrid_unet_ssdit'
    info=inspect_model(str(tmp_path/'base'))
    assert info['hybrid_default_spec']['parent_grid']==loaded._residual_unet_spec['parent_grid']
    source=tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'
    from safetensors.torch import load_file
    values=load_file(str(source));values.pop(next(key for key in values if key.startswith('rewiring_modules.')))
    save_file(values,str(source),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(loaded)),**model_topology_metadata(loaded)))
    with pytest.raises(RuntimeError,match='Missing key'):load_transformer(tmp_path/'base',dtype=torch.float32)


@pytest.mark.parametrize('packed',[False,True])
def test_parent_hybrid_full_training_export_and_resume(tmp_path,monkeypatch,packed):
    import moss_image_parent_grid_test as shared
    monkeypatch.setattr(shared,'parent_spec',lambda model:graph(model,True))
    shared.test_parent_full_shared_training_export_and_resume(tmp_path,packed)


def test_hybrid_public_build_api_and_preflight_boundaries():
    import asyncio,httpx
    from fastapi import FastAPI
    from api.rewiring_routes import router
    from core.rewiring.hybrid_spec import legacy_topology
    from core.models.moss_image.training_options import preflight_training
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4));spec=graph(model,True)
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            result=await client.post('/api/v1/models/rewiring/hybrid/build',json=dict(base_spec=legacy_topology(spec),
                stream_widths={'main':model.config.dim},boundaries=[],refiners=[],skips=[],use_default_modules=True))
            assert result.status_code==200,result.text
            assert result.json()['spec']['parent_grid']==spec['parent_grid']
            import yaml
            declared=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['DiTRewiringSpec']
            hybrid=next(item for item in declared['oneOf'] if item.get('properties',{}).get('method',{}).get('enum')==['hybrid_unet_ssdit'])
            assert result.json()['spec']['architecture'] in hybrid['properties']['architecture']['enum']
            parent_rule=declared['allOf'][0]['anyOf'][1]['allOf']
            assert result.json()['spec']['method'] in parent_rule[-1]['properties']['method']['enum']
            assert hybrid.get('not')!={'required':['token_lift']}
            lift_rule=declared['allOf'][3]['anyOf'][1]['properties']
            assert 'hybrid_unet_ssdit' in lift_rule['method']['enum']
    asyncio.run(request())
    with pytest.raises(ValueError):preflight_training(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,
        weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False),method='relora')
    preflight_training(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec,
        blocks_to_swap=1,optimizer='adafactor',gradient_checkpointing=True,gradient_accumulation_steps=1),method='full')
    with pytest.raises(ValueError,match='compressed hybrid skips'):
        preflight_training(dict(dit_rewiring_mode='configure',dit_rewiring_spec=graph(model,True,'recompute'),
            blocks_to_swap=1,optimizer='adafactor',gradient_checkpointing=True,gradient_accumulation_steps=1),method='full')
