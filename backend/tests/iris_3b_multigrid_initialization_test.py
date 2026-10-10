"""Iris multi-grid preparation, exact legacy lineage and transactional rollback."""
from copy import deepcopy
from dataclasses import asdict
import numpy as np
from PIL import Image
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace,ModuleType
import subprocess
import threading
import pytest
import torch
from iris_3b_initialization_job_test import native,payload,cpu_threads,cpu_only
from core.rewiring import iris_initialization as op
from core.models.iris_3b.loader import load_model
from core.rewiring.spec import digest,build_spec
from core.rewiring.hybrid_spec import legacy_topology,default_hybrid_spec
from core.models.iris_3b.residual_unet import stream_widths
from core.rewiring.fitting import InitializationCancelled


@pytest.mark.parametrize('format,fusion',[('float',False),('float',True),('bf16',False),('int8_convrot',False)])
def test_actual_all_grids_data_trajectory_cycle_and_native_restoration(tmp_path,monkeypatch,format,fusion):
    components,source,spec,items,options=native(tmp_path,format)
    yy,xx=np.indices((73,39));pixels=np.stack([(xx*7+yy*3)%256,(yy*5)%256,(xx*11)%256],axis=-1).astype(np.uint8)
    Image.fromarray(pixels).save(items[0]['image_path'])
    if fusion:
        from iris_3b_feature_fusion_test import with_fusion
        spec=with_fusion(spec)
    options['additional_resolutions']=[128]
    options['phases']=[dict(kind='data_noising',updates=3,learning_rate=.001),dict(kind='native_trajectory',updates=3,learning_rate=.001)]
    model=components['transformer'];before=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    flags=[p.requires_grad for p in model.parameters()];modes=[m.training for m in model.modules()]
    events=[];examples=[];fit=op.fit_teacher_modules
    def observed(network,phases,*args,**kwargs):
        def collect(kind,iterator):
            for example in iterator:
                examples.append((kind,example));yield example
        for phase in phases:phase.examples=collect(phase.kind,phase.examples)
        return fit(network,phases,*args,**kwargs)
    monkeypatch.setattr(op,'fit_teacher_modules',observed)
    result=op.initialize_loaded_iris(components,source,spec,items,options,events.append,lambda:False)
    assert [(kind,value.args[0].shape[-1]) for kind,value in examples]==[
        ('data_noising',64),('data_noising',128),('data_noising',64),
        ('native_trajectory',64),('native_trajectory',128),('native_trajectory',64)]
    assert [event['completed'] for event in events if event['stage']=='fitting'][-1]==6
    assert sum(event['stage']=='teacher_trajectory' for event in events)==2
    cfg=components['config'];noise_rng=torch.Generator().manual_seed(17);sigma_rng=torch.Generator().manual_seed(18)
    dtype=next(model.parameters()).dtype;count=cfg.flow.num_train_timesteps
    density_grid=1-torch.linspace(1.,.001,count,dtype=torch.float64)
    sigma_grid=cfg.flow.shift*density_grid/(1+(cfg.flow.shift-1)*density_grid)
    for _,example in examples[:3]:
        side=example.args[0].shape[-1]
        density=torch.sigmoid(torch.randn(1,generator=sigma_rng));index=(density*count).long().clamp(max=count-1)
        noise=torch.randn(1,3,side,side,dtype=dtype,generator=noise_rng)
        with Image.open(items[0]['image_path']) as image:
            width,height=image.size;crop=min(width,height);left=(width-crop)/2;top=(height-crop)/2
            resized=image.resize((side,side),Image.Resampling.LANCZOS,box=(left,top,left+crop,top+crop))
            clean=torch.from_numpy(np.array(resized,copy=True)).permute(2,0,1).unsqueeze(0).float().div(127.5).sub(1).to(dtype)
        sigma=sigma_grid.float()[index].reshape(1,1,1,1).to(dtype)
        torch.testing.assert_close(example.args[0],(1-sigma)*clean+sigma*noise,rtol=0,atol=0)
        torch.testing.assert_close(example.args[1],(sigma_grid*count).long()[index].float(),rtol=0,atol=0)
    with torch.no_grad():
        for _,example in examples[3:]:
            torch.testing.assert_close(example.target,model(*example.args,**example.kwargs).x,rtol=1e-6,atol=1e-7)
    restored,_=load_model(result['model_path'],dtype=dtype)
    if format=='float' and not fusion:
        from core.models.iris_3b.runtime import sample
        encoded=components['text_encoder'].encode([items[0]['caption']]);null=components['text_encoder'].encode([''])
        for side in (64,128):
            generated=sample(restored,cfg,encoded,null,height=side,width=side,steps=2,cfg_scale=3.,seed=71,device='cpu',sampler='euler')
            assert generated.shape==(1,3,side,side) and torch.isfinite(generated).all()
    record=result['initialization'];assert restored._hybrid_initialization==record
    assert record['recipe']['settings']['additional_resolutions']==[128]
    assert record['recipe']['settings']['resolution_sampling']=='round_robin_v1'
    fingerprints=[dict(image_sha256=sha256(Path(item['image_path']).read_bytes()).hexdigest(),
        caption_sha256=sha256(item['caption'].encode()).hexdigest(),role='fit' if i==0 else 'held_out') for i,item in enumerate(items)]
    assert record['calibration_sha256']==digest(dict(items=fingerprints,resolution=64,additional_resolutions=[128],resolution_sampling='round_robin_v1'))
    assert payload(Path(result['model_path'])).startswith(payload(source))
    for name,value in before.items():
        torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
        torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)
    assert not hasattr(model,'rewiring_modules') and all(p.grad is None for p in model.parameters())
    assert flags==[p.requires_grad for p in model.parameters()] and modes==[m.training for m in model.modules()]
    assert torch.equal(torch.get_rng_state(),rng)


def test_actual_single_grid_matches_pre_port_weights_and_record(tmp_path):
    components,source,spec,items,options=native(tmp_path)
    for phase in options["phases"]:phase.pop("skip_learning_rate_multiplier",None)
    before=deepcopy(components)
    text=subprocess.run(['git','show','cc9ac6a7:backend/core/rewiring/iris_initialization.py'],check=True,
        capture_output=True,text=True,encoding='utf-8').stdout
    legacy=ModuleType('core.rewiring.pre_multigrid');legacy.__package__='core.rewiring'
    exec(compile(text,'<pre-port Iris initializer>','exec'),legacy.__dict__)
    old=legacy.initialize_loaded_iris(before,source,spec,items,dict(options,output_name='legacy.safetensors'),lambda e:None,lambda:False)
    new=op.initialize_loaded_iris(components,source,spec,items,dict(options,output_name='current.safetensors'),lambda e:None,lambda:False)
    assert old['initialization']==new['initialization']
    left,_=load_model(old['model_path'],dtype=torch.float32);right,_=load_model(new['model_path'],dtype=torch.float32)
    for name,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[name],rtol=0,atol=0)
    assert 'additional_resolutions' not in new['initialization']['recipe']['settings']


@pytest.mark.parametrize('stage',['encoding_pixels','encoding_captions','teacher_trajectory','fitting','saving'])
def test_mixed_grid_cancellation_rolls_back(tmp_path,stage):
    components,source,spec,items,options=native(tmp_path);options['additional_resolutions']=[128]
    before=deepcopy(components['transformer'].state_dict());rng=torch.get_rng_state().clone();cancel=threading.Event()
    def progress(event):
        if event['stage']==stage:cancel.set()
    with pytest.raises(InitializationCancelled):op.initialize_loaded_iris(components,source,spec,items,options,progress,cancel.is_set)
    model=components['transformer']
    for name,value in before.items():torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
    assert not hasattr(model,'rewiring_modules') and not model.training
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not (source.parent/options['output_name']).exists() and not list(source.parent.glob('.sushi-hybrid-*.tmp'))
    assert torch.equal(torch.get_rng_state(),rng)


def test_secondary_grid_geometry_refused_before_execution(tmp_path):
    from api.hybrid_initialization_job import _checked_source
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.residual_unet import streams
    components,_,spec,items,options=native(tmp_path)
    cfg=components['config'];cfg.model.depth=10;cfg.model.patch_size=16
    components['transformer']=IrisDiT(cfg.model).eval().requires_grad_(False)
    source=Path(save_model(components['transformer'],cfg,tmp_path/'deep.safetensors'))
    regions=deepcopy(legacy_topology(spec)['regions'])
    regions[0].update(down_factor=[2,2],start_block=1,end_block=9)
    regions.append(dict(regions[0],id='nested',parent='trunk',start_block=2,end_block=8,down_factor=[2,2]))
    regions.append(dict(regions[0],id='deepest',parent='nested',start_block=3,end_block=7))
    residual=build_spec('iris_3b',streams(cfg.model),regions,asdict(cfg.model))
    requested=default_hybrid_spec(residual,stream_widths(cfg.model))
    options.update(model_path=str(source),spec=requested,resolution=128,additional_resolutions=[])
    manager=SimpleNamespace(current_model_info=dict(type='iris_3b',source=str(source)),iris_3b_components=components)
    assert _checked_source(manager,options)[0]==source
    options['additional_resolutions']=[64]
    with pytest.raises(ValueError,match='divisible'):_checked_source(manager,options)
    assert not hasattr(components['transformer'],'rewiring_modules')


@pytest.mark.parametrize('extra',[[64],[65],[True],[128,128],[128,192,256,320]])
def test_public_invalid_grid_rejected(extra):
    from api.rewiring_routes import HybridInitializationRequest
    with pytest.raises(ValueError):HybridInitializationRequest(model_path='base',output_name='out',dataset_id=1,resolution=64,additional_resolutions=extra)


@pytest.mark.parametrize('outcome',['complete','cancel'])
@pytest.mark.parametrize('official',[False,True])
def test_real_exclusive_mixed_grid_job_publishes_or_cancels(tmp_path,monkeypatch,outcome,official):
    import iris_3b_initialization_job_test as cases
    prepare=cases.native
    def mixed(*args,**kwargs):
        components,source,spec,items,options=prepare(*args,**kwargs)
        options['additional_resolutions']=[128]
        for phase in options['phases']:phase['updates']=2
        return components,source,spec,items,options
    monkeypatch.setattr(cases,'native',mixed)
    cases.test_actual_exclusive_job_publishes_or_cancels_and_restores(tmp_path,monkeypatch,outcome,official)


def test_request_schema_defaults_and_output_only_recipe_http():
    import asyncio,httpx
    from fastapi import FastAPI
    from api.rewiring_routes import router,HybridInitializationRequest
    from api.param_defaults import DIT_HYBRID_INITIALIZATION_DEFAULTS
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response=await client.get('/api/v1/schema/dit-rewiring');assert response.status_code==200
            schema=response.json();assert schema['initialization_defaults']['additional_resolutions']==DIT_HYBRID_INITIALIZATION_DEFAULTS['additional_resolutions']==[]
            assert 'iris_3b' in schema['initializer_architectures']
    asyncio.run(check())
    request=HybridInitializationRequest(model_path='base',output_name='out',dataset_id=1,resolution=128,additional_resolutions=[64])
    assert request.model_dump()['additional_resolutions']==[64]
    with pytest.raises(ValueError):HybridInitializationRequest(**dict(request.model_dump(),resolution_sampling='round_robin_v1'))


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_mixed_recipe_real_mnt_gas_updates_and_relocated_optimizer_resume(tmp_path,monkeypatch,method):
    import iris_3b_checkpoint_offload_test as cases
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    setup=cases.setup;record={};seen=[]
    def prepared(path,patch,text_mode):
        initial,data,_=setup(path,patch,text_mode)
        components,source,spec,items,options=native(path)
        options['additional_resolutions']=[128]
        for phase in options['phases']:phase['updates']=2
        result=op.initialize_loaded_iris(components,source,spec,items,options,lambda e:None,lambda:False)
        record.update(result['initialization'])
        return initial,data,Path(result['model_path'])
    monkeypatch.setattr(cases,'setup',prepared)
    cls=FullParameterTrainer if method=='full_finetune' else LoRATrainer
    cleanup=cls.cleanup
    def checked(self):
        current=getattr(getattr(self,'transformer',None),'_hybrid_initialization',None)
        if current is not None:
            assert current==record;seen.append(current)
        return cleanup(self)
    monkeypatch.setattr(cls,'cleanup',checked)
    cases.test_actual_mnt_gas_updates_and_checkpoint_resume(tmp_path,monkeypatch,method,'blocking',True)
    assert len(seen)>=3 and all(item['recipe']['settings']['additional_resolutions']==[128] for item in seen)
