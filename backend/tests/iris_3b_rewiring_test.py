"""Iris native trunk/PiT rewiring compared with explicit boundary wrappers."""
from copy import deepcopy
from dataclasses import asdict,replace
from types import MethodType
import pytest
import torch
import torch.nn.functional as F
from iris_3b_native_test import tiny_config
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import cpu_only
from core.models.iris_3b.vendor.models import IrisDiT
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.residual_unet import restore_topology,streams,stream_widths
from core.rewiring.spec import build_spec,OPERATORS
from core.rewiring.hybrid_spec import default_hybrid_spec


def fixture():
    torch.manual_seed(29)
    cfg=tiny_config();cfg.model.depth=4;cfg.model.pixel=replace(cfg.model.pixel,depth=3)
    cfg.model.adaln_zero_init=False
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    regions=[dict(id='trunk',stream='main',parent=None,start_block=1,end_block=3,down_factor=[2,2],**OPERATORS),
             dict(id='head',stream='pixel',parent=None,start_block=1,end_block=2,down_factor=[2,2],**OPERATORS)]
    spec=build_spec('iris_3b',streams(cfg.model),regions,asdict(cfg.model))
    return model,cfg,spec


def oracle(model):
    saved={}
    def pool(tokens):return F.avg_pool2d(tokens.transpose(1,2).reshape(1,-1,4,4),2).flatten(2).transpose(1,2)
    def restore(tokens,kind):
        high,low=saved[kind]
        delta=(tokens-low).transpose(1,2).reshape(1,-1,2,2)
        return high+F.interpolate(delta,size=(4,4),mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
    def trunk(index,block):
        def forward(_,image,text,cond,rope,rope_text=None):
            if index==1:
                high=image;image=pool(image);saved['trunk']=(high,image)
            if index==3:image=restore(image,'trunk')
            current_grid=(2,2) if index in (1,2) else (4,4)
            return type(block).forward(block,image,text,cond,model._fetch_rope_img(current_grid,image.device),rope_text)
        return MethodType(forward,block)
    def pixel(index,block):
        def forward(_,pixels,cond,rope,grid):
            if index==1:
                high=pixels.reshape(1,16,-1);low=pool(high);saved['pixel']=(high,low)
                pixels=low.reshape(4,16,8)
            if index==2:pixels=restore(pixels.reshape(1,4,-1),'pixel').reshape(16,16,8)
            current_grid=(2,2) if index==1 else (4,4)
            if index==1:cond=pool(cond.reshape(1,16,-1)).reshape(4,-1)
            return type(block).forward(block,pixels,cond,model._fetch_rope_pix(current_grid,pixels.device),current_grid)
        return MethodType(forward,block)
    for index,block in enumerate(model.blocks):block.forward=trunk(index,block)
    for index,block in enumerate(model.pixel_blocks):block.forward=pixel(index,block)
    return model


@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_native_boundary_oracle_output_gradients_and_captures(hybrid,checkpoint):
    model,cfg,spec=fixture();reference=oracle(deepcopy(model))
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    model.activation_checkpointing='full' if checkpoint else 'none'
    source=torch.randn(1,3,16,16);time=torch.tensor([400.]);text=torch.randn(1,8,2,32)
    mask=torch.tensor([[1]*6+[0]*2])
    x=source.clone().requires_grad_();y=source.clone().requires_grad_()
    expected=reference(x,time,text,y_mask=mask,capture=(2,4))
    actual=model(y,time,text,y_mask=mask,capture=(2,4))
    torch.testing.assert_close(actual.x,expected.x,rtol=1e-5,atol=1e-7)
    assert actual.features[2].shape==(1,16,64)
    coarse=expected.features[2].transpose(1,2).reshape(1,64,2,2)
    torch.testing.assert_close(actual.features[2],F.interpolate(coarse,size=(4,4),mode='bilinear',align_corners=False).flatten(2).transpose(1,2),rtol=0,atol=0)
    torch.testing.assert_close(actual.features[4],expected.features[4],rtol=1e-5,atol=1e-7)
    actual.x.square().mean().backward();expected.x.square().mean().backward()
    torch.testing.assert_close(y.grad,x.grad,rtol=1e-4,atol=1e-7)
    for name,parameter in reference.named_parameters():
        other=dict(model.named_parameters())[name]
        if parameter.grad is None:assert other.grad is None
        else:torch.testing.assert_close(other.grad,parameter.grad,rtol=1e-4,atol=1e-7)
    if hybrid:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.rewiring_modules.parameters())


@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('sharded',[False,True])
def test_artifact_restore_and_optimizer_continuation(tmp_path,hybrid,sharded):
    model,cfg,spec=fixture()
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    inputs=(torch.randn(1,3,16,16),torch.tensor([400.]),torch.randn(1,8,2,32))
    mask=torch.ones(1,8,dtype=torch.long)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    model(*inputs,y_mask=mask).x.square().mean().backward();optimizer.step();optimizer.zero_grad()
    expected=model(*inputs,y_mask=mask).x.detach()
    root=save_model(model,cfg,tmp_path/'model.safetensors',max_shard_bytes=200000 if sharded else None)
    loaded,_=load_model(root,dtype=torch.float32)
    assert loaded._residual_unet_spec==spec
    for name,value in model.state_dict().items():assert torch.equal(value,loaded.state_dict()[name]),name
    torch.testing.assert_close(loaded(*inputs,y_mask=mask).x,expected,rtol=1e-6,atol=1e-7)
    resumed=torch.optim.AdamW(loaded.parameters(),lr=.001);resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    for candidate,opt in ((model,optimizer),(loaded,resumed)):
        candidate(*inputs,y_mask=mask).x.square().mean().backward();opt.step()
    for original,restored in zip(model.parameters(),loaded.parameters()):
        torch.testing.assert_close(original,restored,rtol=1e-5,atol=1e-7)
    restore_topology(loaded,None)
    assert '_residual_unet_spec' not in loaded.__dict__ and 'forward' not in loaded.__dict__
    assert not hasattr(loaded,'rewiring_modules')


@pytest.mark.parametrize('method,hybrid',[('full',False),('full',True),('lora',False)])
def test_shared_trainer_configure_save_resume_sample(tmp_path,monkeypatch,method,hybrid):
    from iris_3b_full_trainer_test import setup
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    initial,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg,spec=fixture()
    root=save_model(model,cfg,tmp_path/'native.safetensors')
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    kind=FullParameterTrainer if method=='full' else LoRATrainer
    options=dict(model_path=str(root),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native')
    owner=kind(**options,train_config={'seed':17,'dit_rewiring_mode':'configure',
        'dit_rewiring_spec':spec,'gradient_checkpointing':True})
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,
            save_every_n_steps=1,sample_every_n_steps=1,
            sample_prompts=[{'positive':'red fox','negative':''}],sample_width=32,sample_height=32,
            sample_steps=2,sample_sampler='dpmpp_2m',enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
    try:
        assert owner.config['dit_rewiring_spec']==spec
        new_before={key:value.detach().clone() for key,value in owner.transformer.rewiring_modules.named_parameters()} if hybrid else {}
        run(owner,1)
        path=owner.output_dir/'run_step_000001.safetensors'
        assert path.is_file() and list(owner.output_dir.rglob('step_*_sample_*.png'))
        if hybrid:
            assert any(not torch.equal(value,new_before[key]) for key,value in owner.transformer.rewiring_modules.named_parameters())
        resumed=kind(**options,resume_from_checkpoint=str(path))
        try:
            assert resumed.transformer._residual_unet_spec==spec and resumed.config['dit_rewiring_spec']==spec
            run(resumed,2)
            assert (resumed.output_dir/'run_step_000002.safetensors').is_file()
        finally:resumed.cleanup()
        if method=='lora':
            from core.models.iris_3b.lora import generation_adapters
            inputs=(torch.randn(1,3,16,16),torch.tensor([400.]),torch.randn(1,8,2,32))
            mask=torch.ones(1,8,dtype=torch.long)
            expected=owner.transformer(*inputs,y_mask=mask).x.detach()
            base,_=load_model(root,dtype=torch.float32)
            with generation_adapters(base,[{'path':str(path)}],resolve_path=lambda value:value):
                assert base._residual_unet_spec==spec
                torch.testing.assert_close(base(*inputs,y_mask=mask).x,expected,rtol=1e-6,atol=1e-7)
            assert '_residual_unet_spec' not in base.__dict__ and 'forward' not in base.__dict__
    finally:owner.cleanup()


def test_inspection_schema_hybrid_builder_and_width_gate(tmp_path):
    from api.rewiring_routes import rewiring_schema,inspect_rewiring,RewiringInspectRequest,build_hybrid,HybridBuildRequest
    from core.models.iris_3b.residual_unet import validate_topology_identity
    model,cfg,spec=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    assert 'iris_3b' in rewiring_schema()['runtime_architectures']
    info=inspect_rewiring(RewiringInspectRequest(model_path=str(root)))
    assert info['streams']==streams(cfg.model)
    assert info['parameter_counts']['total']==sum(p.numel() for p in model.parameters())
    assert info['parameter_counts']['shared']+sum(b['count'] for b in info['parameter_counts']['blocks'])==info['parameter_counts']['total']
    assert info['pixel_alignment']==4 and info['latent_scale_factor']==4
    hybrid=info['hybrid_default_spec']
    assert hybrid['stream_widths']=={'main':64,'pixel':128}
    result=build_hybrid(HybridBuildRequest(base_spec=hybrid,stream_widths=hybrid['stream_widths'],
        boundaries=hybrid['boundaries'],refiners=hybrid['refiners'],skips=hybrid['skips']))
    assert result['spec']==hybrid
    wrong=deepcopy(hybrid);wrong['stream_widths']['pixel']=256
    from core.rewiring.hybrid_spec import build_hybrid_spec,legacy_topology
    wrong=build_hybrid_spec(legacy_topology(wrong),stream_widths=wrong['stream_widths'],
        boundaries=wrong['boundaries'],refiners=wrong['refiners'],skips=wrong['skips'])
    with pytest.raises(ValueError,match='patch ownership'):validate_topology_identity(wrong,cfg.model)


@pytest.mark.parametrize('hybrid',[False,True])
def test_public_generation_rewired_artifact_and_cancel_preserve_ownership(tmp_path,hybrid):
    from iris_3b_generation_test import manager,request
    from core.models.iris_3b.runtime import IrisCancelled
    model,cfg,spec=fixture()
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    if hybrid:
        with torch.no_grad():
            for child in model.rewiring_modules.modules():
                if isinstance(child,torch.nn.Conv2d):child.weight.normal_(std=.01)
    from core.models.iris_3b.residual_unet import generation_model_info
    info=generation_model_info(model)
    assert info['dit_rewiring_spec']==spec and info['dit_rewiring_token_stride']==4
    assert info['dit_rewiring_parameter_counts']['added']==0
    root=save_model(model,cfg,tmp_path/'rewired.safetensors')
    loaded,loaded_cfg=load_model(root,dtype=torch.float32)
    pipeline=manager()
    pipeline.iris_3b_components.update(transformer=loaded,config=loaded_cfg)
    before={name:module for name,module in loaded.named_modules()};forward=loaded.forward
    calls=[]
    image,seed,_=pipeline._generate_txt2img_iris_3b(request()|{'width':16,'height':16},
        step_callback=lambda step,total:calls.append((step,total)))
    assert image.size==(16,16) and seed==14 and calls==[(0,3),(1,3),(2,3)]
    assert loaded.forward is forward and loaded._residual_unet_spec==spec
    assert all(dict(loaded.named_modules())[name] is module for name,module in before.items())
    def cancel(step,total):pipeline.cancel_requested=True
    with pytest.raises(IrisCancelled):pipeline._generate_txt2img_iris_3b(request()|{'width':16,'height':16},step_callback=cancel)
    assert loaded.forward is forward and loaded._residual_unet_spec==spec
    assert all(dict(loaded.named_modules())[name] is module for name,module in before.items())


def test_hybrid_api_and_runtime_refuse_lora_and_resume_edits(tmp_path,monkeypatch):
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    from api.routes import TrainingRunCreateRequest
    from core.models.iris_3b.residual_unet import configure_training_topology
    initial,_,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg,spec=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    hybrid=default_hybrid_spec(spec,stream_widths(cfg.model))
    with pytest.raises(ValueError,match='full-parameter'):
        TrainingRunCreateRequest(base_model_path=str(root),training_method='lora',dit_rewiring_mode='configure',dit_rewiring_spec=hybrid)
    with pytest.raises(ValueError,match='full-parameter'):
        LoRATrainer(model_path=str(root),output_dir=str(tmp_path/'bad'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            attention_backend='native',train_config={'dit_rewiring_mode':'configure','dit_rewiring_spec':hybrid})
    restore_topology(model,spec)
    with pytest.raises(ValueError,match='Resume requires'):
        configure_training_topology(model,{'dit_rewiring_mode':'configure','dit_rewiring_spec':hybrid},resuming=True)
    assert model._residual_unet_spec==spec and not hasattr(model,'rewiring_modules')


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8'])
def test_hybrid_packed_save_reload_native_forward(tmp_path,format):
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.training_quantization import pin_dequantized
    model,cfg,spec=fixture();restore_topology(model,default_hybrid_spec(spec,stream_widths(cfg.model)))
    report=convert_model(model,format);assert report['converted']>0
    pin_dequantized(model)
    root=save_model(model,cfg,tmp_path/'packed.safetensors')
    loaded,_=load_model(root,dtype=torch.float32);pin_dequantized(loaded)
    for key,value in model.state_dict().items():assert torch.equal(value.view(torch.uint8),loaded.state_dict()[key].view(torch.uint8)),key
    inputs=(torch.randn(2,3,16,24),torch.tensor([200.,700.]),torch.randn(2,8,2,32))
    mask=torch.ones(2,8,dtype=torch.long)
    torch.testing.assert_close(loaded(*inputs,y_mask=mask).x,model(*inputs,y_mask=mask).x,rtol=1e-6,atol=1e-7)


@pytest.mark.parametrize('damage',['missing_hybrid_tensor','undeclared_hybrid_tensor','partial_metadata'])
def test_invalid_hybrid_artifact_refused_before_encoder(tmp_path,monkeypatch,damage):
    from safetensors.torch import load_file,save_file
    from safetensors import safe_open
    from core.models.iris_3b.loader import load_components
    model,cfg,spec=fixture();restore_topology(model,default_hybrid_spec(spec,stream_widths(cfg.model)))
    root=save_model(model,cfg,tmp_path/'bad.safetensors');state=load_file(str(root))
    with safe_open(str(root),framework='pt') as handle:metadata=handle.metadata()
    if damage=='missing_hybrid_tensor':del state[next(key for key in state if 'rewiring_modules.' in key)]
    elif damage=='undeclared_hybrid_tensor':state['transformer.rewiring_modules.invalid.weight']=torch.ones(1)
    else:del metadata['sushi.rewire.spec_sha256']
    save_file(state,str(root),metadata=metadata)
    def forbidden(*a,**k):raise AssertionError('encoder loaded before malformed artifact refusal')
    monkeypatch.setattr('core.models.iris_3b.loader.load_text_encoder',forbidden)
    with pytest.raises(ValueError):load_components(root,dtype=torch.float32)


def test_nested_rectangular_batched_streams_checkpoint_gradient_and_cpu_skips():
    from core.rewiring.hybrid_spec import build_hybrid_spec
    model,cfg,_=fixture();cfg.model.depth=6;cfg.model.pixel=replace(cfg.model.pixel,depth=5)
    model=IrisDiT(cfg.model);torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    regions=[dict(id=stream+'outer',stream=stream,parent=None,start_block=1,end_block=count-1,down_factor=[2,2],**OPERATORS)
             for stream,count in [('main',6),('pixel',5)]]
    regions+=[dict(id=stream+'inner',stream=stream,parent=stream+'outer',start_block=2,end_block=count-2,
                  down_factor=[2,2],**OPERATORS) for stream,count in [('main',6),('pixel',5)]]
    spec=build_spec('iris_3b',streams(cfg.model),regions,asdict(cfg.model))
    spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    for skip in spec['skips']:skip['storage']='cpu'
    spec=build_hybrid_spec(build_spec('iris_3b',streams(cfg.model),regions,asdict(cfg.model)),
        stream_widths=spec['stream_widths'],boundaries=spec['boundaries'],refiners=spec['refiners'],skips=spec['skips'])
    restore_topology(model,spec)
    with torch.no_grad():
        for child in model.rewiring_modules.modules():
            if isinstance(child,torch.nn.Conv2d):child.weight.normal_(std=.005)
    checkpointed=deepcopy(model);checkpointed.activation_checkpointing='full'
    data=torch.randn(2,3,16,32);time=torch.tensor([200.,700.]);text=torch.randn(2,8,2,32)
    mask=torch.tensor([[1]*6+[0]*2,[1]*8])
    x=data.clone().requires_grad_();y=data.clone().requires_grad_()
    actual=checkpointed(y,time,text,y_mask=mask,capture=(3,6));expected=model(x,time,text,y_mask=mask,capture=(3,6))
    torch.testing.assert_close(actual.x,expected.x,rtol=0,atol=0)
    loss_actual=actual.x.square().mean()+actual.features[3].square().mean()
    loss_expected=expected.x.square().mean()+expected.features[3].square().mean()
    loss_actual.backward();loss_expected.backward()
    torch.testing.assert_close(y.grad,x.grad,rtol=0,atol=0)
    for original,restored in zip(model.parameters(),checkpointed.parameters()):
        if original.grad is None:assert restored.grad is None
        else:torch.testing.assert_close(original.grad,restored.grad,rtol=0,atol=0)


@pytest.mark.parametrize("checkpoint_mode", ["none", "full", "selective_layer"])
def test_encoder_replay_preserves_native_text_pixel_capture_and_all_gradients(checkpoint_mode):
    from core.rewiring.hybrid_spec import build_hybrid_spec,legacy_topology
    model,cfg,base=fixture()
    spec=default_hybrid_spec(base,stream_widths(cfg.model))
    rng=torch.get_rng_state().clone()
    restore_topology(model,spec)
    assert torch.equal(torch.get_rng_state(),rng)
    with torch.no_grad():
        for child in model.rewiring_modules.modules():
            if isinstance(child,torch.nn.Conv2d):child.weight.normal_(std=.005)
    model.train();model.activation_checkpointing=checkpoint_mode
    replayed=deepcopy(model)
    replay_spec=build_hybrid_spec(legacy_topology(spec),stream_widths=spec['stream_widths'],
        boundaries=spec['boundaries'],refiners=spec['refiners'],
        skips=[dict(item,storage='recompute') for item in spec['skips']])
    restore_topology(replayed,replay_spec)
    data=torch.randn(2,3,16,24);text=torch.randn(2,8,2,32)
    mask=torch.tensor([[1]*5+[0]*3,[1]*8]);time=torch.tensor([250.,700.])
    x=data.clone().requires_grad_();y=data.clone().requires_grad_()
    condition=text.clone().requires_grad_();other=text.clone().requires_grad_()
    reference=model(x,time,condition,y_mask=mask,capture=(1,3))
    expected_rng=torch.get_rng_state().clone()
    actual=replayed(y,time,other,y_mask=mask,capture=(1,3))
    assert torch.equal(torch.get_rng_state(),expected_rng)
    torch.testing.assert_close(actual.x,reference.x,rtol=0,atol=0)
    for index in (1,3):torch.testing.assert_close(actual.features[index],reference.features[index],rtol=0,atol=0)
    (reference.x.square().mean()+reference.features[1].square().mean()+reference.features[3].square().mean()).backward()
    (actual.x.square().mean()+actual.features[1].square().mean()+actual.features[3].square().mean()).backward()
    torch.testing.assert_close(y.grad,x.grad,rtol=1e-5,atol=1e-7)
    torch.testing.assert_close(other.grad,condition.grad,rtol=1e-5,atol=1e-7)
    for (name,left),(_,right) in zip(model.named_parameters(),replayed.named_parameters()):
        assert (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(right.grad,left.grad,rtol=1e-5,atol=1e-7,msg=name)
    for name,parameter in replayed.rewiring_modules.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(),name
        assert parameter.grad.abs().sum()>0,name
