"""Native MOSS refiner prediction-boundary and strict-artifact CPU contracts."""
from copy import deepcopy
import json

import pytest
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLFlux2

from core.models.components.local_refiner import (
    MODULE_NAME, create_refiner, make_manifest, manifest_entry, metadata_for,
)
from core.models.moss_image.local_refiner import make_spec, PREFIX
from core.models.moss_image.model import MOSSImageTransformer, load_transformer
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from moss_image_native_test import CONFIG, inputs


def codec():
    return AutoencoderKLFlux2(in_channels=3,out_channels=3,
        down_block_types=('DownEncoderBlock2D',)*4,up_block_types=('UpDecoderBlock2D',)*4,
        block_out_channels=(8,)*4,decoder_block_out_channels=(8,)*4,
        layers_per_block=1,latent_channels=2,norm_num_groups=8,sample_size=32)


def attach(model, declaration):
    spec=make_spec(model.config,declaration,'image_p2_l4',width=6)
    model.add_module(MODULE_NAME,create_refiner(spec,seed=23))
    model.local_refiner_manifest=make_manifest([manifest_entry(spec,prefix=PREFIX,seed=23)])
    return model.latent_detail_refiner


def unpack(value):
    b,c,h,w=value.shape
    return value.reshape(b,c//4,2,2,h,w).permute(0,1,4,2,5,3).reshape(b,c//4,h*2,w*2)


def pack(value):
    b,c,h,w=value.shape
    return value.reshape(b,c,h//2,2,w//2,2).permute(0,1,3,5,2,4).reshape(b,c*4,h//2,w//2)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_native_zero_attach_and_current_feature_clock_oracle(dtype,checkpointing):
    torch.manual_seed(53)
    model=MOSSImageTransformer(**CONFIG).to(dtype).train()
    model.gradient_checkpointing=checkpointing
    image,time,text=inputs(batch=3);image=image.to(dtype);text=text.to(dtype)
    time=torch.tensor([0.,413.,1000.])
    mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
    baseline=model(image,time,text,mask).sample
    vae=codec();decl=read_vae_declaration(native_metadata(vae))
    rng=torch.get_rng_state().clone()
    branch=attach(model,decl)
    assert torch.equal(rng,torch.get_rng_state())
    assert branch.spec.grid.channels==2 and branch.spec.patch==(2,2)
    assert branch.spec.feature_width==CONFIG['dim']
    zero=model(image,time,text,mask).sample
    assert torch.equal(zero,baseline)
    with torch.no_grad():branch.out.weight.normal_(std=.02)
    hidden=[]
    hook=model.final_norm_video.register_forward_pre_hook(lambda module,args:hidden.append(args[0]))
    base=model._forward_base(image,time,text,mask).sample
    hook.remove()
    features=torch.cat([value.reshape(1,2,3,CONFIG['dim']) for value in hidden])
    reference=deepcopy(branch)
    expected=pack(reference.predict(unpack(image),unpack(base),features,(time/1000).reshape(3,1),
        checkpoint_blocks=checkpointing))
    actual=model(image,time,text,mask,return_dict=False)[0]
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    expected.float().square().mean().backward()
    base_grads={name:p.grad.clone() for name,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    actual.float().square().mean().backward()
    for name,p in model.named_parameters():
        if name.startswith(PREFIX):continue
        if p.grad is not None:
            torch.testing.assert_close(p.grad,base_grads[name],
                rtol=.04 if dtype==torch.bfloat16 else 1e-5,
                atol=.002 if dtype==torch.bfloat16 else 1e-7)
    for left,right in zip(branch.parameters(),reference.parameters()):
        torch.testing.assert_close(left.grad,right.grad,rtol=0,atol=0)
    assert branch.context_proj.weight.grad.abs().sum()>0
    assert any(p.grad is not None for p in model.layers[0].parameters())
    assert all(p.dtype==torch.float32 for p in branch.parameters())


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_scope_and_zero_output_then_context_gradients(mode):
    model=MOSSImageTransformer(**CONFIG).train()
    branch=attach(model,read_vae_declaration(native_metadata(codec())))
    model.local_refiner_training_mode=mode
    if mode=='base_only':branch.requires_grad_(False)
    image,time,text=inputs()
    if mode=='base_only':
        with torch.no_grad():branch.out.weight.normal_(std=.01)
    model(image,time,text).sample.square().mean().backward()
    assert any(p.grad is not None for p in model.layers.parameters())==(mode!='refiner_only')
    assert (branch.out.weight.grad is not None)==(mode!='base_only')
    if mode!='base_only':
        assert branch.out.weight.grad.abs().sum()>0
        assert torch.count_nonzero(branch.context_proj.weight.grad)==0
        with torch.no_grad():branch.out.weight.add_(-.1*branch.out.weight.grad)
        model.zero_grad(set_to_none=True)
        model(image,time,text).sample.square().mean().backward()
        assert branch.context_proj.weight.grad.abs().sum()>0


def saved(tmp_path,*,mode='joint'):
    model=MOSSImageTransformer(**CONFIG)
    vae=codec();metadata=native_metadata(vae)
    branch=attach(model,read_vae_declaration(metadata))
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    model.local_refiner_training_mode=mode
    metadata.update(metadata_for(model))
    metadata.update(model_type='moss_image',moss_image_config=json.dumps(CONFIG))
    state=dict(model.state_dict(),**{'vae.'+key:value for key,value in vae.state_dict().items()})
    path=tmp_path/'refiner.safetensors'
    save_file(state,str(path),metadata=metadata)
    return model,path,metadata,state


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_native_loader_roundtrip_and_fp32_master_weights(tmp_path,dtype):
    model,path,metadata,state=saved(tmp_path,mode='refiner_only')
    loaded=load_transformer(path,dtype=dtype)
    assert loaded.local_refiner_saved_mode=='refiner_only'
    for name,param in loaded.latent_detail_refiner.named_parameters():
        assert param.dtype==torch.float32
        assert torch.equal(param,model.latent_detail_refiner.state_dict()[name])
    model=model.to(dtype).eval();loaded.eval()
    for name,value in model.state_dict().items():
        assert torch.equal(value,loaded.state_dict()[name]),name
    image,time,text=inputs(batch=2)
    torch.testing.assert_close(model(image.to(dtype),time,text.to(dtype)).sample,
        loaded(image.to(dtype),time,text.to(dtype)).sample,
        rtol=0 if dtype==torch.bfloat16 else 1e-6,atol=0 if dtype==torch.bfloat16 else 1e-6)


@pytest.mark.parametrize('damage',['orphan','missing','dtype','codec','feature','clock','mode'])
def test_invalid_saved_contract_fails_closed(tmp_path,damage):
    model,path,metadata,state=saved(tmp_path)
    if damage=='orphan':metadata.pop('sushi.latent_refiner')
    elif damage=='missing':state.pop(PREFIX+'out.weight')
    elif damage=='dtype':state[PREFIX+'out.weight']=state[PREFIX+'out.weight'].bfloat16()
    elif damage=='mode':metadata['sushi.latent_refiner.training_mode']='unknown'
    else:
        value=json.loads(metadata['sushi.latent_refiner']);spec=value['entries'][0]['spec']
        if damage=='codec':spec['grid']['target_identity']='other-codec'
        elif damage=='feature':spec['feature_tap']='other-tap'
        else:spec['prediction']['clock']['convention']='other-clock'
        metadata['sushi.latent_refiner']=json.dumps(value)
    save_file(state,str(path),metadata=metadata)
    with pytest.raises(ValueError):load_transformer(path,dtype=torch.bfloat16)


@pytest.mark.parametrize('option',['skip','control','topology','swap'])
def test_unaccepted_execution_paths_refused(option):
    model=MOSSImageTransformer(**CONFIG)
    attach(model,read_vae_declaration(native_metadata(codec())))
    kwargs={}
    if option=='skip':kwargs['skip_layers']=[0]
    elif option=='control':kwargs['control']=object()
    elif option=='topology':model._residual_unet_spec={}
    else:model._layer_offload_conductor=object()
    with pytest.raises(ValueError,match='floating execution'):
        model(*inputs(),**kwargs)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('sharded',[False,True])
def test_production_full_writer_keeps_refiner_fp32(tmp_path,monkeypatch,dtype,sharded):
    from types import SimpleNamespace
    from core.training.adapters.moss_image_adapter import MossImageFullParameterAdapter
    from safetensors import safe_open
    model=MOSSImageTransformer(**CONFIG)
    vae=codec();branch=attach(model,read_vae_declaration(native_metadata(vae)))
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    trainer=SimpleNamespace(train_unet=True,train_text_encoder=False,config={},transformer=model,vae=vae,bundle_vae=True,output_dtype=dtype,
        moss_image_component_paths={'text_encoder':str(tmp_path),'vae':str(tmp_path)})
    if sharded:
        import core.models.common.quantized_export as export
        monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',8192)
    adapter=MossImageFullParameterAdapter(trainer)
    path=adapter.write_checkpoint(2,0,tmp_path/'full.safetensors')
    loaded=load_transformer(path,dtype=dtype)
    if sharded:
        assert str(path).endswith('.index.json')
        metadata=json.loads(path.read_text(encoding='utf-8'))['metadata']
    else:
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    assert metadata['sushi.latent_refiner']==metadata_for(model)['sushi.latent_refiner']
    for name,value in branch.state_dict().items():
        restored=loaded.latent_detail_refiner.state_dict()[name]
        assert restored.dtype==torch.float32 and torch.equal(value,restored)
    trainer.bundle_vae=False
    with pytest.raises(ValueError,match='native bundled'):
        adapter.write_checkpoint(3,0,tmp_path/'bad.safetensors')
    assert not (tmp_path/'bad.safetensors').exists()


@pytest.mark.parametrize('time',[float('nan'),-1.,1001.,[1.,2.,3.]])
def test_invalid_physical_clock_refused(time):
    model=MOSSImageTransformer(**CONFIG)
    attach(model,read_vae_declaration(native_metadata(codec())))
    image,_,text=inputs(batch=2)
    with pytest.raises((ValueError,RuntimeError)):
        model(image,time,text)


@pytest.mark.parametrize('action',['attach','inherit','off','detach'])
def test_native_training_lifecycle_preflight(tmp_path,action):
    from core.training.local_refiner import preflight_config
    _,path,_,_=saved(tmp_path)
    preflight_config(dict(latent_refiner=action,bundle_vae=True),str(path),method='full_finetune')
    with pytest.raises(ValueError):
        preflight_config(dict(latent_refiner=action,bundle_vae=True),str(path),method='lora')


@pytest.mark.parametrize('cfg',[1.,3.])
@pytest.mark.parametrize('masked',[False,True])
def test_actual_sampler_calls_branch_once_per_cfg_prediction(cfg,masked):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture()
    values=arguments(model,positive,negative)
    values.update(cfg=cfg,uncond_skip_layers=[])
    baseline=sample_latents(**values)
    branch=attach(model,read_vae_declaration(native_metadata(codec())))
    calls=[]
    hook=branch.register_forward_pre_hook(lambda module,args:calls.append(args[3].clone()))
    values['generator']=torch.Generator().manual_seed(148)
    zero=sample_latents(**values)
    assert torch.equal(zero,baseline)
    assert len(calls)==4*(2 if cfg>1 else 1)
    assert all(clock.shape==(1,1) and 0<=clock.item()<=1 for clock in calls)
    if cfg>1:
        for left,right in zip(calls[::2],calls[1::2]):assert torch.equal(left,right)
    calls.clear()
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    values['generator']=torch.Generator().manual_seed(148)
    if masked:
        source=torch.randn_like(baseline);mask=torch.zeros(1,1,2,3);mask[:,:,:,1:]=1
        values.update(source=source,mask=mask,strength=1.)
    actual=sample_latents(**values)
    hook.remove()
    assert not torch.equal(actual,baseline)
    if masked:assert torch.equal(actual[:,:,:,0],source[:,:,:,0])
    assert len(calls)==4*(2 if cfg>1 else 1)


@pytest.mark.parametrize('options',[
    dict(spectrum_enable=True,spectrum_feature_mode='output',spectrum_warmup_steps=0),
    dict(spectrum_enable=True,spectrum_feature_mode='block',spectrum_warmup_steps=0),
    dict(fbcache_enable=True,fbcache_threshold=.1),
])
def test_training_refiner_reuse_rejected_before_any_prediction(options):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture()
    branch=attach(model,read_vae_declaration(native_metadata(codec())))
    branch.train()
    values=arguments(model,positive,negative)
    values.update(uncond_skip_layers=[],cache_params=options)
    calls=[]
    hook=model.register_forward_pre_hook(lambda *args:calls.append(1))
    with pytest.raises(ValueError,match='local refiner'):
        sample_latents(**values)
    hook.remove()
    assert not calls



def test_codec_identity_survives_real_bundle_reload_and_reexport(tmp_path):
    from core.models.moss_image.codec_artifact import load_native_bundle
    from core.models.moss_image.local_refiner import validate_export
    model,path,metadata,_=saved(tmp_path)
    restored,_=load_native_bundle(path,read_vae_declaration(metadata))
    refreshed=native_metadata(restored)
    validate_export(model,refreshed)



def test_real_convrot_subclass_execution_refused_before_gpu_work(tmp_path):
    from moss_image_adapter_test import base
    model=base(tmp_path,True)
    attach(model,read_vae_declaration(native_metadata(codec())))
    image,time,_=inputs()
    text=torch.randn(1,5,model.config.text_dim)
    with pytest.raises(ValueError,match='floating execution'):
        model(image,time,text)


@pytest.mark.parametrize('cfg,skips,slg',[(3.,[1],[]),(3.,[1],[0]),(1.,[],[0])])
def test_actual_eval_sampler_skip_guidance_uses_current_branch_features(cfg,skips,slg):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,positive,negative=fixture()
    values=arguments(model,positive,negative)
    values.update(cfg=cfg,uncond_skip_layers=skips,slg_layers=slg,slg_scale=2. if slg else 0.)
    baseline=sample_latents(**values)
    branch=attach(model,read_vae_declaration(native_metadata(codec())))
    calls=[]
    hook=branch.register_forward_pre_hook(lambda *args:calls.append(1))
    values.update(generator=torch.Generator().manual_seed(148),receipt={})
    zero=sample_latents(**values)
    assert torch.equal(zero,baseline)
    assert len(calls)==values['receipt']['model_evaluations']
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    calls.clear();values['generator']=torch.Generator().manual_seed(148)
    changed=sample_latents(**values)
    assert not torch.equal(changed,baseline)
    assert len(calls)==values['receipt']['model_evaluations']
    hook.remove()
