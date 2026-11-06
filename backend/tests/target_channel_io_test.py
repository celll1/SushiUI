"""Folding keeps spatial halos, flow means and native codec coordinates."""
from copy import deepcopy
import weakref

import pytest
import torch

from core.models.components.target_channel_io import TargetChannelIO, POLICY
from core.models.anima.target_channel_io import fuse, AnimaTargetChannelIO
from core.models.components.spatial_swap import install
from core.models.components.latent_io import resize_latent_io
from core.models.components.wiring import ANIMA_LATENT_IO
from core.models.components.vae_alignment import SpatialLatentBridge
from backend.tests.latent_adapter_contract_test import declaration


def make_model(old, new, gaussian=False):
    from core.models.anima.anima_models import Anima
    model = Anima(max_img_h=64, max_img_w=64, max_frames=8, in_channels=old, out_channels=old,
        model_channels=64, num_blocks=3, num_heads=4, crossattn_emb_channels=32,
        adaln_lora_dim=16, use_llm_adapter=False)
    record = declaration(old, new)
    if new > old:
        record['passthrough'] = 'full'
    if gaussian:
        from core.models.components.gaussian_alignment import POLICY as NOISE
        from core.models.components.latent_adapter import NOISE_ESTIMATE, NOISE_OUTPUT_ESTIMATE
        record.update(version=2, noise_policy=NOISE, noise_estimate=NOISE_ESTIMATE, noise_output=NOISE_OUTPUT_ESTIMATE)
    width = old+new if new > old else old
    resize_latent_io(model, ANIMA_LATENT_IO, width)
    install(model, record)
    incoming, outgoing = SpatialLatentBridge(new, old), SpatialLatentBridge(old, new)
    for bridge in (incoming, outgoing):
        bridge.initialize(torch.randn(bridge.source_channels*9, bridge.target_channels)*.08,
                          torch.randn(bridge.target_channels)*.2)
    model.vae_latent_bridge.initialize_from_pair(incoming, outgoing)
    if gaussian:
        model.vae_latent_bridge.noise_prior.capture([torch.randn(1,new,16,16) for _ in range(3)])
    # Exercise trained extra channels, not only zero-padded base projections.
    with torch.no_grad():
        model.x_embedder.proj[1].weight.normal_(0, .03)
        model.final_layer.linear.weight.normal_(0, .03)
    return model.eval(), incoming, outgoing


def test_output_noise_removal_preserves_zero_R_forward_and_survives_real_load(tmp_path):
    import json
    from safetensors.torch import save_file
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config
    from core.models.components.spatial_swap import artifact_metadata
    model,_,_ = make_model(3,7,True)
    fuse(model,model.vae_latent_bridge)
    pair = model.vae_latent_bridge
    with pytest.raises(ValueError,match='must be zero'):
        pair.remove_output_noise()
    with torch.no_grad():pair.output_noise.zero_()
    pair.output_noise.requires_grad_(False)
    x,t,c,mask = torch.randn(1,7,1,8,12),torch.tensor([.25]),torch.randn(1,5,32),torch.zeros(1,1,8,12)
    with torch.no_grad():expected=model(x,t,c,padding_mask=mask)
    pair.remove_output_noise()
    assert not hasattr(pair,'output_noise') and pair.declaration['output_noise_disabled']
    assert hasattr(pair,'input_noise') and hasattr(pair,'input_halo')
    with torch.no_grad():assert torch.equal(model(x,t,c,padding_mask=mask),expected)
    md = dict(artifact_metadata(model),transformer_config=json.dumps(native_config(model)))
    sd = {'net.'+name:value.contiguous() for name,value in model.state_dict().items()}
    path = tmp_path/'without_output_R.safetensors'
    save_file(sd,str(path),metadata=md)
    restored = load_anima_dit(str(path),dtype=torch.float32,latent_channels=7)
    assert not hasattr(restored.vae_latent_bridge,'output_noise')
    with torch.no_grad():assert torch.equal(restored(x,t,c,padding_mask=mask),expected)
    sd['net.vae_latent_bridge.output_noise']=torch.zeros(7,7,3,3)
    save_file(sd,str(path),metadata=md)
    with pytest.raises(ValueError,match='Codec-bound'):
        load_anima_dit(str(path),dtype=torch.float32,latent_channels=7)


@pytest.mark.parametrize('channel,flag',[(None,True),(POLICY,False),(POLICY,'true')])
def test_output_noise_removal_declaration_is_explicit_and_target_only(channel,flag):
    from core.models.components.latent_adapter import validate_declaration
    model,_,_=make_model(3,7,True)
    value=dict(model.vae_latent_bridge.declaration,output_noise_disabled=flag)
    if channel is not None:
        value['channel_io']=channel
        value.pop('passthrough')
    with pytest.raises(ValueError,match='Disabled output noise'):
        validate_declaration(value)


def test_spatial_R_fit_scatter_matches_phase_neighbor_features():
    from examples.anima_output_R_spatial_fit import spatial_features,scatter_coefficient,predict
    hidden=torch.randn(2,1,3,5,8)
    center=torch.zeros(12,8);halo=torch.zeros(8,12,8)
    expected=torch.empty(2,3,6,10)
    for y in range(2):
        for x in range(2):
            coefficient=torch.randn(3,32)
            scatter_coefficient(center,halo,(y,x),coefficient)
            values=spatial_features(hidden,(y,x))@coefficient.T
            expected[:,:,y::2,x::2]=values.reshape(2,3,5,3).permute(0,3,1,2)
    torch.testing.assert_close(predict(hidden,center,halo),expected,atol=3e-6,rtol=3e-6)


def test_removed_output_R_uses_native_geometry_in_partitioned_generation():
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model,_,_=make_model(3,7,True)
    fuse(model,model.vae_latent_bridge)
    with torch.no_grad():model.vae_latent_bridge.output_noise.zero_()
    model.vae_latent_bridge.output_noise.requires_grad_(False)
    model.vae_latent_bridge.remove_output_noise()
    context=dict(prompt_embeds=torch.randn(1,5,32),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    options=dict(anima_partition=dict(mode='manual',halo_tokens=2,
        layout=dict(axis='x',ratio=.5,first=None,second=None)))
    with torch.no_grad():
        result=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context,context,128,192,2,3.,
            torch.Generator().manual_seed(7),'cpu',torch.float32,spectrum_params=options)
    assert result.shape==(1,7,1,8,12) and torch.isfinite(result).all()
    assert options['anima_partition_actual']['regions']


@pytest.mark.parametrize('old,new,gaussian', [(3,7,False),(7,3,False),(4,4,False),(3,7,True)])
def test_full_forward_boundaries_and_native_channels(old,new,gaussian):
    torch.manual_seed(72)
    model, _, _ = make_model(old,new,gaussian)
    converted = deepcopy(model)
    fuse(converted, converted.vae_latent_bridge)
    assert converted.in_channels == converted.out_channels == new
    assert converted.x_embedder.proj[1].in_features == (new+1)*4
    assert converted.final_layer.linear.out_features == new*4
    assert not hasattr(converted.vae_latent_bridge, 'input')
    x = torch.randn(2,new,1,8,12)
    context = torch.randn(2,5,32)
    mask = torch.randint(0,2,(2,1,8,12)).float()
    for sigma in (torch.tensor([0.,1.]),torch.tensor([.125,.75])):
        with torch.no_grad():
            expected = model(x,sigma,context,padding_mask=mask)
            actual = converted(x,sigma,context,padding_mask=mask)
        torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
    converted.train()
    converted(x,sigma,context,padding_mask=mask).square().mean().backward()
    for p in (converted.x_embedder.proj[1].weight,converted.final_layer.linear.weight,
              converted.vae_latent_bridge.input_halo,converted.vae_latent_bridge.output_halo):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0


def test_preallocated_calibration_preserves_optimizer_parameter_identity():
    torch.manual_seed(91)
    source, incoming, outgoing = make_model(3,7,False)
    # A fresh swap has no learned target-side IO yet.
    e = source.x_embedder.proj[1].weight.detach().reshape(64,11,4)
    l = source.final_layer.linear.weight.detach().reshape(4,10,64)
    original_e = torch.cat((e[:,:3], e[:,-1:]),1).flatten(1).clone()
    original_l = l[:,:3].reshape(12,64).clone()
    with torch.no_grad():
        source.x_embedder.proj[1].weight.zero_()
        source.x_embedder.proj[1].weight[:,:12].copy_(original_e[:,:12])
        source.x_embedder.proj[1].weight[:,-4:].copy_(original_e[:,-4:])
        source.final_layer.linear.weight.copy_(torch.cat((l[:,:3],torch.zeros_like(l[:,3:])),1).flatten(0,1))
    target = deepcopy(source)
    record = dict(source.vae_latent_bridge.declaration,channel_io=POLICY)
    record.pop('passthrough')
    resize_latent_io(target, ANIMA_LATENT_IO, 7)
    target.vae_latent_bridge = AnimaTargetChannelIO(record,64)
    target.vae_latent_bridge._source_weights = (original_e, original_l)
    target.vae_latent_bridge._model_ref = weakref.ref(target)
    before = {id(p) for p in target.parameters()}
    target.vae_latent_bridge.initialize_from_pair(incoming,outgoing)
    assert before == {id(p) for p in target.parameters()}
    assert target.vae_latent_bridge.ready
    x=torch.randn(1,7,1,8,12);sigma=torch.tensor([.3]);context=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    with torch.no_grad():
        torch.testing.assert_close(target(x,sigma,context,padding_mask=mask),source(x,sigma,context,padding_mask=mask),atol=2e-5,rtol=2e-5)


def test_checkpoint_identity_and_reload():
    model,_,_=make_model(3,7,True)
    fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge
    restored=TargetChannelIO(pair.declaration,64)
    restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready
    changed=TargetChannelIO(dict(pair.declaration,source='registry:other'),64)
    with pytest.raises(ValueError,match='identity'):
        changed.load_state_dict(pair.state_dict(),strict=True)


def test_unsafe_noise_contract_cannot_be_folded_or_restored():
    model,_,_=make_model(3,7,True)
    model.vae_latent_bridge.declaration.pop('noise_output')
    with pytest.raises(ValueError,match='estimated input and output noise'):
        fuse(model,model.vae_latent_bridge)
    record=dict(model.vae_latent_bridge.declaration,channel_io=POLICY)
    record.pop('passthrough')
    with pytest.raises(ValueError,match='estimated input and output noise'):
        TargetChannelIO(record,64)


@pytest.mark.parametrize('lift',[False,True])
def test_unet_and_parent_lift_preserve_outputs(lift):
    from core.models.anima.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec,OPERATORS
    model,_,_=make_model(3,7,True)
    operators=dict(OPERATORS,up='nearest',position_policy='parent_average') if lift else OPERATORS
    spec=build_spec('anima',[dict(name='main',block_count=3)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=2,down_factor=[2,2],**operators)],
        native_config(model),token_lift='anima_parent_2x2_v1' if lift else None)
    restore_topology(model,spec)
    target=deepcopy(model);fuse(target,target.vae_latent_bridge)
    x=torch.randn(1,7,1,8,12);sigma=torch.tensor([.3]);context=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    with torch.no_grad():
        torch.testing.assert_close(target(x,sigma,context,padding_mask=mask),model(x,sigma,context,padding_mask=mask),atol=3e-5,rtol=3e-5)


@pytest.mark.parametrize('factor',[2,3])
def test_common_parent_spatial_heads_share_the_native_phase_readout(factor):
    from core.models.anima.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    from core.models.components.target_channel_io import shifted
    from core.rewiring.parent_grid import _calls
    model,_,_=make_model(3,7,True)
    fuse(model,model.vae_latent_bridge)
    restore_topology(model,build_spec('anima',[dict(name='main',block_count=3)],[],native_config(model),
        parent_grid=ParentGrid(16,16*factor).declaration()))
    with torch.no_grad():
        model.parent_token_io.features.fine_input.weight.normal_(0,.1)
        model.parent_token_io.features.phase.normal_(0,.1)
        pair=model.vae_latent_bridge
        pair.output_halo.zero_();pair.output_halo[0].copy_(model.final_layer.linear.weight)
        pair.output_bias.zero_();pair.output_noise.zero_()
    captured=[]
    handle=model.final_layer.linear.register_forward_hook(lambda m,a,o:captured.append(o.detach().clone()))
    x=torch.randn(1,7,1,8,12);sigma=torch.tensor([.3]);context=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    try:
        actual=model(x,sigma,context,padding_mask=mask)
    finally:
        handle.remove()
    center=model.unpatchify(captured[0])
    expected=center+shifted(center[:,:,0],-1,-1)[:,:,None]
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    actual.square().mean().backward()
    assert model.vae_latent_bridge.output_halo.grad.abs().sum()>0
    assert _calls.get()==()


def test_saved_common_parent_conversion_refuses_before_mutation():
    from core.models.anima.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    model,_,_=make_model(3,7,True)
    restore_topology(model,build_spec('anima',[dict(name='main',block_count=3)],[],native_config(model),
        parent_grid=ParentGrid(16,32).declaration()))
    before={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(ValueError,match='saved common parent IO'):
        fuse(model,model.vae_latent_bridge)
    for key,value in model.state_dict().items():assert torch.equal(value,before[key]),key


@pytest.mark.parametrize('position', [False, True])
def test_folded_global_adapter_and_saved_model(tmp_path, position):
    import json
    from safetensors.torch import save_file
    from core.models.anima.partition_global import AnimaPartitionGlobalAdapter,metadata
    from core.models.anima.residual_unet import native_config
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.components.spatial_swap import artifact_metadata
    from core.training.partition import PartitionBox
    model,_,_=make_model(3,7,True)
    model.anima_partition_global_adapter=AnimaPartitionGlobalAdapter(10,64,rank=4,summary_tokens=2)
    with torch.no_grad():model.anima_partition_global_adapter.out.weight.normal_(0,.02)
    if position:
        model.anima_partition_global_adapter.enable_position()
        with torch.no_grad():model.anima_partition_global_adapter.position.weight.normal_(0,.02)
    target=deepcopy(model);fuse(target,target.vae_latent_bridge)
    x=torch.randn(1,7,1,8,12);sigma=torch.tensor([.3]);context=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    box=PartitionBox(0,0,4,6)
    def call(m):return m(x,sigma,context,padding_mask=mask,partition_box=box,partition_full_latents=x)
    with torch.no_grad():torch.testing.assert_close(call(target),call(model),atol=3e-5,rtol=3e-5)
    path=tmp_path/'target.safetensors'
    md=dict(artifact_metadata(target),**metadata(target),transformer_config=json.dumps(native_config(target)))
    save_file({'net.'+k:v.detach().contiguous() for k,v in target.state_dict().items()},str(path),metadata=md)
    restored=load_anima_dit(str(path),dtype=torch.float32)
    assert restored.in_channels==7 and restored.vae_latent_bridge.ready
    for key,value in target.state_dict().items():
        assert torch.equal(restored.state_dict()[key],value),key
    with torch.no_grad():torch.testing.assert_close(call(restored),call(target),atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('state_dtype',[torch.float32,torch.bfloat16])
def test_mixed_precision_keeps_native_output_and_noise_definition(state_dtype):
    model,_,_=make_model(3,7,True)
    target=deepcopy(model);fuse(target,target.vae_latent_bridge)
    x=torch.randn(1,7,1,8,12).to(state_dtype)
    sigma=torch.tensor([.25],dtype=state_dtype);context=torch.randn(1,5,32);mask=torch.zeros(1,1,8,12)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        expected=model(x,sigma,context,padding_mask=mask)
        actual=target(x,sigma,context,padding_mask=mask)
    assert actual.dtype==expected.dtype==torch.float32
    torch.testing.assert_close(actual,expected,atol=.05,rtol=.05)
    noise=target.vae_latent_bridge.output_noise.detach().clone()
    target.bfloat16()
    assert target.vae_latent_bridge.input_noise.dtype==target.vae_latent_bridge.output_noise.dtype==torch.float32
    assert torch.equal(noise,target.vae_latent_bridge.output_noise)


@pytest.mark.parametrize('policy,expected',[('auto',7),('target',7),('legacy',10)])
@pytest.mark.parametrize('source_scale',[4,8])
def test_fresh_common_initialization_and_dataset_calibration(tmp_path,policy,expected,source_scale,monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace
    from PIL import Image
    import numpy as np
    from core.models.components.latent_adapter import _Config
    from core.models.anima.vae_alignment import initialize_swap,calibrate
    from core.training.arch.anima import AnimaArchHandler
    from core.models.anima.anima_models import Anima
    from core.training.components.wiring import ANIMA_WIRING

    class Codec(torch.nn.Module):
        def __init__(self,channels,scale):
            super().__init__();self.proj=torch.nn.Conv2d(3,channels,1);self.scale=scale
            self.config=_Config(in_channels=3,latent_channels=channels,scaling_factor=1.,shift_factor=0.)
        def encode(self,value):
            z=self.proj(torch.nn.functional.avg_pool2d(value,self.scale))
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:z,sample=lambda **kw:z))
        def decode(self,value,return_dict=True):
            pixels=torch.nn.functional.interpolate(value[:,:3],scale_factor=self.scale)
            return SimpleNamespace(sample=pixels) if return_dict else (pixels,)
    target_codec=Codec(7,16)
    @dataclass
    class Resolved:
        latent_channels:int=7
        scale_factor:int=16
        ndim:int=4
        norm:str='identity'
        norm_pack:int=1
        source:str='registry:synthetic'
        latent_hash:str='a'*64
        state_dict:object=None
        @property
        def config(self):return target_codec.config
        def load_module(self,**kw):return deepcopy(target_codec)
    model=Anima(max_img_h=64,max_img_w=64,max_frames=1,in_channels=3,out_channels=3,
        model_channels=64,num_blocks=3,num_heads=4,crossattn_emb_channels=32,use_llm_adapter=False)
    trainer=SimpleNamespace(transformer=model,vae=Codec(3,source_scale),device='cpu',vae_dtype=torch.float32,
        weight_dtype=torch.float32,training_dtype=torch.float32,text_encoder=None,optimizer=None,
        config=dict(vae_swap_channel_policy=policy,vae_swap_token_policy='preserve_nd' if source_scale==4 else 'target_native',
                    vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128),
        wiring=ANIMA_WIRING.replace(latent_channels=3,latent_ndim=4,vae_scale_factor=source_scale,vae_norm='identity',vae_norm_pack=1))
    trainer._check_stop_requested=lambda:None
    trainer._main_model_module=lambda:model
    trainer.move_main_model_to_cpu=lambda:model.cpu()
    trainer.move_main_model_to_gpu=lambda:model.cpu()
    trainer.move_vae_to_cpu=lambda:trainer.vae.cpu()
    handler=AnimaArchHandler()
    if policy == 'legacy':
        with pytest.raises(ValueError, match='restore-only'):
            initialize_swap(trainer,Resolved(),handler=handler)
        return
    initialize_swap(trainer,Resolved(),handler=handler)
    assert model.in_channels==expected
    if source_scale==4:
        assert hasattr(model,'parent_token_io')
        assert model.parent_token_io.features.fine_input.in_features==expected
    before={id(p) for p in model.parameters()}
    trainer.optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    trainer.use_ema=True
    trainer._ema_step_counter=0
    trainer._ema_param_order=list(model.named_parameters())
    trainer.ema_shadow={name:p.detach().clone() for name,p in trainer._ema_param_order}
    items=[]
    for i in range(2):
        path=tmp_path/f'{i}.png'
        Image.fromarray(np.random.default_rng(i).integers(0,256,(128,128,3),dtype=np.uint8)).save(path)
        items.append(dict(image_path=str(path),raw_caption=f'calibration image {i}'))
    from core.training.ops import anima_ops
    prompts=[]
    def encode(trainer,prompt):
        prompts.append(prompt)
        return dict(prompt_embeds=torch.zeros(3,32), source_mask=torch.ones(3,dtype=torch.bool),
            t5_input_ids=torch.zeros(3,dtype=torch.long), t5_attn_mask=torch.ones(3,dtype=torch.bool))
    monkeypatch.setattr(anima_ops, 'encode_prompt', encode)
    calibrate(trainer,[SimpleNamespace(items=items)])
    assert prompts==['calibration image 0','calibration image 1']
    assert model.vae_latent_bridge.ready
    assert before=={id(p) for p in model.parameters()}
    for name,p in trainer._ema_param_order:
        assert torch.equal(trainer.ema_shadow[name],p),name
    assert not hasattr(trainer,'_anima_vae_calibration_source')
    x=torch.randn(1,7,1,8,8);mask=torch.zeros(1,1,8,8);text=torch.randn(1,5,32)
    loss=model(x,torch.tensor([.25]),text,padding_mask=mask).square().mean()
    loss.backward();trainer.optimizer.step()
    assert torch.isfinite(loss)
