"""Exercise new-swap defaults through calibration, training and real readers."""
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_anima_default_native_grid_calibration_full_export_and_prediction(dtype,tmp_path):
    from diffusers import AutoencoderKL
    from core.models.anima.anima_models import Anima
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config,restore_topology,model_topology_metadata
    from core.models.common.vae_source import resolve_vae_source,load_declared_latent_io
    from core.models.components.spatial_swap import restored_image_codec
    from core.models.components.wiring import ANIMA_WIRING
    from core.training.arch.anima import AnimaArchHandler
    from core.training.vae_swap import apply_latent_space
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.rewiring.spec import build_spec,OPERATORS
    from ltx2_vae_training_test import images
    def codec(channels,depth):
        return AutoencoderKL(latent_channels=channels,block_out_channels=(4,)*depth,
            down_block_types=('DownEncoderBlock2D',)*depth,up_block_types=('UpDecoderBlock2D',)*depth,
            norm_num_groups=1,layers_per_block=1,scaling_factor=.7,shift_factor=.2)
    target=codec(16,5)
    target.save_pretrained(tmp_path/'codec')
    resolved=resolve_vae_source('file:'+str(tmp_path/'codec'),arch='anima',download=False)
    model=Anima(max_img_h=64,max_img_w=64,max_frames=1,in_channels=4,out_channels=4,
        model_channels=24,num_blocks=6,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,
        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0,.03)
    trainer=SimpleNamespace(transformer=model,vae=codec(4,4),device='cpu',weight_dtype=torch.float32,
        vae_dtype=torch.float32,training_dtype=dtype,is_anima=True,model_path='synthetic',
        config=dict(training_method='full_finetune',vae_swap_source=resolved.source,
                    vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128),
        wiring=ANIMA_WIRING.replace(latent_channels=4,latent_ndim=4,vae_norm='shift_scale'),
        text_encoder=None,text_encoder_2=None,train_unet=True,train_text_encoder=False,
        bundle_vae=True,unet_lr=None,learning_rate=1e-4,optimizer=None,_check_stop_requested=lambda:None,
        log_prefix='[ND test]')
    trainer.arch=AnimaArchHandler(trainer)
    trainer._main_model_module=lambda:model
    trainer.move_main_model_to_cpu=lambda:model.to('cpu')
    trainer.move_main_model_to_gpu=lambda:model.to('cpu')
    trainer.move_vae_to_cpu=lambda:trainer.vae.to('cpu')
    apply_latent_space(trainer,None)
    pair=model.vae_latent_bridge
    assert pair.declaration['version']==2
    assert pair.declaration['token_policy']=='target_native'
    assert trainer.wiring.vae_scale_factor==16 and trainer.wiring.latent_channels==16
    assert model.model_channels==24
    assert pair.declaration['channel_io']=='target_channels_v1'
    assert model.in_channels==model.out_channels==16
    assert not hasattr(pair,'input')
    assert hasattr(pair,'noise_prior')
    assert model._residual_unet_spec['token_lift']=='anima_parent_2x2_v1'
    trainer.arch.calibrate_before_training(trainer,images(tmp_path),None)
    assert pair.ready
    pixels=torch.randn(1,3,128,192)
    latent=trainer.vae.encode(pixels).latent_dist.mode()
    assert latent.shape==(1,16,8,12)
    assert trainer.vae.decode(latent).sample.shape==pixels.shape
    from core.models.components.vae_registry import normalize
    raw=target.encode(pixels).latent_dist.mode()
    native=normalize(raw,target,SimpleNamespace(vae_norm='shift_scale',vae_norm_pack=1))
    assert torch.equal(latent,native)
    model.to(dtype)
    x=latent.to(dtype)[:,:,None]
    t=torch.tensor([.6],dtype=dtype);text=torch.randn(1,3,12,dtype=dtype)
    padding=torch.zeros(1,1,*latent.shape[-2:],dtype=dtype)
    def forward(value):return value(x,t,text,padding_mask=padding)
    with torch.no_grad():baseline=forward(model)
    graph=build_spec('anima',[dict(name='main',block_count=6)],
        [dict(id='middle',stream='main',parent=None,start_block=1,end_block=5,
              down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))],
        native_config(model),token_lift='anima_parent_2x2_v1')
    restore_topology(model,graph)
    with torch.no_grad():actual=forward(model)
    torch.testing.assert_close(actual,baseline,rtol=.02 if dtype==torch.bfloat16 else 3e-5,
                               atol=.002 if dtype==torch.bfloat16 else 3e-6)
    adapter=AnimaFullParameterAdapter(trainer)
    groups=adapter.arch_param_groups()
    optimizer=torch.optim.AdamW(groups,lr=1e-4)
    model.train().requires_grad_(True)
    (forward(model)-torch.randn_like(x)).float().square().mean().backward()
    assert model.token_lift_io.fine_input.weight.grad is not None
    assert not hasattr(model,'rewiring_preservation')
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    model.eval()
    expected=forward(model).detach()
    path=tmp_path/'full.safetensors'
    adapter.write_checkpoint(1,0,path)
    restored=load_anima_dit(str(path),dtype=dtype,latent_channels=16)
    torch.testing.assert_close(forward(restored),expected,atol=1e-6,rtol=1e-5)
    identity=load_declared_latent_io(str(path),arch='anima')
    assert identity.latent_channels==16 and identity.scale_factor==16
    restored_vae,_=restored_image_codec(identity.load_module(),identity,restored.vae_latent_bridge.declaration)
    assert restored_vae.config.latent_channels==16 and restored_vae.spatial_scale_factor==16
    torch.testing.assert_close(restored_vae.encode(pixels).latent_dist.mode(),latent,atol=0,rtol=0)


def test_audio_default_native_hop_and_raw_codec_restoration(tmp_path):
    from acestep_vae_training_test import setup,audio_files
    from core.models.acestep.audio_artifact import export_bundle,restore_codec,read_record
    from core.models.acestep.loader import _build_dit
    from core.training.adapters.acestep_adapter import AceStepFullParameterAdapter
    trainer,resolved,source=setup(tmp_path,new=4)
    trainer.config.pop('vae_swap_token_policy')
    trainer.arch.apply_vae_swap(trainer,resolved)
    pair=trainer.transformer.decoder._audio_latent_alignment
    assert pair.target.hop_length==8 and pair.source.hop_length==4
    assert pair.target.latent_channels==4
    trainer.arch.calibrate_before_training(trainer,audio_files(tmp_path))
    assert pair.ready
    metadata,state=export_bundle(trainer.transformer,trainer.vae,source)
    record=read_record(metadata,trainer.transformer.config)
    assert record['version']==2 and record['token_policy']=='target_native'
    assert trainer.transformer.decoder._residual_unet_spec['parent_grid']['dimensions']==1
    codec=restore_codec(record,{key.removeprefix('vae.'):value for key,value in state.items()},torch.float32)
    wave=torch.randn(1,2,64)
    original=trainer.vae.encode(wave).latent_dist.mode()
    assert original.shape==(1,4,8)
    assert torch.equal(codec.encode(wave).latent_dist.mode(),original)
    torch.testing.assert_close(codec.decode(original).sample,trainer.vae.decode(original).sample,rtol=0,atol=0)
    path=tmp_path/'audio.safetensors'
    AceStepFullParameterAdapter(trainer).write_checkpoint(1,0,path)
    restored,_=_build_dit(str(path),torch.float32)
    assert restored.decoder._audio_latent_alignment.target==pair.target


@pytest.mark.parametrize('arch',['ltx2','minimax_h3'])
def test_video_default_retains_native_space_and_clock(tmp_path,arch):
    from ltx2_vae_training_test import images
    if arch=='ltx2':
        from ltx2_vae_training_test import setup
        trainer,resolved=setup(tmp_path,2,scale=16)
        source_scale,source_clock=32,'causal_first_frame_v1'
    else:
        from minimax_h3_vae_training_test import setup
        trainer,resolved=setup(tmp_path,2,scale=32)
        source_scale,source_clock=16,'minimax_h3_chunks_v1'
    trainer.config.pop('vae_swap_token_policy')
    trainer.arch.apply_vae_swap(trainer,resolved)
    pair=trainer.transformer_original._video_latent_alignment
    assert pair.declaration['version']==1
    native_scale = resolved.scale_factor
    assert trainer.vae.contract.image.spatial_scale==native_scale
    assert trainer.vae.contract.temporal_policy=='independent_frames_v1'
    assert 'parent_grid' in trainer.transformer_original._residual_unet_spec
    trainer.arch.calibrate_before_training(trainer,images(tmp_path),None)
    assert pair.ready
    pixels=torch.randn(1,3,1,128,128)
    value=trainer.vae.encode(pixels).latent_dist.mode()
    assert value.shape[-2:]==(128//native_scale,)*2
    assert trainer.vae.decode(value,return_dict=False)[0].shape==pixels.shape


@pytest.mark.parametrize('arch',['minit2i','sensenova'])
def test_pixel_base_default_retains_effective_stride_and_target_information(tmp_path,arch):
    from diffusers import AutoencoderKL
    from core.models.common.vae_source import resolve_vae_source
    from ltx2_vae_training_test import images
    target=AutoencoderKL(latent_channels=2,block_out_channels=(4,)*5,
        down_block_types=('DownEncoderBlock2D',)*5,up_block_types=('UpDecoderBlock2D',)*5,
        layers_per_block=1,norm_num_groups=1)
    target.save_pretrained(tmp_path/'target')
    resolved=resolve_vae_source('file:'+str(tmp_path/'target'),arch=arch,download=False)
    if arch=='minit2i':
        from minit2i_spatial_boundaries_test import model_for
        from core.models.minit2i.vae_alignment import initialize_swap,generation_token_stride
        from core.training.arch.minit2i import MiniT2IArchHandler as Handler
        model=model_for(3,patch_size=16,vae_type='none')
        stride=lambda:generation_token_stride(model)
    else:
        from core.models.sensenova.vendor.configuration_neo_chat import NEOChatConfig
        from core.models.sensenova.vendor.modeling_neo_chat import NEOChatModel
        from dit_rewiring_sensenova_test import SenseNovaRuntimeContracts
        from core.models.sensenova.vae_alignment import initialize_swap
        from core.models.sensenova.latent_space import gen_geometry
        from core.training.arch.sensenova import SenseNovaArchHandler as Handler
        raw_config=SenseNovaRuntimeContracts.full_native_config()
        raw_config.update(vision_config=dict(patch_size=16,hidden_size=32,llm_hidden_size=64,downsample_ratio=.5),
            llm_config=dict(architectures=['Qwen3ForCausalLM'],vocab_size=32,hidden_size=64,
                intermediate_size=80,num_hidden_layers=7,num_attention_heads=2,num_key_value_heads=1,
                head_dim=32,attention_dropout=0.))
        model=NEOChatModel(NEOChatConfig(**raw_config)).float().eval()
        stride=lambda:gen_geometry(model).token_pixel_width
    original_stride=stride()
    trainer=SimpleNamespace(transformer=model,vae=None,model_path='synthetic',
        config=dict(training_method='full_finetune',vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128),
        device='cpu',weight_dtype=torch.float32,vae_dtype=torch.float32,
        text_encoder=None,text_encoder_2=None,sensenova_train_fm_modules=True,
        _check_stop_requested=lambda:None)
    trainer.arch=Handler(trainer)
    trainer._main_model_module=lambda:model
    trainer.move_main_model_to_cpu=lambda:model.to('cpu')
    trainer.move_main_model_to_gpu=lambda:model.to('cpu')
    trainer.move_vae_to_cpu=lambda:trainer.vae.to('cpu')
    initialize_swap(trainer,resolved,handler=trainer.arch)
    pair=model.vae_latent_bridge
    assert pair.declaration['version']==1
    assert pair.declaration['hidden_grid']['source_stride']==original_stride
    assert pair.declaration['hidden_grid']['target_stride']==stride()
    assert pair.declaration['patch_noise_estimate']=='wiener_radial_v1'
    trainer.arch.calibrate_before_training(trainer,images(tmp_path),None)
    pixels=torch.randn(1,3,128,128)
    value=trainer.vae.encode(pixels).latent_dist.mode()
    assert value.shape==(1,2,8,8)
    assert trainer.vae.decode(value).sample.shape==pixels.shape
    if arch=='minit2i':
        result=model(value,torch.tensor([.5]),torch.randn(1,5,16),torch.ones(1,5))
        assert result.shape==value.shape
        result.square().mean().backward()
        assert torch.isfinite(model.model.net.img_embedder.proj1.weight.grad).all()
