"""Plain native codecs with live Qwen, pixel objectives and CPU residency replay."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import pytest
import torch
from core.models.components.native_codec_io import declaration
from moss_image_native_io_training_test import source,train,compare_state


def owner(path,folder,method,*,joint=True,resume=None,extra=None,stream=False):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=29,bundle_vae=True,train_adapter=False if method=='controlnet' else joint,train_text_encoder=True,optimizer='adamw',
        moss_image_max_sequence_length=32,text_encoder_lr=.0003,gradient_checkpointing=True,
        cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=False,guidance_loss_weight=.5,guidance_loss_mix_mode='blend',
        dit_partition_training_enabled=joint,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=joint,dit_partition_global_rank=4,dit_partition_global_tokens=3,
        multi_noise_timesteps=2,gradient_accumulation_steps=3,text_encoding_mode='onthefly_gpu',
        latent_encoding_mode='swap_onthefly',bucket_strategy='resize',
        use_ema=method=='full',ema_decay=.7,ema_update_every=1,
        lora_rank=2,lora_alpha=2,lora_dtype='fp32',block_swap_h2d_only=method in ('lora','controlnet'),block_swap_ring_size=1)
    config.update(extra or {})
    cls={'full':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':ControlNetTrainer}[method]
    args=dict(model_path=str(path),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_unet=joint,train_text_encoder=True,text_encoder_lr=.0003,
        blocks_to_swap=3 if stream else 0,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':
        args.pop('train_unet')
        args.update(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    elif method!='full':args.update(lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if method=='relora':args.update(relora_merge_every=2,restart_warmup_steps=0)
    return cls(**args)


def exercise(tmp_path,monkeypatch,method,joint,layout,*,repa=False,depth=None,stream=False,refiner=False,packed=False,algorithm="lora",dora=False):
    from moss_image_codec_partition_test import dataset
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.vae_alignment import latent_geometry
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.training.checkpoint_runtime import RUNTIME_KEY
    if stream:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    if repa:stub_teacher(monkeypatch)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        path=source(tmp_path/'source',16,3,layout,packed)
    original_digest=hashlib.sha256(path.read_bytes()).hexdigest();data=dataset(tmp_path/'data')
    extra=dict(full_finetune_dequantize_int8_base=packed and method in ('full','relora'),adapter_algorithm=algorithm,weight_decompose=dora)
    if repa:extra.update(REPA)
    if depth:
        from moss_image_partition_depth_test import options
        extra.update(options(depth),repa_enable=repa)
    if refiner:extra.update(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='joint',latent_refiner_lr_factor=.3)
    baseline=owner(path,tmp_path/'baseline'/'run',method,joint=joint,extra=extra,stream=stream)
    conductors=[]
    if stream:conductors.append(baseline.layer_offload_conductor)
    frozen=deepcopy(baseline.transformer.state_dict());text_before=deepcopy(baseline.text_encoder.state_dict());vae=deepcopy(baseline.vae.state_dict())
    projector=deepcopy(baseline.repa_projector.state_dict()) if repa else None
    total,step=(12,8) if method=='relora' else (6,2)
    sample=dict(sample_every_n_steps=2,sample_image_format='png',sample_prompts=[dict(positive='a cat')],
        sample_width=64,sample_height=64,sample_steps=2,sample_guidance_scale=3.,sample_nag_enable=True,
        sample_nag_scale=4.,sample_nag_sigma_end=0.,sample_nag_negative_prompt='blur')
    if method=='controlnet':sample['sample_prompts']=[dict(positive='a cat',condition_image_path=data.items[0]['reference_images'][0])]
    try:
        train(baseline,data,total=total,mnt=2,gas=3,text_encoding_mode='onthefly_gpu',**sample)
        assert baseline._optimizer_update_step==total//3
        assert any(not torch.equal(value,baseline.text_encoder.state_dict()[key]) for key,value in text_before.items())
        assert all(torch.equal(value,baseline.vae.state_dict()[key]) for key,value in vae.items())
        if not joint or method=='controlnet':
            assert all(torch.equal(value,baseline.transformer.state_dict()[key]) for key,value in frozen.items() if not key.startswith('moss_partition_global_adapter.'))
        if repa:
            assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in projector.items())
            assert all(p.grad is None and not p.requires_grad for p in baseline.repa_encoder.parameters())
        from PIL import Image
        previews=list(baseline.output_dir.glob('samples/*.png'));assert previews
        for preview in previews:
            with Image.open(preview) as image:assert json.loads(image.text['moss_image_sampling_actual'])['nag']['paired_evaluations']>0
        runtime=torch.load(baseline.output_dir/f'run_step_{step:06d}_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
        assert runtime['gradients'] and runtime['recipe']['qwen_text_training']
        if stream:
            if method in ('full','relora'):
                key='partition_block_swap' if joint else 'full_frame_block_swap'
                assert runtime['recipe'][key]['mode']==('host-gradients' if method=='full' else 'merge-refresh')
            else:assert runtime['recipe']['frozen_block_swap']['format']=='moss-frozen-training-swap-v1'
        folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
        for file in baseline.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(file,folder/file.name)
        restored=owner(path,folder,method,joint=joint,resume='latest',extra=extra,stream=stream)
        if stream:conductors.append(restored.layer_offload_conductor)
        train(restored,data,total=total,resume='latest',mnt=2,gas=3,text_encoding_mode='onthefly_gpu')
        for key in ['transformer','text_encoder','vae']+(['controlnet'] if method=='controlnet' else []):compare_state(getattr(baseline,key).state_dict(),getattr(restored,key).state_dict())
        compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
        if repa:compare_state(baseline.repa_projector.state_dict(),restored.repa_projector.state_dict())
        if method=='full':
            compare_state(baseline.ema_shadow,restored.ema_shadow)
            assert baseline._ema_step_counter==restored._ema_step_counter
            live={key:deepcopy(getattr(baseline,key).state_dict()) for key in ('transformer','text_encoder')}
            baseline._save_ema_checkpoint(total,1)
            ema=load_components(baseline.output_dir/f'run_ema_step_{total:06d}.safetensors',torch_dtype=torch.float32)
            for name,_ in baseline._ema_param_order:
                key,parameter=name.split('.',1)
                if key in ('transformer','text_encoder'):
                    torch.testing.assert_close(ema[key].state_dict()[parameter],baseline.ema_shadow[name],atol=0,rtol=0)
            assert all(torch.equal(value,getattr(baseline,key).state_dict()[name]) for key,state in live.items() for name,value in state.items())
        if method=='relora':assert baseline._moss_relora_history and baseline.merge_count==restored.merge_count
        assert declaration(baseline.transformer)==declaration(restored.transformer)
        artifact=baseline.output_dir/(f'run_lllite_step_{total:06d}.safetensors' if method=='controlnet' else f'run_step_{total:06d}.safetensors')
        assert artifact.is_file()
        parts=load_components(artifact if method=='full' else path,torch_dtype=torch.float32)
        session=make_session(lambda value:value,lambda *args:None);ports=[component(parts['transformer']),text_component(parts['text_encoder'])]
        control=None
        if method!='full':load_session(session,[dict(path=str(artifact),strength=1.)],parts['transformer'],ports[0],ports[1:])
        if method=='controlnet':
            from core.models.moss_image.control import MossImageControl
            from core.models.moss_image.vae_alignment import codec_contract
            control=MossImageControl.load(artifact,parts['transformer'].config,topology=getattr(parts['transformer'],'_residual_unet_spec',None),codec_geometry=codec_contract(parts['transformer'])).eval()
        try:
            for model in (baseline.transformer,baseline.text_encoder,parts['transformer'],parts['text_encoder']):model.eval()
            with torch.no_grad():
                expected,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat',''],device='cpu',max_sequence_length=32)
                actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat',''],device='cpu',max_sequence_length=32)
                torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5);assert torch.equal(mask,actual_mask)
                channels,stride=latent_geometry(parts['transformer']);generator=torch.Generator().manual_seed(59)
                states=torch.randn(2,channels,64//stride,64//stride,generator=generator);times=torch.tensor([200.,600.]);pixels=torch.rand(2,3,64,64,generator=generator)
                prediction=parts['transformer'](states,times,actual,actual_mask,**(dict(control=control,control_images=pixels) if control is not None else {})).sample
                wanted=baseline.transformer(states,times,expected,mask,**(dict(control=baseline.controlnet,control_images=pixels) if control is not None else {})).sample
                torch.testing.assert_close(prediction,wanted,atol=4e-4,rtol=1e-3)
        finally:session.unload(ports)
        from core.pipeline import DiffusionPipelineManager
        from moss_image_generation_backend_test import params
        from PIL import Image
        manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(load_components(artifact if method=='full' else path,torch_dtype=torch.float32),model_id='native-composition',source_type='checkpoint',source=str(artifact if method=='full' else path))
        request=params(width=64,height=64,cfg_scale=3.)
        if method=='controlnet':
            selection=dict(model_path=str(artifact),strength=1.,start_step=0,end_step=1000,is_lllite=True)
            request.update(controlnets=[selection],controlnet_images=[dict(selection,image=Image.new('RGB',(64,64)))])
        elif method!='full':request['loras']=[dict(path=str(artifact),strength=1.)]
        images,_,_=manager.generate_txt2img(request)
        assert images[0].size==(64,64) and request['moss_image_actual']['codec_layout']['format']=='plain_native_v1'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==original_digest
    finally:
        for conductor in conductors:conductor.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method,joint',[('full',False),('full',True),('lora',False),('lora',True),('relora',False),('relora',True),('controlnet',True)])
@pytest.mark.parametrize('layout',['flat','hybrid'])
def test_native_live_qwen_ownership_continuation_and_generation(tmp_path,monkeypatch,method,joint,layout):
    exercise(tmp_path,monkeypatch,method,joint,layout)


@pytest.mark.parametrize('method,depth,stream,refiner',[
    ('full',None,False,True),('full','folded',False,True),('full','tread',True,True),('full','stochastic',True,False),
    ('lora','tread',True,False),('relora','folded',True,False),('controlnet',None,True,False),('controlnet',None,False,False)])
def test_native_pixel_repa_depth_streaming_and_refiner(tmp_path,monkeypatch,method,depth,stream,refiner):
    exercise(tmp_path,monkeypatch,method,True,'hybrid',repa=True,depth=depth,stream=stream,refiner=refiner)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_native_packed_qwen_pixel_objectives(tmp_path,monkeypatch,method):
    exercise(tmp_path,monkeypatch,method,True,'hybrid',repa=True,depth=None if method=='controlnet' else 'folded',packed=True,refiner=method=='full')


@pytest.mark.parametrize('kind',['tread','stochastic','folded'])
def test_native_control_depth_refuses_before_component_load(tmp_path,monkeypatch,kind):
    from moss_image_partition_depth_test import options
    import core.models.moss_image.loader as loader
    path=source(tmp_path/'source',16,3,'hybrid')
    def forbidden(*a,**k):raise AssertionError('Control depth refusal must precede model loading')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(ValueError,match='without Control|ControlNet is unsupported'):
        owner(path,tmp_path/'run','controlnet',extra=options(kind))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('algorithm,dora',[('loha',False),('lokr',False),('lora',True)])
def test_native_extended_qwen_adapters(tmp_path,monkeypatch,method,algorithm,dora):
    exercise(tmp_path,monkeypatch,method,True,'hybrid',algorithm=algorithm,dora=dora)


def test_actual_swap_count_does_not_bypass_missing_conductor():
    from types import SimpleNamespace
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG
    from core.models.moss_image.training_depth import training_forward
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4))
    trainer=SimpleNamespace(transformer=model,blocks_to_swap=1,training_method='full_finetune',
        config=dict(tread_enable=True,tread_start_block=0,tread_end_block=2,tread_drop_ratio=.5,
            blocks_to_swap=0,optimizer='adamw',block_swap_h2d_only=False,training_method='full_finetune'))
    with pytest.raises(ValueError,match='installed conventional conductor'):
        with training_forward(trainer):raise AssertionError('Missing conductor entered depth execution')
    assert not torch.cuda.is_initialized()
