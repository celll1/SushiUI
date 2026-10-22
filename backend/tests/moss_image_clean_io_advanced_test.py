"""Clean auxiliary objectives, phase/global/refiner checkpoint replay and receipts."""
from copy import deepcopy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.moss_image.clean_io_conversion import summary,KEY
from moss_image_native_io_target_checkpoint_test import target_checkpoint
from moss_image_native_io_pixel_residency_test import plan
from moss_image_clean_io_features_test import artifact


@pytest.mark.parametrize('mutation',['missing_relative','negative_mse','nonfinite','channels','output','manifest','count'])
def test_corrupt_clean_migration_receipts_fail_explicitly(artifact,mutation):
    from core.models.common.single_file_format import read_metadata
    _,path=artifact;value=json.loads(read_metadata(str(path))[KEY])
    if mutation=='missing_relative':value['calibration'].pop('clean_relative_mse')
    elif mutation=='negative_mse':value['calibration']['clean_mse']=-1
    elif mutation=='nonfinite':value['calibration']['ridge']=float('nan')
    elif mutation=='channels':value['channels']=True
    elif mutation=='output':value['output_prediction']='velocity'
    elif mutation=='manifest':value['calibration']['data']['manifest_sha256']='broken'
    else:value['calibration']['rows']=False
    with pytest.raises(ValueError):summary({KEY:json.dumps(value)})


def test_clean_head_rejects_mismatched_explicit_training_target(artifact,tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    _,path=artifact
    with pytest.raises(ValueError,match='prediction_target'):
        FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'bad'),device='cpu',weight_dtype='fp32',training_dtype='fp32',
            vae_dtype='fp32',mixed_precision=False,train_config=dict(prediction_target='velocity'))


def test_clean_parent_global_refiner_live_qwen_ema_partition_pending_resume(tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_codec_partition_test import dataset
    from moss_image_native_io_training_test import compare_state
    source,_=target_checkpoint(tmp_path/'source',16,'preserve_nd','hybrid',True,True,updates=1)
    manifest,_=plan(tmp_path);value=json.loads(manifest.read_text(encoding='utf-8'));value.update(width=128,height=128)
    manifest.write_text(json.dumps(value),encoding='utf-8')
    clean,_=export_checkpoint(source,tmp_path/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    cfg=dict(seed=127,bundle_vae=True,gradient_checkpointing=True,latent_refiner='attach',latent_refiner_width=6,
        dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=4,dit_partition_global_tokens=3,
        dit_partition_gradient_checkpointing_blocks=1,train_text_encoder=True,use_ema=True,ema_decay=.7,ema_update_every=1,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu')
    args=dict(model_path=str(clean),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=cfg)
    data=dataset(tmp_path/'data');options=dict(num_epochs=6,total_steps=4,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[128],latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',
        multi_noise_timesteps=2,gradient_accumulation_steps=2)
    baseline=FullParameterTrainer(output_dir=str(tmp_path/'baseline'/'run'),**args)
    baseline.train([data],**options)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000001*'):
        if file.is_dir():shutil.copytree(file,folder/file.name)
        else:shutil.copy2(file,folder/file.name)
    restored=FullParameterTrainer(output_dir=str(folder),resume_from_checkpoint='latest',**args)
    restored.train([data],**dict(options,resume_from_checkpoint='latest'))
    for name in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,name).state_dict(),getattr(restored,name).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    assert restored.transformer.latent_detail_refiner.spec.prediction.kind=='x0'
    loaded=load_components(folder/'run_step_000004.safetensors',torch_dtype=torch.float32)
    assert loaded['transformer'].latent_detail_refiner.spec.prediction.kind=='x0'
    assert loaded['provenance']['clean_codec_io']['output_prediction']=='sample_v1'


def test_clean_crop_decode_uses_direct_x0_and_preserves_gradient(artifact,tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.arch.base_arch import TrainStepContext
    from core.training.ops.moss_image_ops import train_step
    from core.models.moss_image.conditioning import decode_latents,encode_prompts
    from core.models.components.vae_registry import _unpack_2x2
    from core.training.ops.crop_decode_loss import compute_crop_decode_loss
    _,path=artifact
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'crop'),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=131,bundle_vae=True,crop_decode_loss_enable=True,
        crop_decode_loss_weight=.2,crop_decode_loss_out_cells=4,crop_decode_loss_margin_cells=0,crop_decode_loss_metric='mse'))
    from api.param_defaults import TRAINING_DEFAULTS
    for key in ('enable','weight','metric','margin_cells','out_cells','snr_range'):
        name='crop_decode_loss_'+key;setattr(owner,name,owner.config.get(name,TRAINING_DEFAULTS[name]))
    reference=load_components(path,torch_dtype=torch.float32)['transformer'];reference.train()
    model=owner.transformer;model.requires_grad_(True).train()
    clean=torch.randn(2,4,8,8);noise=torch.randn_like(clean);sigma=torch.tensor([0.,.4])
    embeds,mask=encode_prompts(owner.text_encoder,owner.tokenizer,['a cat','a dog'],device='cpu',max_sequence_length=12)
    owner._active_mnt_noise=noise
    import random
    rng=torch.get_rng_state().clone();python_rng=random.getstate()
    loss,_,_=train_step(owner,TrainStepContext(latents=clean,text_embeddings=embeds,attention_mask=mask,timesteps=sigma))
    noisy=clean*(1-sigma[:,None,None,None])+noise*sigma[:,None,None,None]
    predicted=reference(noisy,sigma*1000,embeds,mask,return_clean_prediction=True).sample
    expected=(predicted-clean).square().mean()
    torch.set_rng_state(rng);random.setstate(python_rng)
    extra,_=compute_crop_decode_loss(owner,_unpack_2x2(predicted),_unpack_2x2(noisy),sigma,_unpack_2x2(clean),
        'flow','sample',owner.noise_scheduler,velocity_sign='eps_minus_x0',predicted_latent=_unpack_2x2(predicted),main_loss=expected,gradient_reference=predicted)
    assert extra is not None
    expected=expected+extra
    torch.testing.assert_close(loss,expected,rtol=1e-6,atol=1e-6)
    loss.backward();expected.backward()
    for name,parameter in model.named_parameters():torch.testing.assert_close(parameter.grad,dict(reference.named_parameters())[name].grad,rtol=1e-5,atol=1e-6)


def test_clean_debug_snapshots_and_sigma_zero_diagnostics(artifact,tmp_path,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.arch.base_arch import TrainStepContext
    from core.training.ops.moss_image_ops import train_step
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image import training_debug as debug
    from core.training.base_trainer import BaseTrainer
    _,path=artifact
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'debug-owner'),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=137,bundle_vae=True,qwen_debug_latent_view='latent'))
    owner.convergence_diagnostics_enable=True;owner.convergence_diagnostics_interval=1;owner._moss_diagnostic_steps=2
    owner._check_stop_requested=lambda:None;owner.transformer.requires_grad_(True).train()
    clean=torch.randn(2,4,8,8);owner._active_mnt_noise=torch.randn_like(clean)
    text,mask=encode_prompts(owner.text_encoder,owner.tokenizer,['a cat','a dog'],device='cpu',max_sequence_length=12)
    ctx=TrainStepContext(latents=clean,text_embeddings=text,attention_mask=mask,timesteps=torch.tensor([0.,.4]),
        debug_save_path=tmp_path/'debug',debug_captions=['first','second'])
    loss,_,_=train_step(owner,ctx);loss.backward();debug.flush(owner)
    data=torch.load(next(ctx.debug_save_path.glob('latents_t*.pt')),map_location='cpu',weights_only=True)
    assert data['prediction_target']=='sample' and data['sigma_zero_velocity']=='undefined_reported_as_zero'
    torch.testing.assert_close(data['predicted_sample'],data['predicted_latent'],rtol=0,atol=0)
    assert not data['predicted_velocity'].count_nonzero()
    events=[]
    monkeypatch.setattr(BaseTrainer,'_make_sample_progress_reporter',lambda *a,**k:(lambda:events.append('start'),lambda done,total:events.append((done,total))))
    rng=torch.get_rng_state().clone();modes=[(module,module.training) for module in owner.transformer.modules()]
    actual=debug.paired_rollout(owner,owner._moss_diagnostic_pair,2)
    torch.testing.assert_close(actual,clean[:1],rtol=0,atol=0)
    assert events==['start',(2,2)] and torch.equal(torch.get_rng_state(),rng)
    assert all(module.training==mode for module,mode in modes)
