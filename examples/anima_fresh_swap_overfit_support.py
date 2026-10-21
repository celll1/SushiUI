"""Fresh production-path C_after/R-free setup for one-image capacity controls."""
from types import SimpleNamespace


def prepare(components, config, case, token_policy, cancelled=lambda:False):
    import torch
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.common.vae_source import resolve_vae_source
    from core.models.anima.vae_alignment import initialize_swap,calibrate
    from core.training.arch.anima import AnimaArchHandler
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.components.target_channel_io import predicts_clean
    model=components['transformer'].float().eval().requires_grad_(False)
    handler=AnimaArchHandler()
    settings=dict(TRAINING_DEFAULTS,**config)
    settings.update(vae_swap_channel_policy='target',vae_swap_token_policy=token_policy,
        vae_swap_new_channel_init='paired_spatial',vae_swap_calibration_samples=2,
        vae_swap_calibration_resolution=1024,dit_rewiring_mode='inherit',dit_rewiring_spec=None,
        latent_refiner_enable=False,train_llm_adapter=False)
    trainer=SimpleNamespace(config=settings,transformer=model,transformer_original=model,
        vae=components['vae'].float().eval().requires_grad_(False),text_encoder=components['text_encoder'],
        tokenizer=components['tokenizer'],t5_tokenizer=components['t5_tokenizer'],
        training_dtype=torch.bfloat16,weight_dtype=torch.float32,vae_dtype=torch.float32,
        device=torch.device('cuda'),use_ema=False,log_prefix='[FreshSwapOverfit]')
    def check():
        if cancelled():raise RuntimeError('Owner cancelled fresh swap preparation')
    trainer._check_stop_requested=check
    trainer._main_model_module=lambda:model
    trainer.move_main_model_to_cpu=lambda:model.cpu()
    trainer.move_main_model_to_gpu=lambda:model.cuda()
    trainer.move_text_encoder_to_cpu=lambda:trainer.text_encoder.cpu()
    trainer.move_vae_to_cpu=lambda:trainer.vae.cpu()
    trainer.wiring=handler.wiring
    resolved=resolve_vae_source(settings['vae_swap_source'],arch='anima',download=False)
    if (resolved.latent_channels,resolved.scale_factor)!=(64,16):
        raise ValueError('This capacity control requires the declared64ch/stride16 replacement codec')
    initialize_swap(trainer,resolved,handler=handler)
    data=[SimpleNamespace(items=[dict(image_path=case['path'],raw_caption=case['caption'])])]
    calibrate(trainer,data)
    pair=model.vae_latent_bridge
    assert model.in_channels==model.out_channels==64 and pair.ready and predicts_clean(model)
    assert not hasattr(pair,'output_noise') and not hasattr(pair,'_clean_source_residual')
    assert all(p.dtype==torch.float32 for p in model.parameters())
    components['vae']=trainer.vae.cpu()
    model.cpu();trainer.text_encoder.cpu();torch.cuda.empty_cache()
    return dict(channel_io=pair.declaration['channel_io'],output_prediction='sample_v1',
        output_R=False,declaration=dict(pair.declaration),initial_metadata=artifact_metadata(model),
        topology=getattr(model,'_residual_unet_spec',None),calibration_images=1,
        codec='Qwen2.1 native64ch/stride16',loss='production clean-head native x_clean MSE')


def export_metadata(model,report):
    from core.models.anima.residual_unet import native_config,model_topology_metadata
    from core.models.components.spatial_swap import artifact_metadata
    from core.rewiring.spec import canonical_json
    parent={} if 'initial_overlay_sha256' not in report else dict(
        source_overlay_sha256=report['initial_overlay_sha256'],
        offline_supervised_readout=report.get('initial_overlay_metadata',{}).get('supervised_readout',''))
    return dict(transformer_config=canonical_json(native_config(model)),**model_topology_metadata(model),
        **artifact_metadata(model),source_sha256=report['source_sha256'],model_profile='fresh_swap',
        format='Experimental C_after clean DiT; frozen original TE and declared Qwen codec companion required',**parent)


def configure_structure(model,profile,fine_width):
    from examples.anima_multiscale_overfit_support import PROFILES
    from core.models.anima.residual_unet import restore_topology
    from core.models.components.target_channel_io import predicts_clean
    from core.rewiring.spec import validate_spec,preview_native_plan,OPERATORS
    source=getattr(model,'_residual_unet_spec',None)
    pair=getattr(model,'vae_latent_bridge',None)
    if (profile not in PROFILES or len(model.blocks)!=28 or not predicts_clean(model)
            or pair is None or not pair.ready or hasattr(pair,'output_noise') or source is None
            or source['regions'] or not (source.get('parent_grid') or source.get('token_lift'))):
        raise ValueError('Fresh compressed controls require the calibrated full-N clean swap, without existing regions')
    if profile=='28f':
        return dict(profile=profile,topology=source,blocks_N=[4096]*28,cnn_blocks=[],fine_width=0)
    start,end=(10,18) if profile=='28f_cnn8' else (6,22) if profile.startswith('6f') else (2,26)
    region=dict(id='middle',stream='main',parent=None,start_block=start,end_block=end,
        down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))
    cnn='_cnn' in profile
    spec=validate_spec(dict(source,regions=[region],detail_skip='adaptive_parent_v1',
        **(dict(multiscale_regions=[dict(region='middle',width=fine_width)]) if cnn else {})))
    restore_topology(model,spec)
    preview=preview_native_plan(spec,32,32)
    return dict(profile=profile,topology=spec,blocks_N=[b['tokens'] for b in preview['blocks']],
        cnn_blocks=list(range(start,end)) if cnn else [],fine_width=fine_width if cnn else 0,
        initialization='Same fresh C_after clean source; inherited blocks, parent-grid IO and zero-output fine paths')


def render(directory,report,update):
    import json
    from pathlib import Path
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    root=Path(directory)
    reference=Image.open(root/'vae_before.png').convert('RGB')
    regions=dict(face=(270,105,430,265),clothing=(175,470,335,630))
    metrics={};cells=[]
    for seed,cfg in [(s,1.) for s in report['generation_seeds']]+[(report['generation_seeds'][0],3.5)]:
        final=f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}'
        image=Image.open(root/(final+'.png')).convert('RGB')
        metrics[final]=dict(full=image_metrics(image,reference),**{
            name:image_metrics(image.crop(box),reference.crop(box)) for name,box in regions.items()})
        cells.append([('teacher_pixels','Teacher'),('vae_before','Frozen target VAE'),
            (f'u00000_t2i_seed{seed}_cfg{cfg:g}',f'Initial seed{seed} CFG{cfg:g}'),
            (final,f'Raw{update} seed{seed} CFG{cfg:g}')])
    primary=[metrics[f'u{update:05d}_t2i_seed{s}_cfg1'] for s in report['generation_seeds']]
    numeric_pass=all((v['mse']==0 or v['psnr_db']>=28) and v['ssim']>=.90
                     for row in primary for v in row.values())
    receipt=dict(update=update,metrics=metrics,numeric_pass=numeric_pass,visual_review_required=True,
                 threshold=dict(PSNR=28,SSIM=.90),reference='Frozen target Qwen2.1 VAE reconstruction')
    (root/f'image_metrics_u{update:05d}.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    structure=report.get('structure',{})
    layout=structure.get('profile','flat28')
    initial_updates=report.get('initial_updates',0)
    peak_lr=report.get('groups',[dict(lr=3e-5)])[0]['lr']
    fine_lr=max(g['lr'] for g in report['groups']) if structure.get('fine_width',0) else 0.
    header=[f'Original Anima -> fresh Qwen2.1 swap / {layout} / fineN{report["N"]},D2048 / stage update{update}, totalSGD{initial_updates+update}',
        f'Native64ch stride16 VAE/state[1,64,1,64,64] / patch2 / coarseN{min(report.get("block_N",[report["N"]]))} / CNNwidth{structure.get("fine_width",0)} / no latent refiner or output R',
        'C_after clean head; production native x_clean MSE / FP32 masters,VAE,state; BF16 compute / native SDPA',
        'Frozen TE,LLM adapter,VAE / fixed one-image caption / Euler40 CFG1(two seeds) and CFG3.5 / shift3',
        'Teacher pixels: one audited Lanczos downscale / same posterior,noise,sigma stream / no reference at generation',
        f'Body/IO peakLR{peak_lr:g},CNN{fine_lr:g}; warmup20/cosine floor0.1 / per-parameter clip8 then global1 / fresh AdamW8bit']
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for name,box in [('full',None),*regions.items()]:
        size=384 if box is None else 320;gap=12;top=180;caption=48
        canvas=Image.new('RGB',(4*(size+gap)+gap,top+3*(size+caption+gap)),'#171b21')
        draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(header):draw.text((gap,8+i*26),line,font=font,fill='white')
        for row,items in enumerate(cells):
            for column,(stem,label) in enumerate(items):
                x=gap+column*(size+gap);y=top+row*(size+caption+gap)
                draw.text((x,y),label,font=font,fill='white')
                im=Image.open(root/(stem+'.png')).convert('RGB')
                if box:im=im.crop(box)
                canvas.paste(im.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y+caption))
        canvas.save(root/f'matrix_{name}_u{update:05d}.png')
    return receipt
