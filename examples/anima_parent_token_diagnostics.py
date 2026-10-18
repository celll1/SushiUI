"""Opt-in token-diversity and trained-lift removal controls; no optimizer updates."""
import argparse
from contextlib import nullcontext
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--companion',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feature-zero-control',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args),default=str,indent=2));return
    report=json.loads((args.experiment/'overfit.json').read_text(encoding='utf-8'))
    assert report['complete'] and report['N']==4096 and report['weights_format']=='torch_gzip'
    if (args.output/'diagnostics.json').exists():raise ValueError('Use a fresh diagnostic directory')
    args.output.mkdir(parents=True,exist_ok=True)
    for filename,expected in ((report['source_checkpoint'],report['source_sha256']),
                              (report['weights_overlay'],report['overlay_sha256'])):
        with Path(filename).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.residual_unet import configure_training_topology
    from core.models.anima.vae_alignment import split_passthrough_io
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    components=load_anima_components(report['source_checkpoint'],companion_path=args.companion,
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=components['transformer'],components['vae']
    del components['text_encoder'];gc.collect()
    model.float().eval();split_passthrough_io(model)
    config=dict(training_method='full_finetune',latent_refiner='off',dit_structure_transition=True,
                vae_swap_token_policy='preserve_nd',dit_rewiring_mode='configure',dit_rewiring_spec=None)
    configure_training_topology(model,config,resuming=True)
    model.requires_grad_(False).cuda()
    vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    contexts=torch.load(args.experiment/'contexts.pt',map_location='cpu',weights_only=True)
    context,uncond=[{key:value.cuda() for key,value in row.items()} for row in contexts]
    clean=torch.load(args.experiment/'clean_train.pt',map_location='cpu',weights_only=True).float().cuda()
    eval_noises=[value.cuda() for value in torch.load(args.experiment/'eval_noises.pt',map_location='cpu',weights_only=True)]
    noise=eval_noises[0]
    observations={};active={}
    def hook(name,tuple_output=False):
        def capture(module,inputs,output):
            value=(output[0] if tuple_output else output).detach().float()
            b,t,h,w,d=value.shape
            children=value.reshape(b,t,h//2,2,w//2,2,d).permute(0,1,2,4,3,5,6).reshape(-1,4,d)
            spread=(children-children.mean(1,keepdim=True)).square().mean().sqrt()
            rms=value.square().mean().sqrt()
            assert d==2048 and h*w==4096
            active[name]=dict(N=h*w,D=d,rms=float(rms),child_difference_rms=float(spread),
                relative_child_difference=float(spread/rms.clamp_min(1e-12)))
        return capture
    handles=[model.token_lift_io.register_forward_hook(hook('lift',True))]
    handles += [block.register_forward_hook(hook(f'block{index:02d}')) for index,block in enumerate(model.blocks)]
    @torch.no_grad()
    def predict(sigma,fp32=False,noise_input=None):
        state=(1-sigma)*clean+sigma*(noise if noise_input is None else noise_input)
        dtype=torch.float32 if fp32 else torch.bfloat16
        with (nullcontext() if fp32 else torch.autocast('cuda',dtype=torch.bfloat16)):
            prediction=model(x=state[:,:,None].bfloat16().to(dtype),
                timesteps=torch.tensor([sigma],device='cuda',dtype=torch.bfloat16).to(dtype),
                context=context['prompt_embeds'].to(dtype),padding_mask=torch.zeros(1,1,64,64,device='cuda',dtype=dtype),
                target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask'])[:,:,0].float()
        return state-sigma*prediction
    initial=predict(.25)
    assert torch.equal(initial.cpu(),torch.load(args.experiment/'u00000_single_s0.25.pt',weights_only=True))
    observations['initial_sigma0.25']=dict(active)
    model.cpu();gc.collect();torch.cuda.empty_cache()
    overlay=Path(report['weights_overlay']).resolve(strict=True)
    if any(part.casefold()=='training' for part in overlay.parts):raise ValueError('Use private audit weights')
    # A single decompression avoids ZIP's backward seeks through the gzip stream.
    descriptor,temporary_name=tempfile.mkstemp(prefix='reader_',suffix='.pt',dir=overlay.parent)
    temporary=Path(temporary_name).resolve()
    assert temporary.parent==overlay.parent
    try:
        with os.fdopen(descriptor,'wb') as target,gzip.open(overlay,'rb') as stream:
            shutil.copyfileobj(stream,target,length=8*1024*1024)
        payload=torch.load(temporary,map_location='cpu',weights_only=True)
    finally:
        temporary.unlink()
    assert payload['metadata']['source_sha256']==report['source_sha256']
    model.load_state_dict(payload['state_dict'],strict=True)
    del payload;gc.collect()
    spectrum=torch.linalg.svdvals(model.token_lift_io.fine_input.weight.detach().double())
    lift_weights=dict(position_mix=float(model.token_lift_io.position_mix),
        input_singular_min=float(spectrum.min()),input_singular_max=float(spectrum.max()),
        input_rank_relative_1e8=int((spectrum>spectrum.max()*1e-8).sum()))
    model.cuda().eval()
    for sigma in (.0625,.125,.25,.5,.75,.95):
        result=predict(sigma)
        expected=torch.load(args.experiment/f'u{report["updates_completed"]:05d}_single_s{sigma:g}.pt',weights_only=True)
        assert torch.equal(result.cpu(),expected)
        observations[f'trained_sigma{sigma:g}']=dict(active)
    fp32_result=predict(.25,fp32=True)
    torch.save(fp32_result.cpu(),args.output/'fp32_boundary_single_s0.25.pt')
    observations['trained_sigma0.25_fp32_compute']=dict(active)
    bf16_result=torch.load(args.experiment/f'u{report["updates_completed"]:05d}_single_s0.25.pt',weights_only=True).cuda()
    precision_metrics=dict(bf16_velocity_mse=float((bf16_result-clean).square().mean())/.25**2,
        fp32_matched_boundary_velocity_mse=float((fp32_result-clean).square().mean())/.25**2)
    for handle in handles:handle.remove()
    feature_zero=None
    seed=report['generation_seeds'][0]
    if args.feature_zero_control:
        features=(model.token_lift_io.fine_input.weight,model.token_lift_io.phase)
        saved=[p.detach().clone() for p in features]
        position_mix=model.token_lift_io.position_mix.detach().clone()
        try:
            with torch.no_grad():
                for p in features:p.zero_()
                zero_single=predict(.25)
                torch.save(zero_single.cpu(),args.output/'features_zero_single_s0.25.pt')
                zero_evaluations=[]
                for sigma in (.0625,.125,.25,.5,.75,.95):
                    errors=[float((predict(sigma,noise_input=candidate)-clean).square().mean())/sigma**2
                            for candidate in eval_noises]
                    zero_evaluations.append(dict(sigma=sigma,velocity_mse=sum(errors)/len(errors),errors=errors))
                with torch.autocast('cuda',dtype=torch.bfloat16),patch.object(ops,'calculate_shift_anima',return_value=3.):
                    zero_generation=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context,uncond,1024,1024,40,1.,
                        torch.Generator(device='cuda').manual_seed(seed),'cuda',torch.bfloat16,spectrum_params={})
                assert torch.isfinite(zero_generation).all()
                torch.save(zero_generation.cpu(),args.output/'features_zero_t2i.pt')
                feature_zero=dict(N=4096,position_mix_unchanged=torch.equal(position_mix,model.token_lift_io.position_mix),
                    sigma=.25,velocity_mse=float((zero_single-clean).square().mean())/.25**2,
                    names=['fine_input.weight','phase'],common_weights_unchanged=True,no_training=True,
                    evaluations=zero_evaluations,eval_noise_seeds=report['eval_seeds'],generation_seed=seed,generation_cfg=1.)
        finally:
            with torch.no_grad():
                for p,value in zip(features,saved):p.copy_(value)
        assert torch.equal(predict(.25).cpu(),torch.load(
            args.experiment/f'u{report["updates_completed"]:05d}_single_s0.25.pt',weights_only=True))
        feature_zero['restored_prediction_bit_identical']=True
        del saved
    config.update(vae_swap_token_policy='target_native',dit_rewiring_mode='configure',dit_rewiring_spec=None)
    configure_training_topology(model,config,resuming=True)
    assert getattr(model,'token_lift_io',None) is None and getattr(model,'_residual_unet_spec',None) is None
    count=[]
    handles=[block.register_forward_pre_hook(lambda m,a:count.append(int(a[0].shape[2]*a[0].shape[3]))) for block in model.blocks]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),patch.object(ops,'calculate_shift_anima',return_value=3.):
        value=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context,uncond,1024,1024,40,1.,
            torch.Generator(device='cuda').manual_seed(seed),'cuda',torch.bfloat16,spectrum_params={})
    assert torch.isfinite(value).all() and count[:28]==[1024]*28
    for handle in handles:handle.remove()
    torch.save(value.cpu(),args.output/'flattened_common_weights.pt')
    model.cpu();gc.collect();torch.cuda.empty_cache();vae.cuda()
    with torch.no_grad():
        ops.vae_decode_latents(vae,value)[0].convert('RGB').save(args.output/'flattened_common_weights.png')
        ops.vae_decode_latents(vae,fp32_result)[0].convert('RGB').save(args.output/'fp32_boundary_single_s0.25.png')
        if feature_zero is not None:
            ops.vae_decode_latents(vae,zero_generation)[0].convert('RGB').save(args.output/'features_zero_t2i.png')
            ops.vae_decode_latents(vae,zero_single)[0].convert('RGB').save(args.output/'features_zero_single_s0.25.png')
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    high_path=args.experiment/f'u{report["updates_completed"]:05d}_t2i_seed{seed}_cfg1.png'
    with Image.open(high_path) as high,Image.open(args.output/'flattened_common_weights.png') as flat,Image.open(args.experiment/'vae_before.png') as reference:
        metrics=dict(flat_vs_high=image_metrics(flat,high),flat_vs_vae=image_metrics(flat,reference))
        if feature_zero is not None:
            with Image.open(args.output/'features_zero_t2i.png') as zero:
                metrics.update(features_zero_vs_high=image_metrics(zero,high),features_zero_vs_vae=image_metrics(zero,reference))
    result=dict(source_sha256=report['source_sha256'],overlay_sha256=report['overlay_sha256'],
        compressed_fp32_overlay_strict_load=True,initial_prediction_bit_identical=True,six_predictions_bit_identical=True,
        scope='Trained lift removal, no retraining; not a parameter-matched training control',
        lift_weights=lift_weights,observations=observations,precision_metrics=precision_metrics,
        flattened_block_N=count[:28],feature_zero_control=feature_zero,metrics=metrics)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    cells=[(args.experiment/'vae_before.png','Frozen VAE reconstruction'),
        (args.baseline/f'u{report["updates_completed"]:05d}_t2i_seed{seed}_cfg1.png','LOW trained: N1024'),
        (high_path,'HIGH trained: N4096'),
        (args.output/'flattened_common_weights.png','HIGH common weights -> N1024')]
    if feature_zero is not None:
        cells.insert(3,(args.output/'features_zero_t2i.png','HIGH N4096, fine_input/phase ZERO'))
    for name,box in [('removal_matrix',None),('removal_clothing',(175,470,335,630)),('removal_face',(270,105,430,265))]:
        size=384 if box is None else 320
        canvas=Image.new('RGB',(len(cells)*(size+12)+12,210+size),'#171b21');draw=ImageDraw.Draw(canvas)
        lines=[
            'Anima flat ssDiT28, D2048 | Qwen2.1 VAE64ch/16x | native latent [1,64,1,64,64]',
            f'Source129000 +{report["updates_completed"]} one-image updates | FP32 weights/state/VAE; BF16 DiT; SDPA; TF32 OFF',
            f'HIGH lift fine_input/phase LR x{report.get("lift_feature_lr_factor",1):g}; common DiT + position_mix LR7.5e-7; LOW uses native N1024',
            f'PURE T2I: Euler40 / CFG1 / shift3 / seed{seed} | same caption + noise | no U-Net/refiner',
            'Right: remove trained lift/phase, keep common HIGH weights unchanged; NO extra training.',
            'Removal ablation, NOT a third matched training arm. Fixed 160x160 detail crops -> NEAREST2x.',
        ]
        if feature_zero is not None:
            lines[-1]='ZERO column keeps N4096 + trained position_mix; only fine_input/phase zeroed. Ablations, NO extra training.'
        for index,line in enumerate(lines):draw.text((12,10+27*index),line,font=font,fill='white')
        for index,(path,title) in enumerate(cells):
            x=12+index*(size+12);draw.text((x,165),title,font=font,fill='white')
            with Image.open(path) as image:
                image=image.convert('RGB')
                if box is not None:image=image.crop(box)
                canvas.paste(image.resize((size,size),Image.Resampling.NEAREST if box is not None else Image.Resampling.LANCZOS),(x,210))
        canvas.save(args.output/(name+'.png'))
    (args.output/'diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('COMPLETE diagnostics',metrics,flush=True)


if __name__=='__main__':
    main()
