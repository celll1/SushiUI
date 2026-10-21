"""Opt-in fast native U-Net initialization and held-out coarse-output audit."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--fit-updates', type=int, default=100)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    from urllib.request import urlopen
    with urlopen('http://127.0.0.1:8000/api/v1/training/active', timeout=15) as response:
        if json.load(response).get('is_running') is not False:
            raise RuntimeError('Normal training stop must finish before this probe')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import gc
    import numpy as np
    import torch
    import bitsandbytes as bnb
    from PIL import Image, ImageDraw, ImageFont
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    from core.models.anima.residual_unet import native_config, restore_topology
    from core.rewiring.spec import build_spec, OPERATORS
    from core.rewiring.native_initialization import calibrate_native_unet
    from core.rewiring.fitting import FitExample, weights_digest
    from examples.vae_swap_token_lift_probe import PROMPTS, generate
    from skimage.metrics import structural_similarity
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.mem_get_info()[0] < 30*2**30:
        raise RuntimeError('Require at least30 GiB idle GPU memory')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(source=args.original, codec='original Anima16ch / stride8', state='[B,16,1,128,128]',
        D=2048, fine_N=4096, coarse_N=1024, deepest_N=256, Euler_steps=args.steps, CFG=3.5, shift=3,
        generations={}, preservation={}, production_promoted=False, complete=False,
        acceptance=dict(lowpass_rgb_rmse_max=.15, lowpass_ssim_min=.50, visual_review_required=True))
    def save():
        (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    components = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae = components['transformer'], components['vae']
    del components['text_encoder']; del components; gc.collect()
    # assign=True restores stored dtypes; the loader argument alone is insufficient.
    model.float().cuda().eval().requires_grad_(False)
    report.update(weight_dtype=str(next(model.parameters()).dtype),compute_dtype='torch.bfloat16',
        diffusion_state_dtype='torch.float32',master_dtype_verified=True)
    baseline_state = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    conditioner_hash = weights_digest(model.llm_adapter)
    report['conditioner_sha256'] = conditioner_hash
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    inputs = torch.load(args.inputs, map_location='cpu', weights_only=True)
    contexts = {label:{key:inputs[f'{label}_{key}'].cuda() for key in
        ('prompt_embeds','source_mask','t5_input_ids','t5_attn_mask')}
        for label in ('portrait','landscape','uncond')}
    noises = {case['name']:torch.randn(1,16,1,128,128,
        generator=torch.Generator().manual_seed(case['seed'])) for case in PROMPTS}
    configs = native_config(model)
    outer = dict(id='outer', stream='main', parent=None, start_block=6,end_block=22,
        down_factor=[2,2], **dict(OPERATORS,up='nearest',position_policy='parent_average'))
    inner = dict(id='inner', stream='main', parent='outer', start_block=12,end_block=16,
        down_factor=[2,2], **dict(OPERATORS,up='nearest',position_policy='parent_average'))
    specs = {name:build_spec('anima',[dict(name='main',block_count=28)],regions,configs)
             for name,regions in [('one_level',[outer]),('two_level',[outer,inner])]}
    latents, captures = {}, []

    def run(label):
        for case in PROMPTS:
            name = case['name']
            assert all(p.grad is None for p in model.parameters()), 'Generation must exclude calibration gradients'
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            value, timing = generate(model,noises[name],contexts[name],contexts['uncond'],args,label+'_'+name)
            latents[label,name] = value
            torch.save(value,args.output/f'{label}_{name}.pt')
            baseline = latents['original',name]
            timing['latent_mse_vs_original'] = float((value-baseline).square().mean())
            timing['peak_allocated_GiB'] = torch.cuda.max_memory_allocated()/2**30
            timing['peak_reserved_GiB'] = torch.cuda.max_memory_reserved()/2**30
            report['generations'][label+'_'+name] = timing
            save()

    images = {}
    def review_images(label):
        vae.cuda().float().eval().requires_grad_(False)
        try:
            with torch.no_grad():
                for case in PROMPTS:
                    name = case['name']
                    if (label,name) in images: continue
                    image = vae_decode_latents(vae,latents[label,name].cuda())[0].convert('RGB')
                    image.save(args.output/f'{label}_{name}.png'); images[label,name]=image
                    baseline = images['original',name]
                    actual = np.asarray(image).astype(np.float64)/255
                    reference = np.asarray(baseline).astype(np.float64)/255
                    mse = float(((actual-reference)**2).mean())
                    low = lambda value:np.asarray(value.resize((64,64),Image.Resampling.BOX)).astype(np.float64)/255
                    a,b = low(image),low(baseline)
                    report['generations'][label+'_'+name].update(rgb_mse=mse,
                        psnr_db=None if mse==0 else float(-10*np.log10(mse)),
                        ssim=float(structural_similarity(actual,reference,data_range=1.,channel_axis=-1)),
                        lowpass_rgb_rmse=float(np.mean((a-b)**2)**.5),
                        lowpass_ssim=float(structural_similarity(a,b,data_range=1.,channel_axis=-1)))
        finally:
            vae.cpu();gc.collect();torch.cuda.empty_cache();save()

    capture_name = {'value':'portrait'}
    def capture(module, positional, keywords, output):
        # Fit/holdout roles are assigned by prompt, with separate generated trajectories.
        sigma = float(positional[1].reshape(-1)[0])
        captures.append((capture_name['value'],positional[0].detach().cpu(),sigma))
    handle = model.register_forward_hook(capture,with_kwargs=True)
    try:
        for case in PROMPTS:
            name = case['name']; capture_name['value'] = name
            torch.cuda.reset_peak_memory_stats()
            value,timing = generate(model,noises[name],contexts[name],contexts['uncond'],args,'original_'+name)
            latents['original',name] = value
            torch.save(value,args.output/f'original_{name}.pt')
            report['generations']['original_'+name] = dict(timing,latent_mse_vs_original=0.,
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
    finally:
        handle.remove()
    # Capture-hook CPU copies are excluded from the baseline performance comparison.
    for case in PROMPTS:
        name=case['name'];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        value,timing=generate(model,noises[name],contexts[name],contexts['uncond'],args,'timed_original_'+name)
        report['generations']['original_'+name].update(timing,
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
            timed_repeat_latent_mse=float((value-latents['original',name]).square().mean()),
            timing_excludes_capture=True)
    save()
    review_images('original')
    # Use conditional captures only: CFG inference alternates conditional/unconditional calls.
    examples = {}
    for name in contexts:
        if name == 'uncond': continue
        rows = [row for row in captures if row[0] == name][::2]
        rows = rows[::max(1,len(rows)//8)]
        examples[name] = [FitExample((),dict(x=x.cuda(),timesteps=x.new_tensor([sigma]).cuda(),
            context=contexts[name]['prompt_embeds'],padding_mask=x.new_zeros(1,1,128,128).cuda(),
            target_input_ids=contexts[name]['t5_input_ids'],target_attention_mask=contexts[name]['t5_attn_mask'],
            source_attention_mask=contexts[name]['source_mask'])) for _,x,sigma in rows]
    for label,spec in specs.items():
        restore_topology(model,spec)
        torch.cuda.reset_peak_memory_stats()
        run(label+'_initial');review_images(label+'_initial')
        if args.fit_updates:
            model.enable_gradient_checkpointing()
            parameters = [p for name,p in model.named_parameters()
                          if not name.startswith(('llm_adapter.','rewiring_preservation.'))]
            def predict(network,a,k):
                modes = [(block,block.training) for block in network.blocks]
                try:
                    # Anima gates checkpointing on the block flag; child dropout stays in eval.
                    if torch.is_grad_enabled():
                        for block,_ in modes: block.training=True
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        return network(*a,**k)
                finally:
                    for block,training in modes:block.training=training
            student_label = label+'_fitted_student'
            def accept_coarse(network):
                review_images(student_label)
                return all(report['generations'][student_label+'_'+case['name']]['lowpass_rgb_rmse']<=.15
                    and report['generations'][student_label+'_'+case['name']]['lowpass_ssim']>=.50
                    for case in PROMPTS)
            receipt = calibrate_native_unet(model,examples['portrait'],examples['landscape'],predict,
                parameters=parameters,updates=args.fit_updates,learning_rate=1e-5,max_relative_rms=None,
                optimizer_factory=lambda ps,lr: bnb.optim.AdamW8bit(ps,lr=lr,weight_decay=0),
                cancelled=lambda:(args.output.parent/'cancel_probe').exists(),
                progress=lambda event:print(label,json.dumps(event),flush=True) if event['update']%25==0 else None,
                review_candidate=lambda network,event:run(student_label),
                accept_rollout=accept_coarse)
            assert weights_digest(model.llm_adapter) == conditioner_hash
            receipt['conditioner_unchanged'] = True
            receipt['conditioner_optimizer_parameters'] = 0
            report['preservation'][label] = receipt
            save()
        restore_topology(model,None)
        model.load_state_dict(baseline_state, strict=True)
    model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
    columns = list(dict.fromkeys(label for label,name in latents))
    cell,gap,header = 384,12,132
    canvas = Image.new('RGB',(len(columns)*(cell+gap)+gap,header+2*(cell+60+gap)),'#181c22')
    draw=ImageDraw.Draw(canvas); font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for i,line in enumerate(('Original Anima base / original16ch stride8 VAE / no swap, no R, D2048',
        '28F | 6F16C6F | nested6F6C4CC6C6F: F4096 / C1024 / CC256 tokens',
        f'Euler{args.steps} CFG3.5 shift3 / same seed+noise / fit:portrait; held-out:landscape',
        'Fast coarse path only / original weights, then100 offline fit updates / no runtime teacher replay')):
        draw.text((gap,6+28*i),line,font=font,fill='white')
    for column,label in enumerate(columns):
        for row,case in enumerate(PROMPTS):
            name=case['name']; x=gap+column*(cell+gap);y=header+row*(cell+60+gap)
            draw.text((x,y),label,font=font,fill='white')
            draw.text((x,y+22),f'{name} seed{case["seed"]}',font=font,fill='white')
            canvas.paste(images[label,name].resize((cell,cell),Image.Resampling.LANCZOS),(x,y+50))
    canvas.save(args.output/'matrix.png')
    report['complete']=True;save();print('COMPLETE',args.output,flush=True)


if __name__ == '__main__':
    main()
