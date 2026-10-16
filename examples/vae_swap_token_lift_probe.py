"""Opt-in txt2img/parity audit of a target-native Anima checkpoint and a 4x token lift."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
from PIL import Image, ImageDraw, ImageFont

from core.experiments.vae_token_lift import AnimaTokenLiftProbe


PROMPTS = [
    dict(name='portrait', seed=611809507, prompt='masterpiece, best quality, very aesthetic, anime illustration, 1woman, solo, adult woman, blue eyes, long brown hair, white blouse, blue jacket, portrait, upper body, looking at viewer, smile, outdoors, cherry blossoms, detailed eyes, detailed hair, soft daylight'),
    dict(name='landscape', seed=918273645, prompt='masterpiece, best quality, very aesthetic, anime scenery, no humans, mountain village, river, stone bridge, traditional houses, distant mountains, blue sky, white clouds, green trees, summer, daylight, detailed background, wide shot'),
]


@torch.no_grad()
def generate(model, noise, cond, uncond, args, label):
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    scheduler = AnimaFlowMatchScheduler()
    scheduler.set_timesteps(args.steps, torch.device('cuda'), shift=3.)
    state = noise.clone().cuda().float()
    mask = torch.zeros(1,1,*state.shape[-2:],device='cuda',dtype=torch.bfloat16)
    native = getattr(model,'backbone',model)
    counts = []
    hooks = [block.register_forward_pre_hook(lambda module,values:counts.append(values[0].shape[2]*values[0].shape[3]))
             for block in native.blocks]

    def predict(context,sigma):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return model(state.to(torch.bfloat16), sigma.expand(1).to(torch.bfloat16),
                context['prompt_embeds'],padding_mask=mask,
                target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask']).float()

    start = time.perf_counter()
    try:
        for step in range(args.steps):
            cond_v = predict(cond,scheduler.sigmas[step])
            if step == 0:
                for hook in hooks:
                    hook.remove()
                hooks.clear()
            uncond_v = predict(uncond,scheduler.sigmas[step])
            velocity = uncond_v+3.5*(cond_v-uncond_v)
            assert torch.isfinite(velocity).all()
            state = scheduler.step(velocity,step,state)
            if (step+1)%10 == 0:
                print(label,step+1,'/',args.steps,'seconds',round(time.perf_counter()-start,2),flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    torch.cuda.synchronize()
    return state.cpu(),dict(seconds=time.perf_counter()-start,block_tokens=counts,
                           latent_rms=float(state.square().mean().sqrt()))


def contact_sheet(output,args,hidden_width):
    w,h,gap,label_h,header = args.width//2,args.height//2,12,28,76
    canvas=Image.new('RGB',(2*w+3*gap,header+len(PROMPTS)*(h+gap+label_h)),'#161a20')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    coarse=(args.width//32)*(args.height//32)
    draw.text((gap,8),f'Same trained VAE-swap teacher | 0 lift-training steps | Euler {args.steps}, CFG 3.5',fill='white',font=font)
    draw.text((gap,40),f'Previous swap: N={coarse} / D={hidden_width}',fill='white',font=font)
    draw.text((2*gap+w,40),f'Function-preserving lift: N={4*coarse} / D={hidden_width}',fill='white',font=font)
    for row,case in enumerate(PROMPTS):
        y=header+row*(h+gap+label_h)
        for col,arm in enumerate(('teacher','lift')):
            x=gap+col*(gap+w)
            draw.text((x,y),f"{case['name']} | seed {case['seed']}",fill='white',font=font)
            with Image.open(output/f"{case['name']}_{arm}.png") as image:
                canvas.paste(image.resize((w,h),Image.Resampling.LANCZOS),(x,y+label_h))
    canvas.save(output/'comparison.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--companion-model',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--width',type=int,default=1472)
    parser.add_argument('--height',type=int,default=896)
    parser.add_argument('--steps',type=int,default=40)
    parser.add_argument('--parity-only',action='store_true')
    parser.add_argument('--gradient-smoke',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args),indent=2));return
    if min(args.width,args.height,args.steps)<1 or args.width%32 or args.height%32:
        raise ValueError('Token-lift image dimensions must be positive multiples of 32')
    torch.set_num_threads(8)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    components=load_anima_components(args.checkpoint,companion_path=args.companion_model,
        dit_dtype=torch.bfloat16,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model=components['transformer'].cuda().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is None or pair.declaration['new_scale'] != 16 or pair.declaration['new_channels'] != 64:
        raise ValueError('This Anima comparison requires the audited 64ch / scale16 target-native teacher')
    encoder=components['text_encoder'].cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts=[encode_prompt(encoder,components['tokenizer'],components['t5_tokenizer'],
            case['prompt'],device='cuda',dtype=torch.bfloat16) for case in PROMPTS]
        uncond=encode_prompt(encoder,components['tokenizer'],components['t5_tokenizer'],'',device='cuda',dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    torch.cuda.empty_cache()
    lift=AnimaTokenLiftProbe(model).cuda().eval()
    report=dict(scope='Trained teacher vs zero-step function-preserving token lift; not fresh base initialization',
        checkpoint=args.checkpoint,width=args.width,height=args.height,hidden_width=model.model_channels,
        steps=args.steps,cfg=3.5,shift=3.,
        base_parameters=sum(p.numel() for p in model.parameters()),
        new_parameters=sum(p.numel() for name,p in lift.named_parameters() if not name.startswith('backbone.')),
        source_dtype=str(next(model.parameters()).dtype),arms={},parity={})
    generator=torch.Generator(device='cuda').manual_seed(731)
    x=torch.randn((1,64,1,32,32),generator=generator,device='cuda',dtype=torch.bfloat16)
    mask=x.new_zeros(1,1,32,32)
    context=contexts[0]
    kwargs=dict(padding_mask=mask,target_input_ids=context['t5_input_ids'],
        target_attention_mask=context['t5_attn_mask'],source_attention_mask=context['source_mask'])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for sigma in (0.,.25,.75,1.):
            t=x.new_tensor([sigma])
            expected=model(x,t,context['prompt_embeds'],**kwargs)
            actual=lift(x,t,context['prompt_embeds'],**kwargs)
            delta=actual.float()-expected.float()
            report['parity'][str(sigma)]=dict(mse=float(delta.square().mean()),max_abs=float(delta.abs().max()),
                relative_rms=float(delta.square().mean().sqrt()/expected.float().square().mean().sqrt().clamp_min(1e-8)))
            print('PARITY',sigma,report['parity'][str(sigma)],flush=True)
            assert report['parity'][str(sigma)]['relative_rms'] < .03
    if args.parity_only:
        if next(model.parameters()).dtype != torch.float32:
            model.float()
        fp32_context={name:(value.float() if value.is_floating_point() else value) for name,value in context.items()}
        fp32_kwargs=dict(kwargs,target_input_ids=fp32_context['t5_input_ids'],
            target_attention_mask=fp32_context['t5_attn_mask'],source_attention_mask=fp32_context['source_mask'])
        report['fp32_parity']={}
        with torch.no_grad():
            for sigma in (0.,.25,.75,1.):
                t=torch.tensor([sigma],device='cuda')
                expected=model(x.float(),t,fp32_context['prompt_embeds'],**fp32_kwargs)
                actual=lift(x.float(),t,fp32_context['prompt_embeds'],**fp32_kwargs)
                delta=actual-expected
                row=dict(mse=float(delta.square().mean()),max_abs=float(delta.abs().max()),
                    relative_rms=float(delta.square().mean().sqrt()/expected.square().mean().sqrt().clamp_min(1e-8)))
                report['fp32_parity'][str(sigma)]=row
                print('FP32_PARITY',sigma,row,flush=True)
                assert row['relative_rms'] < 1e-4
    if args.gradient_smoke:
        model.enable_gradient_checkpointing()
        lift.train()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=lift(x,x.new_tensor([.5]),context['prompt_embeds'],**kwargs)
            loss=(prediction.float()-torch.ones_like(prediction)).square().mean()
        loss.backward()
        gradients=dict(fine_input=lift.fine_input.weight.grad,phase=lift.phase.grad,position_mix=lift.position_mix.grad)
        report['gradient_smoke']={name:float(value.float().norm()) for name,value in gradients.items()}
        assert all(torch.isfinite(value).all() and value.abs().sum()>0 for value in gradients.values())
        report['gradient_smoke']['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        print('GRADIENT',report['gradient_smoke'],flush=True)
        lift.zero_grad(set_to_none=True)
        model.disable_gradient_checkpointing()
        lift.eval()
    if args.parity_only:
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return
    for arm,active in [('teacher',model),('lift',lift)]:
        for case,context in zip(PROMPTS,contexts):
            generator=torch.Generator().manual_seed(case['seed'])
            noise=torch.randn((1,64,1,args.height//16,args.width//16),generator=generator)
            latent,stats=generate(active,noise,context,uncond,args,f"{case['name']}_{arm}")
            count=(args.height//32)*(args.width//32)*(4 if arm=='lift' else 1)
            assert stats['block_tokens']==[count]*len(model.blocks)
            torch.save(latent,output/f"{case['name']}_{arm}.pt")
            report['arms'][f"{case['name']}_{arm}"]=stats
            (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    model.cpu()
    torch.cuda.empty_cache()
    vae=components['vae'].cuda().eval().requires_grad_(False)
    for arm in ('teacher','lift'):
        for case in PROMPTS:
            latent=torch.load(output/f"{case['name']}_{arm}.pt",weights_only=True).cuda()
            vae_decode_latents(vae,latent)[0].save(output/f"{case['name']}_{arm}.png")
    contact_sheet(output,args,model.model_channels)
    print('FINISHED',output/'comparison.png',flush=True)


if __name__=='__main__':
    main()
