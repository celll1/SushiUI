"""Opt-in inference-precision control on the same one-image FT weights and noises."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--companion',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--target-channel-arithmetic-revision',action='store_true',
        help='Measure, rather than assert away, BF16 drift after target-channel precision guards changed')
    parser.add_argument('--all-t2i',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args),default=str,indent=2));return
    source=json.loads((args.experiment/'overfit.json').read_text(encoding='utf-8'))
    assert source['complete']
    if args.target_channel_arithmetic_revision:
        assert source.get('model_profile')=='target_swap'
    for path,expected in ((source['source_checkpoint'],source['source_sha256']),
                          (source['weights_overlay'],source['overlay_sha256'])):
        with Path(path).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
    if (args.output/'precision.json').exists():
        previous=json.loads((args.output/'precision.json').read_text(encoding='utf-8'))
        assert previous['overlay_sha256']==source['overlay_sha256']
        assert previous['updates']==source['updates_completed'] and previous['source_step']==source['source_step']
        assert previous.get('target_channel_arithmetic_revision',False)==args.target_channel_arithmetic_revision
        assert previous['bf16_replay_bit_identical'] or args.target_channel_arithmetic_revision
        stems=[f'{arm}_s{sigma:g}' for arm in ('bf16','fp32_quantized_boundary','full_fp32')
               for sigma in (.0625,.125,.25,.5,.75,.95)]+['full_fp32_t2i']
        assert all((args.output/(stem+extension)).is_file() for stem in stems for extension in ('.pt','.png'))
        complete_t2i=not args.all_t2i or all((args.output/(stem+extension)).is_file() for stem in
            ('full_fp32_t2i_seed918273645_cfg1','full_fp32_t2i_seed611809507_cfg3.5') for extension in ('.pt','.png'))
        if complete_t2i:
            print('REUSE_VERIFIED',args.output,flush=True);return
    args.output.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from safetensors.torch import load_file
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.vae_alignment import split_passthrough_io
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.attention import AttentionMode
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    components=load_anima_components(source['source_checkpoint'],companion_path=args.companion,
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=components['transformer'],components['vae']
    del components['text_encoder'];gc.collect()
    model.float().eval();split_passthrough_io(model)
    model.load_state_dict(load_file(source['weights_overlay'],device='cpu'),strict=True)
    model.requires_grad_(False).cuda()
    vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    contexts=torch.load(args.experiment/'contexts.pt',map_location='cpu',weights_only=True)
    context,uncond=[{key:value.cuda() for key,value in row.items()} for row in contexts]
    clean=torch.load(args.experiment/'clean_train.pt',map_location='cpu',weights_only=True).float().cuda()
    noises=[value.cuda() for value in torch.load(args.experiment/'eval_noises.pt',map_location='cpu',weights_only=True)]
    report=dict(source_step=source['source_step'],updates=source['updates_completed'],
        overlay_sha256=source['overlay_sha256'],arms={},scope='Inference only: no FP32 training or optimizer updates',
        geometry=source['latent'],architecture=source['architecture'],vae=source['vae'])
    report['target_channel_arithmetic_revision']=args.target_channel_arithmetic_revision
    report['bf16_replay_bit_identical']=True
    report['bf16_replay_difference']=[]
    if args.target_channel_arithmetic_revision:
        assert model.vae_latent_bridge.declaration.get('channel_io')=='target_channels_v1'
    @torch.no_grad()
    def forward(state,sigma,arm):
        dtype=torch.bfloat16 if arm=='bf16' else torch.float32
        state=state.bfloat16() if arm!='full_fp32' else state
        time=torch.tensor([sigma],device='cuda',dtype=torch.bfloat16 if arm!='full_fp32' else torch.float32).to(dtype)
        precision=torch.autocast('cuda',dtype=torch.bfloat16) if arm=='bf16' else nullcontext()
        with precision:
            return model(x=state[:, :,None].to(dtype),timesteps=time,context=context['prompt_embeds'].to(dtype),
                padding_mask=torch.zeros(1,1,*clean.shape[-2:],device='cuda',dtype=dtype),
                target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask'])[:, :,0].float()
    for arm in ('bf16','fp32_quantized_boundary','full_fp32'):
        rows=[]
        for sigma in (.0625,.125,.25,.5,.75,.95):
            errors=[]
            for index,noise in enumerate(noises):
                state=(1-sigma)*clean+sigma*noise
                prediction=forward(state,sigma,arm)
                assert torch.isfinite(prediction).all()
                result=state-sigma*prediction
                errors.append(float((prediction-(noise-clean)).square().mean()))
                if index==0:
                    torch.save(result.cpu(),args.output/f'{arm}_s{sigma:g}.pt')
                    if arm=='bf16':
                        old=torch.load(args.experiment/f'u{source["updates_completed"]:05d}_single_s{sigma:g}.pt',weights_only=True)
                        identical=torch.equal(result.cpu(),old)
                        report['bf16_replay_bit_identical'] &= identical
                        report['bf16_replay_difference'].append(dict(sigma=sigma,
                            clean_mse=float((result.cpu()-old).square().mean()),max_abs=float((result.cpu()-old).abs().max())))
                        assert identical or args.target_channel_arithmetic_revision
            rows.append(dict(sigma=sigma,velocity_mse=sum(errors)/len(errors),errors=errors))
        report['arms'][arm]=rows
        print(arm,[(row['sigma'],round(row['velocity_mse'],6)) for row in rows],flush=True)
    context32={key:value.float() if value.is_floating_point() else value for key,value in context.items()}
    uncond32={key:value.float() if value.is_floating_point() else value for key,value in uncond.items()}
    with torch.no_grad(),patch.object(ops,'calculate_shift_anima',return_value=3.):
        value=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context32,uncond32,1024,1024,40,1.,
            torch.Generator(device='cuda').manual_seed(source['generation_seeds'][0]),'cuda',torch.float32,spectrum_params={})
    torch.save(value.cpu(),args.output/'full_fp32_t2i.pt')
    assert torch.isfinite(value).all()
    if args.all_t2i:
        for seed,cfg in ((918273645,1.),(611809507,3.5)):
            with torch.no_grad(),patch.object(ops,'calculate_shift_anima',return_value=3.):
                value=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context32,uncond32,1024,1024,40,cfg,
                    torch.Generator(device='cuda').manual_seed(seed),'cuda',torch.float32,spectrum_params={})
            assert torch.isfinite(value).all()
            torch.save(value.cpu(),args.output/f'full_fp32_t2i_seed{seed}_cfg{cfg:g}.pt')
    model.cpu();gc.collect();torch.cuda.empty_cache();vae.cuda()
    with torch.no_grad():
        for path in args.output.glob('*.pt'):
            value=torch.load(path,weights_only=True,map_location='cpu').float().cuda()
            ops.vae_decode_latents(vae,value)[0].convert('RGB').save(path.with_suffix('.png'))
    report['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    with Image.open(args.experiment/'vae_before.png') as reference, Image.open(args.output/'full_fp32_t2i.png') as generated:
        report['fp32_t2i_vs_vae']=image_metrics(generated,reference)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    cells=[(args.experiment/'vae_before.png','Frozen VAE reconstruction'),
           (args.experiment/f'u{source["updates_completed"]:05d}_t2i_seed611809507_cfg1.png','BF16 DiT / same trained weights'),
           (args.output/'full_fp32_t2i.png','FP32 DiT + state/time boundary'),
           (args.experiment/'teacher_pixels.png','Teacher training pixels')]
    for name,box in [('precision_matrix',None),('precision_clothing',(175,470,335,630)),('precision_face',(270,105,430,265))]:
        size=384 if box is None else 320
        canvas=Image.new('RGB',(4*(size+12)+12,220+size),'#171b21');draw=ImageDraw.Draw(canvas)
        for index,line in enumerate([
            f'{source["architecture"]} | {source["vae"]} | latent {source["latent"]}',
            f'{source.get("source_label","run184 step129000")} +{source["updates_completed"]} one-image FT weights | global clip {source["clipping"]["global_clip"]} | no U-Net/refiner',
            'PURE T2I: Euler40 / CFG1 / shift3 / seed611809507 | SDPA / TF32 OFF | frozen FP32 VAE decode',
            'Inference precision comparison only; no extra training. Fixed caption and FP32 initial noise.',
            'Detail crops are fixed 160x160 -> 320x320 NEAREST; generation positions may differ.',
        ]):draw.text((12,10+27*index),line,font=font,fill='white')
        for index,(path,title) in enumerate(cells):
            x=12+index*(size+12);draw.text((x,170),title,font=font,fill='white')
            with Image.open(path) as opened:
                image=opened.convert('RGB')
                if box is not None:image=image.crop(box)
                canvas.paste(image.resize((size,size),Image.Resampling.NEAREST if box is not None else Image.Resampling.LANCZOS),(x,220))
        canvas.save(args.output/(name+'.png'))
    (args.output/'precision.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE precision control',flush=True)


if __name__=='__main__':
    main()
