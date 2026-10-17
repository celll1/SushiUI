"""Opt-in compare Anima matrix sampling with the production training sample loop."""
import argparse
from contextlib import nullcontext
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def image_metrics(first, second):
    import numpy as np
    from skimage.metrics import structural_similarity
    a, b = (np.asarray(image.convert('RGB')).astype(float) / 255 for image in (first, second))
    mse = float(((a-b)**2).mean())
    return dict(mse=mse, psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
        ssim=float(structural_similarity(a, b, channel_axis=-1, data_range=1.)),
        max_error_255=float(abs(a-b).max()*255))


def render_gpu_matrix(args, source):
    from PIL import Image, ImageDraw, ImageFont
    w, h, caption, gap, header = 368,224,76,10,160
    canvas = Image.new('RGB',(5*(w+gap)+gap,header+2*(h+caption+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for i, line in enumerate(('Anima step102624 backup | Qwen2.1 VAE 64ch / 16x | native normalized latent: 64 x 1 x 56 x 92',
        '1472 x 896 | all 28 blocks N1288 (28 x 46), D2048, patch2 | no U-Net / SDXL-like',
        'FP32 weights + BF16 DiT | Euler40, CFG3.5, SDPA, FP32 VAE full decode | seed611809507',
        'Shared CPU noise in every cell; first 3 columns use shift3. Last 2 use adaptive shift3.77632.',
        'Columns 1-4: trained refiner ON K128; column5: OFF. These differences are not image-quality scores.')):
        draw.text((gap,8+27*i),line,font=font,fill='white')
    for row, case in enumerate(source['cases']):
        name = case['name']
        paths = [(args.matrix/f'trained_{name}_original.png','Matrix reference','FP32 state/CFG/Euler'),
            (args.output/f'{name}_old_matched.png','Old training sampler, matched','BF16 state/CFG/Euler'),
            (args.output/f'{name}_fixed_matched.png','Fixed sampler, matched','Exact matrix latent + RGB match'),
            (args.output/f'{name}_fixed_adaptive.png','Fixed sampler, adaptive shift','FP32 state/CFG/Euler, refiner ON'),
            (args.output/f'{name}_fixed_no_refiner.png','Fixed sampler, adaptive shift','FP32 state/CFG/Euler, refiner OFF')]
        for col, (path,title,note) in enumerate(paths):
            x,y=gap+col*(w+gap),header+row*(h+caption+gap)
            draw.text((x,y),name+' | '+title,font=font,fill='white')
            draw.text((x,y+25),note,font=font,fill='#c4d0df')
            with Image.open(path) as image:
                canvas.paste(image.convert('RGB').resize((w,h),Image.Resampling.LANCZOS),(x,y+caption))
    canvas.save(args.output/'sampling_matrix.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--old-ops', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    from PIL import Image, ImageDraw, ImageFont
    media_spec = importlib.util.spec_from_file_location('sample_media_audit', root/'backend/api/training_media.py')
    media = importlib.util.module_from_spec(media_spec)
    media_spec.loader.exec_module(media)
    publish_sample_image, cached_sample_params = media.publish_sample_image, media.cached_sample_params
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.matrix/'report.json').read_text(encoding='utf-8'))
    report = dict(matrix=str(args.matrix), source_checkpoint=source['trained'],
        actual_training_sample=str(args.sample), training_metadata=cached_sample_params(args.sample),
        scope='Paired errors measure path/codec differences, not absolute visual quality.',
        compression={}, gpu={})
    if not args.gpu and (args.output/'report.json').exists():
        previous = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
        if previous.get('gpu') and any(previous.get(key) != report[key] for key in ('matrix','source_checkpoint')):
            raise ValueError('Existing GPU results belong to a different matrix; choose another output directory')
        report['gpu'] = previous.get('gpu', {})
    for case in source['cases']:
        name = case['name']
        image = Image.open(args.matrix/f'trained_{name}_original.png').convert('RGB')
        data = io.BytesIO()
        image.save(data, format='WEBP', quality=80, method=4)
        lossy = Image.open(io.BytesIO(data.getvalue())).convert('RGB')
        lossy.save(args.output/f'{name}_old_webp_pixels.png')
        path = args.output/f'{name}_optional.png'
        publish_sample_image(image, path, {'prompt': case['prompt']})
        restored = Image.open(path)
        report['compression'][name] = dict(old_quality80=image_metrics(image, lossy),
            optional_png=image_metrics(image, restored), png_bytes=(args.matrix/f'trained_{name}_original.png').stat().st_size,
            quality80_bytes=len(data.getvalue()), optional_png_bytes=path.stat().st_size)
        box = (image.width//2-160, image.height//2-160, image.width//2+160, image.height//2+160)
        canvas = Image.new('RGB', (1296, 690), '#171b21')
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
        for i, (label, im) in enumerate((('Matrix raw PNG, 2x crop (not grid thumbnail)', image),
                                        ('Same pixels saved as old WebP quality80', lossy))):
            draw.text((8+648*i, 8), label, font=font, fill='white')
            canvas.paste(im.crop(box).resize((640, 640), Image.Resampling.NEAREST), (8+648*i, 40))
        canvas.save(args.output/f'{name}_compression_crops.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not args.gpu:
        if report['gpu']:
            render_gpu_matrix(args, source)
        print(json.dumps(report['compression'], indent=2))
        return
    if args.old_ops is None:
        raise ValueError('--gpu requires --old-ops, an archived pre-fix anima_pipeline_ops.py')
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as new
    from core.training.ops.anima_ops import generate_sample
    from examples.vae_swap_commonization_parity import tensor_difference
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = importlib.util.spec_from_file_location('core.models.anima._sample_before_fix', args.old_ops)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    components = load_anima_components(source['trained'], companion_path=source['original'],
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae, encoder = (components[key] for key in ('transformer', 'vae', 'text_encoder'))
    model.float().eval().requires_grad_(False)
    vae.float().eval().requires_grad_(False)
    encoder.cuda().eval().requires_grad_(False)
    contexts = {case['name']: new.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
        case['prompt'], device='cuda', dtype=torch.bfloat16) for case in source['cases']}
    uncond = new.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'], '',
        device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    torch.cuda.empty_cache()
    model.cuda()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    report['gpu'].update(attention='SDPA', shape=[1,64,1,56,92], N=1288, D=2048,
        architecture='Anima 28 blocks, target-native swap, patch2, no U-Net/SDXL-like',
        vae='Qwen2.1 64ch / 16x, FP32, no tiling', weight_dtype='FP32', model_compute='BF16 autocast',
        adaptive_shift=new.calculate_shift_anima(56*92), generations={}, comparisons={})
    latents = {}
    original_randn = torch.randn

    for case in source['cases']:
        name = case['name']
        noise = original_randn((1,64,1,56,92), generator=torch.Generator().manual_seed(case['seed']))
        for arm, ops, fixed_shift in (('old_matched', old, True), ('fixed_matched', new, True),
                                     ('old_adaptive', old, False), ('fixed_adaptive', new, False)):
            def shared_noise(*shape, **kwargs):
                return noise.to(device=kwargs['device'], dtype=kwargs['dtype']).clone()
            shift_scope = patch.object(ops, 'calculate_shift_anima', return_value=3.) if fixed_shift else nullcontext()
            with patch.object(torch, 'randn', side_effect=shared_noise), shift_scope, \
                    torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                value = ops.sample_txt2img(model, AnimaFlowMatchScheduler(), contexts[name], uncond,
                    896,1472,40,3.5,torch.Generator(device='cuda').manual_seed(case['seed']),
                    'cuda',torch.bfloat16,spectrum_params={})
            latents[name+'_'+arm] = value.float().cpu()
            report['gpu']['generations'][name+'_'+arm] = dict(state_dtype=str(value.dtype), refiner='ON K128')
        model.latent_detail_refiner, removed = None, model.latent_detail_refiner
        with patch.object(torch, 'randn', side_effect=shared_noise), \
                torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            value = new.sample_txt2img(model, AnimaFlowMatchScheduler(), contexts[name], uncond,
                896,1472,40,3.5,torch.Generator(device='cuda').manual_seed(case['seed']),
                'cuda',torch.bfloat16,spectrum_params={})
        latents[name+'_fixed_no_refiner'] = value.cpu()
        model.latent_detail_refiner = removed
        for arm in ('old_matched','fixed_matched','old_adaptive','fixed_adaptive','fixed_no_refiner'):
            torch.save(latents[name+'_'+arm], args.output/f'{name}_{arm}.pt')
        print('GENERATED', name, flush=True)
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    vae.cuda()
    images = {}
    with torch.no_grad():
        for key, value in latents.items():
            image = new.vae_decode_latents(vae, value.cuda())[0].convert('RGB')
            image.save(args.output/f'{key}.png')
            images[key] = image
    vae.cpu()
    torch.cuda.empty_cache()
    for case in source['cases']:
        name = case['name']
        reference = torch.load(args.matrix/f'trained_{name}_original.pt', weights_only=True)
        baseline = Image.open(args.matrix/f'trained_{name}_original.png')
        for arm in ('old_matched','fixed_matched','old_adaptive','fixed_adaptive','fixed_no_refiner'):
            key = name+'_'+arm
            report['gpu']['comparisons'][key] = dict(tensor_difference(reference, latents[key]),
                rgb=image_metrics(baseline, images[key]), reference='matrix raw, trained refiner ON, CPU noise, shift3')
    trainer = SimpleNamespace(transformer=model, vae=vae, text_encoder=encoder,
        tokenizer=components['tokenizer'], t5_tokenizer=components['t5_tokenizer'],
        scheduler=AnimaFlowMatchScheduler(), device=torch.device('cuda'), log_prefix='[SampleAudit]')
    trainer._relocate_main_model_optimizer_state = lambda device: None
    for key, module in (('main_model',model),('vae',vae),('text_encoder',encoder)):
        setattr(trainer, 'move_'+key+'_to_gpu', lambda module=module:module.cuda())
        setattr(trainer, 'move_'+key+'_to_cpu', lambda module=module:module.cpu())
    for case in source['cases']:
        name = case['name']
        noise = original_randn((1,64,1,56,92), generator=torch.Generator().manual_seed(case['seed']))
        with patch.object(torch, 'randn', side_effect=shared_noise):
            image = generate_sample(trainer,case['prompt'],896,1472,40,3.5,case['seed'])
        path = args.output/f'{name}_training_helper.png'
        publish_sample_image(image, path, {'prompt': case['prompt']})
        report['gpu']['comparisons'][name+'_training_helper'] = dict(
            rgb=image_metrics(images[name+'_fixed_adaptive'],image),
            saved=image_metrics(image, Image.open(path)),
            reference='public fixed sampler, same noise, adaptive shift, trained refiner ON')
        assert image_metrics(images[name+'_fixed_adaptive'],image)['mse'] == 0
        assert image_metrics(image, Image.open(path))['mse'] == 0
    report['gpu']['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    render_gpu_matrix(args, source)
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
