"""Opt-in test U-Net pooling directly on legacy, non-ND-preserving Anima swaps."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys


def render_matrices(output, report):
    from PIL import Image, ImageDraw, ImageFont
    cases = report['cases']
    images = {path.stem: Image.open(path).convert('RGB') for path in output.glob('*.png')
              if not path.stem.endswith('_matrix')}
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 18)
    small = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 16)
    w, h, gap, left_margin, header, caption, footer = 736, 448, 12, 210, 230, 112, 52
    structures = dict(original='全28 block：N1288（28×46）',
        unet4='12×N1288 → 4×N322（14×23）→ 12×N1288',
        unet24='2×N1288 → 24×N322（14×23）→ 2×N1288')
    for case in cases:
        name = case['name']
        positive = 'Positive prompt: '+case['prompt']
        wrapped = []
        while positive:
            end = len(positive)
            while small.getlength(positive[:end]) > left_margin+3*(w+gap)-12:
                end -= 1
            wrapped.append(positive[:end])
            positive = positive[end:]
        grid_bottom = header+2*(caption+h+footer+gap)
        canvas = Image.new('RGB', (left_margin+3*(w+gap)+gap, grid_bottom+26*len(wrapped)+12), '#171b21')
        draw = ImageDraw.Draw(canvas)
        for i, text in enumerate((f"旧来型swapへ直接U-Net化 | {name}, seed {case['seed']} | 追加学習0 step / full canvas",
            'Anima・全28 block・D2048 | 元VAE 16ch/8x → Qwen2.1 VAE 64ch/16x | patch 2×2（外側32px / 中央縮小時64px間隔）',
            'N・D保持化なし：親token複製なし。avg_pool → nearest(delta)復元、parent-average RoPE。',
            f'1472×896 / velocity / Euler{report["steps"]} / CFG3.5 / shift3 / SDPA / FP32重み・BF16演算・FP32 state/CFG/Euler',
            '元base：anima-base-v1.0 / 下段：同runのstep_102624 / SDXL-likeなし / U-Net追加parameter：0',
            'native diffusion state（VAE期待の縦横1/16・channel別正規化）/ VAEはRGBA、比較表示はRGB / negative prompt：空文字')):
            draw.text((12, 8+29*i), text, font=font, fill='white')
        for column, title in enumerate(('旧swapそのまま', 'U-Net：中央4 blockを縮小', 'U-Net：中央24 blockを縮小')):
            draw.text((left_margin+gap+column*(w+gap), 196), title, font=font, fill='white')
        for row_index, row in enumerate(('base', 'trained')):
            top = header+row_index*(caption+h+footer+gap)
            draw.text((12, top+160), '元base新規swap' if row == 'base' else '102624-step', font=font, fill='white')
            draw.text((12, top+195), 'refiner OFF' if row == 'base' else 'refiner ON K128', font=small, fill='#c4d0df')
            for column, arm in enumerate(structures):
                left = left_margin+gap+column*(w+gap)
                stem = row+'_'+name+'_'+arm
                for i, text in enumerate(('Anima + Qwen2.1 VAE64ch/16x / D2048 / patch2',
                    '外部latent：64×1×56×92（C×T×H×W、正規化済）',
                    'bridge内部：80×1×56×92 ＋ padding mask 1ch', structures[arm])):
                    draw.text((left, top+25*i), text, font=small, fill='white' if i == 3 else '#c4d0df')
                canvas.paste(images[stem].resize((w, h), Image.Resampling.LANCZOS), (left, top+caption))
                if arm == 'original':
                    label = '比較基準：旧swap（N1288）'
                else:
                    stats = report['comparisons'][stem]
                    label = f"左列との差：PSNR {stats['psnr_db']:.2f}dB / SSIM {stats['ssim']:.5f} / latent MSE {stats['mse']:.5f}"
                draw.text((left, top+caption+h+6), label, font=small, fill='white')
        for line, text in enumerate(wrapped):
            draw.text((12, grid_bottom+26*line), text, font=small, fill='#c4d0df')
        canvas.save(output/f'{name}_legacy_unet_matrix.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--trained', required=True)
    parser.add_argument('--fresh-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import numpy as np
    from skimage.metrics import structural_similarity
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.residual_unet import default_topology, restore_topology
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.wiring import ANIMA_LATENT_IO
    from core.models.components.latent_adapter import SpatialAlignmentPair, NormalizedImageVAE
    from core.models.components.vae_alignment import SpatialLatentBridge
    from core.models.common.vae_source import resolve_vae_source
    from core.rewiring.spec import validate_spec
    from examples.vae_swap_token_lift_probe import generate
    from examples.vae_swap_commonization_parity import tensor_difference
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((args.fresh_audit/'report.json').read_text(encoding='utf-8'))
    cases = previous['cases']
    declaration = dict(previous['fresh_alignment'])
    declaration.pop('hidden_grid', None)
    original = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    encoder = original.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = {case['name']: encode_prompt(encoder, original['tokenizer'], original['t5_tokenizer'],
            case['prompt'], device='cuda', dtype=torch.bfloat16) for case in cases}
        uncond = encode_prompt(encoder, original['tokenizer'], original['t5_tokenizer'], '',
                              device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    saved = torch.load(args.fresh_audit/'fresh_alignment.pt', weights_only=True)
    incoming, outgoing = SpatialLatentBridge(64, 16), SpatialLatentBridge(16, 64)
    incoming.initialize(saved['input.projection.weight'][:16].flatten(1).T,
                        saved['input.projection.bias'][:16])
    outgoing.initialize(saved['output.projection.weight'][:, :16].flatten(1).T,
                        saved['output.projection.bias'])
    fresh_pair = SpatialAlignmentPair(declaration)
    fresh_pair.initialize_from_pair(incoming, outgoing)
    fresh_pair.noise_prior.load_state_dict({k[len('noise_prior.'):]: v for k, v in saved.items()
                                            if k.startswith('noise_prior.')})
    assert fresh_pair.ready
    model = original.pop('transformer')
    resize_latent_io(model, ANIMA_LATENT_IO, 80)
    model.add_module('vae_latent_bridge', fresh_pair)
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    vae = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration)
    del original, saved, incoming, outgoing, resolved
    report = dict(original=args.original, trained=args.trained, fresh_audit=str(args.fresh_audit),
        scope='Legacy swap with no parent-token lift: N1288 remains the outer grid; middle pooling reduces independent tokens to N322. No SDXL-like, fitting or teacher replay.',
        width=1472, height=896, external_latent=[64, 1, 56, 92], internal_bridge=[80, 1, 56, 92],
        patch=2, hidden_width=2048, codec='Qwen2.1 64ch/16x, normalized per channel',
        steps=args.steps, cfg=3.5, shift=3., cases=cases, attention='SDPA',
        weight_dtype='FP32', sampling_dtype='BF16 autocast / FP32 state',
        refiner=dict(base='OFF', trained='inherited ON K128'),
        full_canvas=True, topology={}, parameters={}, predictions={}, generations={}, comparisons={})
    images = {}
    for row in ('base', 'trained'):
        if row == 'trained':
            loaded = load_anima_components(args.trained, companion_path=args.original,
                dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
            model, vae = loaded.pop('transformer'), loaded.pop('vae')
            del loaded
        if getattr(model, '_residual_unet_spec', None) is not None:
            raise ValueError('This probe requires legacy checkpoints before topology conversion')
        if getattr(model, 'token_lift_io', None) is not None:
            raise ValueError('Legacy comparison must not install a parent lift')
        model.float().cuda().eval().requires_grad_(False)
        set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
        full = default_topology(model, alignment=None)
        assert not any(key in full for key in ('token_lift', 'parent_grid', 'preserve_output'))
        light = deepcopy(full)
        light['regions'][0].update(start_block=12, end_block=16)
        graphs = dict(original=None, unet4=validate_spec(light), unet24=full)
        expected_tokens = dict(original=[1288]*28,
            unet4=[1288]*12+[322]*4+[1288]*12,
            unet24=[1288]*2+[322]*24+[1288]*2)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        report['topology'][row] = graphs
        reference = {}
        probe = torch.randn(1, 64, 1, 32, 32, generator=torch.Generator().manual_seed(731)).cuda()
        context = contexts[cases[0]['name']]
        for arm, spec in graphs.items():
            restore_topology(model, spec)
            report['parameters'][row+'_'+arm] = sum(parameter.numel() for parameter in model.parameters())
            assert report['parameters'][row+'_'+arm] == parameter_count
            report['predictions'][row+'_'+arm] = {}
            for mode in ('fp32', 'bf16'):
                for sigma in (0., .25, .75, 1.):
                    value = probe if mode == 'fp32' else probe.bfloat16()
                    key = mode+'_'+str(sigma)
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=mode == 'bf16'):
                        prediction = model(value, value.new_tensor([sigma]),
                            context['prompt_embeds'].float() if mode == 'fp32' else context['prompt_embeds'],
                            padding_mask=value.new_zeros(1, 1, 32, 32),
                            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
                            source_attention_mask=context['source_mask']).float().cpu()
                    if arm == 'original':
                        reference[key] = prediction
                    else:
                        report['predictions'][row+'_'+arm][key] = tensor_difference(reference[key], prediction)
            for case in cases:
                noise = torch.randn(1, 64, 1, 56, 92, generator=torch.Generator().manual_seed(case['seed']))
                latent, timing = generate(model, noise, contexts[case['name']], uncond, args,
                                           row+'_'+case['name']+'_'+arm)
                assert timing['block_tokens'] == expected_tokens[arm], timing['block_tokens']
                assert tuple(latent.shape) == (1, 64, 1, 56, 92)
                stem = row+'_'+case['name']+'_'+arm
                torch.save(latent, args.output/f'{stem}.pt')
                report['generations'][stem] = timing
        model.cpu()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        vae.cuda().eval().requires_grad_(False)
        for case in cases:
            for arm in graphs:
                stem = row+'_'+case['name']+'_'+arm
                latent = torch.load(args.output/f'{stem}.pt', weights_only=True)
                image = vae_decode_latents(vae, latent.cuda())[0].convert('RGB')
                image.save(args.output/f'{stem}.png')
                images[stem] = image
                if arm != 'original':
                    baseline = row+'_'+case['name']+'_original'
                    reference_latent = torch.load(args.output/f'{baseline}.pt', weights_only=True)
                    first, second = (np.asarray(images[k]).astype(float)/255 for k in (baseline, stem))
                    mse = float(((first-second)**2).mean())
                    report['comparisons'][stem] = dict(tensor_difference(reference_latent, latent),
                        psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
                        ssim=float(structural_similarity(first, second, channel_axis=-1, data_range=1.)))
        vae.cpu()
        del vae
        gc.collect()
        torch.cuda.empty_cache()
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    render_matrices(args.output, report)
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
