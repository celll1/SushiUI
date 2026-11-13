"""Repair or measure the terminal (sigma ~ 1) weak-condition prior of an Anima checkpoint.

repair: one-off output-anchored calibration. Only the self-attention/MLP weights of the
pooled middle region are updated. Weak conditions (empty caption, quality-only prompts) at
sigma in [sigma_min, 1] are pulled to the reference checkpoint's outputs; real images with
their captions at all sigma are held to the input checkpoint's outputs. Reference outputs are
computed in-process and discarded. The result is written as a new FP32 single file; the input
checkpoint and any run directory are left untouched.

measure: sigma=1 clean-estimate statistics for monitoring (decoded ring/center luma of the
seed-averaged estimate for weak prompts, and the pooled caption/empty-caption gap).

Requires the live backend to be idle (training not running). Host RAM: the input checkpoint
in FP32 plus, for repair, the reference state dict on the CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'backend'), str(ROOT)]

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_WEAK = ['', 'worst quality, low quality', 'normal quality', 'best quality, absurdres',
                'score_1, score_2, score_3', 'blurry, bad anatomy, extra fingers', 'highres',
                'worst quality, low quality, normal quality, score_1, score_2, score_3, artist name, blurry, bad anatomy, extra fingers']
EVAL_WEAK = ['', 'low quality, worst quality, normal quality', 'masterpiece, best quality']


def backend_idle(url):
    try:
        with urllib.request.urlopen(url + '/training/active', timeout=10) as stream:
            return not json.load(stream)['is_running']
    except OSError:
        return True  # backend not running


def load(checkpoint, dtype):
    from core.models.anima.anima_loader import load_anima_components
    return load_anima_components(str(checkpoint), models_root=str(ROOT / 'models'), dit_dtype=dtype)


def middle_blocks(net):
    spec = getattr(net, '_residual_unet_spec', None) or {}
    regions = [r for r in spec.get('regions', []) if r.get('parent') is None]
    if not regions:
        raise ValueError('Checkpoint has no pooled middle region; repair targets hybrid U-Net Anima only')
    return {i for r in regions for i in range(r['start_block'], r['end_block'])}


class Encoder:
    def __init__(self, comp, device):
        from core.models.anima import anima_pipeline_ops as ops
        self.ops, self.comp, self.device = ops, comp, device

    def __call__(self, text):
        e = self.ops.encode_prompt(self.comp['text_encoder'], self.comp['tokenizer'], self.comp['t5_tokenizer'],
                                   text, device=self.device, dtype=torch.bfloat16)
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in e.items()}


def forward(net, x, sigma, e):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return net(x=x.unsqueeze(2), timesteps=torch.full((1,), float(sigma), device=x.device),
                   context=e['prompt_embeds'],
                   padding_mask=torch.zeros(1, 1, *x.shape[-2:], device=x.device, dtype=torch.bfloat16),
                   target_input_ids=e['t5_input_ids'], target_attention_mask=e['t5_attn_mask'],
                   source_attention_mask=e['source_mask']).float().squeeze(2)


def dataset_images(dataset_ids, count, seed):
    rows = []
    with sqlite3.connect(str(ROOT / 'datasets.db')) as db:
        for dataset_id in dataset_ids:
            rows += [r[0] for r in db.execute('select image_path from dataset_items where dataset_id=?', (dataset_id,))]
    random.Random(seed).shuffle(rows)
    items = []
    for path in rows:
        path = Path(path)
        caption = path.with_suffix('.txt')
        if not caption.exists():
            continue
        try:
            image = Image.open(path).convert('RGB')
        except OSError:
            continue
        w, h = image.size
        scale = math.sqrt(1024 * 1024 / (w * h))
        image = image.resize((max(64, round(w * scale / 64) * 64), max(64, round(h * scale / 64) * 64)), Image.LANCZOS)
        items.append((image, caption.read_text(encoding='utf-8', errors='ignore').replace('_', ' ').strip()))
        if len(items) == count:
            break
    if len(items) < count:
        raise ValueError(f'Only {len(items)} captioned images found in datasets {dataset_ids}')
    return items


def run_dataset_ids(run_config):
    import yaml
    config = yaml.safe_load(Path(run_config).read_text(encoding='utf-8'))
    found = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == 'datasets' and isinstance(value, list):
                    found.extend(d['dataset_id'] for d in value if isinstance(d, dict) and 'dataset_id' in d)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(config)
    return sorted(set(found))


def repair(args):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    device = 'cuda'
    comp = load(args.checkpoint, torch.float32)
    net, vae, te = comp['transformer'], comp['vae'], comp['text_encoder']
    net.to(device)
    params = dict(net.named_parameters())
    middle = middle_blocks(net)
    train_names = [n for n in params if n.startswith('blocks.') and int(n.split('.')[1]) in middle
                   and ('.self_attn.' in n or '.mlp.' in n)]
    reference_sd = load_file(str(args.reference))
    reference = {n: reference_sd['net.' + n] for n in params}
    del reference_sd
    current = {n: p.detach().to('cpu', copy=True) for n, p in params.items()}

    te.to(device)
    encode = Encoder(comp, device)
    weak_train = [encode(t) for t in DEFAULT_WEAK + list(args.weak_prompt)]
    weak_eval = [encode(t) for t in EVAL_WEAK]
    ids = args.dataset_id or run_dataset_ids(args.run_config)
    items = dataset_images(ids, args.images, args.seed)
    captions = [encode(c) for _, c in items]
    te.to('cpu')
    vae.to(device)
    with torch.no_grad():
        latents = [comp_encode(vae, image, device) for image, _ in items]
    vae.to('cpu')
    torch.cuda.empty_cache()
    split = max(1, len(items) // 4)
    train_idx, eval_idx = list(range(len(items) - split)), list(range(len(items) - split, len(items)))

    def probe(kind, part, seed):
        r = random.Random(seed)
        if kind == 'restore':
            sigma = 1.0 if r.random() < 0.4 else r.uniform(args.sigma_min, 1.0)
            z = latents[r.choice(train_idx if part == 'train' else eval_idx)]
            cond = r.randrange(len(weak_train if part == 'train' else weak_eval))
        else:
            sigma = r.uniform(0.0, 1.0)
            cond = r.choice(train_idx if part == 'train' else eval_idx)
            z = latents[cond]
        noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(seed))
        return dict(kind=kind, part=part, x=(1 - sigma) * z + sigma * noise, sigma=sigma, cond=cond)

    def condition(p):
        if p['kind'] == 'restore':
            return (weak_train if p['part'] == 'train' else weak_eval)[p['cond']]
        return captions[p['cond']]

    pools = {(kind, part): [probe(kind, part, base + i) for i in range(n)]
             for kind, part, base, n in (('restore', 'train', 10_000, 96), ('preserve', 'train', 20_000, 144),
                                         ('restore', 'eval', 30_000, 24), ('preserve', 'eval', 40_000, 36))}

    def set_weights(source):
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(source[n].to(device, p.dtype))

    net.eval()
    with torch.no_grad():
        for name, source in (('reference', reference), ('current', current)):
            set_weights(source)
            for pool in pools.values():
                for p in pool:
                    p[name] = forward(net, p['x'].to(device), p['sigma'], condition(p)).to(torch.bfloat16).cpu()
    del reference

    def evaluate():
        net.eval()
        out = {}
        with torch.no_grad():
            for kind in ('restore', 'preserve'):
                num = den = 0.
                for p in pools[(kind, 'eval')]:
                    f = forward(net, p['x'].to(device), p['sigma'], condition(p)).double().cpu()
                    a, b = p['current'].double(), p['reference'].double()
                    num += float(((f - a) * (b - a)).sum())
                    den += float(((b - a) ** 2).sum())
                out[kind + '_revert'] = num / den
        return out

    for n, p in params.items():
        p.requires_grad_(n in train_names)
    trainable = [params[n] for n in train_names]
    net.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    rng = random.Random(args.seed)
    log = [dict(step=0, **evaluate())]
    print('EVAL', json.dumps(log[-1]), flush=True)
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        for kind, weight in (('restore', 1.0), ('preserve', args.preserve_weight)):
            for p in rng.sample(pools[(kind, 'train')], 2):
                target = (p['reference'] if kind == 'restore' else p['current']).to(device).float()
                loss = weight * (forward(net, p['x'].to(device), p['sigma'], condition(p)) - target).square().mean() / 2
                loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step % 25 == 0 or step == args.steps:
            log.append(dict(step=step, seconds=time.perf_counter() - started, **evaluate()))
            print('EVAL', json.dumps(log[-1]), flush=True)

    with safe_open(str(args.checkpoint), 'pt') as source:
        metadata = dict(source.metadata() or {})
    merged = load_file(str(args.checkpoint))
    for n in train_names:
        key = 'net.' + n
        merged[key] = params[n].detach().to('cpu', merged[key].dtype).contiguous()
    metadata['sushi.anima.terminal_repair'] = json.dumps(dict(
        source=str(args.checkpoint), reference=str(args.reference), steps=args.steps, lr=args.lr,
        preserve_weight=args.preserve_weight, sigma_min=args.sigma_min, datasets=ids, images=len(items),
        matrices=len(train_names), evaluation=log[-1]), sort_keys=True)
    save_file(merged, str(args.output), metadata=metadata)
    print('SAVED', args.output, flush=True)


def comp_encode(vae, image, device):
    from core.models.anima import anima_pipeline_ops as ops
    return ops.vae_encode_image(vae, image, device, next(vae.parameters()).dtype).squeeze(2).float().cpu()


def measure(args):
    from core.models.anima import anima_pipeline_ops as ops
    device = 'cuda'
    comp = load(args.checkpoint, torch.bfloat16)
    net, vae, te = comp['transformer'], comp['vae'], comp['text_encoder']
    te.to(device)
    encode = Encoder(comp, device)
    prompts = {'empty': '', **{f'weak_{i}': t for i, t in enumerate(EVAL_WEAK[1:])},
               **{f'extra_{i}': t for i, t in enumerate(args.weak_prompt)}}
    encoded = {k: encode(v) for k, v in prompts.items()}
    strong = [encode(t) for t in args.strong_prompt]
    te.to('cpu')
    net.eval().to(device)
    height, width = args.height // 8, args.width // 8
    noises = [torch.randn(1, 16, height, width, generator=torch.Generator(device=device).manual_seed(100 + k),
                          device=device) for k in range(args.noises)]
    means = {}
    with torch.no_grad():
        for name, e in encoded.items():
            means[name] = torch.stack([n - forward(net, n, 1.0, e) for n in noises]).mean(0)
        gaps = []
        for e in strong:
            for n in noises:
                gap = forward(net, n, 1.0, encoded['empty']) - forward(net, n, 1.0, e)
                gaps.append(float(F.avg_pool2d(gap, args.pool, ceil_mode=True).square().mean().sqrt()))
    net.to('cpu')
    vae.to(device)
    result = dict(checkpoint=str(args.checkpoint), canvas=[args.width, args.height], noises=args.noises, priors={})
    with torch.no_grad():
        for name, x0 in means.items():
            image = ops.vae_decode_latents(vae, x0.unsqueeze(2))[0]
            luma = np.asarray(image.convert('RGB'), dtype=np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)
            h, w = luma.shape
            ring = np.ones((h, w), bool)
            ring[int(h * .12):h - int(h * .12), int(w * .12):w - int(w * .12)] = False
            result['priors'][name] = dict(prompt=prompts[name], ring_luma=float(luma[ring].mean()),
                                          center_luma=float(luma[~ring].mean()))
    if gaps:
        result['caption_gap'] = dict(pool=args.pool, median=float(np.median(gaps)), p90=float(np.percentile(gaps, 90)))
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', default='http://127.0.0.1:8000/api/v1')
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('repair')
    r.add_argument('--checkpoint', type=Path, required=True)
    r.add_argument('--reference', type=Path, required=True, help='Checkpoint whose weak-condition terminal outputs are restored')
    r.add_argument('--output', type=Path, required=True)
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument('--run-config', type=Path, help='Training config YAML; its dataset ids supply preserve images')
    source.add_argument('--dataset-id', type=int, action='append')
    r.add_argument('--images', type=int, default=48)
    r.add_argument('--steps', type=int, default=200)
    r.add_argument('--lr', type=float, default=1e-6)
    r.add_argument('--preserve-weight', type=float, default=1.0)
    r.add_argument('--sigma-min', type=float, default=0.9)
    r.add_argument('--weak-prompt', action='append', default=[], help='Additional weak prompt, e.g. a habitual negative prompt')
    r.add_argument('--seed', type=int, default=0)
    m = sub.add_parser('measure')
    m.add_argument('--checkpoint', type=Path, required=True)
    m.add_argument('--width', type=int, default=768)
    m.add_argument('--height', type=int, default=1344)
    m.add_argument('--noises', type=int, default=8)
    m.add_argument('--pool', type=int, default=8)
    m.add_argument('--weak-prompt', action='append', default=[])
    m.add_argument('--strong-prompt', action='append', default=[])
    m.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not backend_idle(args.backend):
        raise SystemExit('Training is running in the backend; stop it before using the GPU here')
    if args.command == 'repair':
        if args.output.exists():
            raise SystemExit(f'Refusing to overwrite {args.output}')
        repair(args)
    else:
        measure(args)


if __name__ == '__main__':
    main()
