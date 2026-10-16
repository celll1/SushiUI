"""Opt-in local codec refinement from cached, disjoint source/target latent pairs."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))

import torch

from core.experiments.vae_alignment import fit_spatial, metrics
from core.experiments.vae_codec_refinement import LocalCodecMap
from core.experiments.vae_token_initialization import SimilarityTokenCoordinates


def make_model(x, y, *, conditioned, coordinate, width, depth):
    mapping = fit_spatial(x, y, ridge=.01)
    weight = mapping.weight.T.reshape(y.shape[1], x.shape[1], 3, 3).float()
    bias = mapping.bias.float()
    mean, std = x.mean((0, 2, 3)), x.std((0, 2, 3)).clamp_min(.05)
    output_std = y.std((0, 2, 3)).clamp_min(.05)
    if conditioned:
        weight[:, :, 1, 1] -= coordinate.gain*coordinate.weight.T.float()
        bias -= coordinate.bias.float()
        linear, _ = coordinate.flow_state(x, torch.zeros(len(x)))
        output_std = (y-linear).std((0, 2, 3)).clamp_min(.05)
    return LocalCodecMap(weight, bias, mean, std, output_std,
                         width=width, depth=depth, conditioned=conditioned)


@torch.no_grad()
def evaluate(model, x, y, coordinate, *, seed):
    model.eval()
    if not model.conditioned:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return dict(loss=float((model(x)-y).square().mean()))
    generator = torch.Generator(device=x.device).manual_seed(seed)
    result = {}
    for sigma in (0., .25, .5, .75, .95, 1.):
        noise = torch.randn(x.shape, generator=generator, device=x.device)
        xt = (1-sigma)*x+sigma*noise
        s = torch.full((len(x),), sigma, device=x.device)
        state, u = coordinate.flow_state(xt, s)
        rotated = torch.nn.functional.conv2d(noise, coordinate.weight.T.float()[:, :, None, None])
        desired = (1-u[:, None, None, None])*y+u[:, None, None, None]*rotated
        with torch.autocast('cuda', dtype=torch.bfloat16):
            actual = state+(1-u[:, None, None, None])*model(xt, s)
        result[str(sigma)] = float((actual-desired).square().mean())
    return dict(loss=sum(result.values())/len(result), per_sigma=result)


def train(model, x, y, coordinate, args, name):
    output = Path(args.output)
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    generator = torch.Generator(device=x.device).manual_seed(args.seed)
    best = evaluate(model, x[24:32], y[24:32], coordinate, seed=3501)
    initial = dict(best)
    best_step, best_artifact = 0, model.artifact()
    start = time.perf_counter()
    log = []
    for step in range(1, args.steps+1):
        model.train()
        indices = torch.randint(24, (8,), generator=generator, device=x.device)
        inputs, targets = x[indices], y[indices]
        if model.conditioned:
            sigma = torch.rand(8, generator=generator, device=x.device)
            if step % 4 == 0:
                sigma[:2] = 0
            noise = torch.randn(inputs.shape, generator=generator, device=x.device)
            xt = (1-sigma[:, None, None, None])*inputs+sigma[:, None, None, None]*noise
            clean_linear, _ = coordinate.flow_state(inputs, torch.zeros_like(sigma))
            denominator = 1-sigma+coordinate.gain*sigma
            scale = ((1-sigma)/denominator)[:, None, None, None]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                predicted = model(xt, sigma)
            loss = ((predicted-(targets-clean_linear))*scale).square().mean()
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                predicted = model(inputs)
            loss = (predicted-targets).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite {name} loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            validation = evaluate(model, x[24:32], y[24:32], coordinate, seed=3501)
            if validation['loss'] < best['loss']:
                best, best_step, best_artifact = validation, step, model.artifact()
                torch.save(best_artifact, output/f'{name}.pt')
            row = dict(step=step, train_loss=float(loss.detach()), validation=validation,
                       best_step=best_step, seconds=time.perf_counter()-start)
            log.append(row)
            print(name, json.dumps(row), flush=True)
    torch.save(best_artifact, output/f'{name}.pt')
    model.load_state_dict(best_artifact['state_dict'])
    final_test = evaluate(model, x[32:], y[32:], coordinate, seed=4701)
    return dict(initial_validation=initial, best_validation=best, best_step=best_step,
                final_test=final_test, steps=args.steps, seconds=time.perf_counter()-start,
                trainable_parameters=sum(p.numel() for p in model.parameters()), log=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--maps', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), indent=2)); return
    if args.steps < 1:
        raise ValueError('Refinement steps must be positive')
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cache = torch.load(args.cache, weights_only=True)
    source, target = cache['source'], cache['target']
    if source.shape != target.shape or len(source) != 48 or source.shape[1] != 64:
        raise ValueError('This bounded experiment requires the audited 24/8/16 cache')
    mapping = torch.load(args.maps, weights_only=True)['similarity']
    gain = float(mapping['weight'].square().sum().sqrt()/64**.5)
    coordinate = SimilarityTokenCoordinates(mapping['weight']/gain, mapping['bias'], gain)
    readout = make_model(source[:24], target[:24], conditioned=False,
                         coordinate=coordinate, width=args.width, depth=args.depth)
    residual = make_model(target[:24], source[:24], conditioned=True,
                          coordinate=coordinate, width=args.width, depth=args.depth)
    source, target, coordinate = source.cuda(), target.cuda(), coordinate.cuda()
    report = dict(scope='Experimental codec calibration; native backbone/head unchanged; no production port',
        cache_fingerprint=cache['fingerprint'], fit_images=24, validation_images=8, test_images=16,
        input_label='source_clean - similarity(target_clean); true clean/noise are labels only',
        output_label='target_clean from source_clean; no inverse of fitted input map')
    report['clean_readout'] = train(readout, source, target, coordinate, args, 'clean_readout')
    del readout
    torch.cuda.empty_cache()
    (output/'refinement_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    report['input_residual'] = train(residual, target, source, coordinate, args, 'input_residual')
    (output/'refinement_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
