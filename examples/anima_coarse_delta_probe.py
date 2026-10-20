"""Frozen middle-delta ablations; GPU execution requires stopped training."""
from __future__ import annotations

import argparse
import faulthandler
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from urllib.request import urlopen

import torch
from torch.nn import functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'backend')]
ARMS = [dict(alpha=a, fixed_gate=f, label=f'{"fixed" if f else "adaptive"}_{int(a*100):03d}')
        for f in (False, True) for a in (1., .75, .5, 0.)]


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def api(path):
    with urlopen('http://127.0.0.1:8000/api/v1/' + path, timeout=30) as stream:
        return json.load(stream)


def require_stopped_training():
    active = api('training/active')
    if active.get('is_running') is not False or active.get('run_id') is not None:
        raise RuntimeError('Separate-process GPU probes require stopped training')


def check_cancel(path):
    if path.is_file():
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        raise RuntimeError('Probe cancelled at a synchronized boundary')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def blend_delta(low_in, low_out, alphas):
    alpha = torch.as_tensor(alphas, device=low_out.device, dtype=torch.float32)
    alpha = alpha.reshape(-1, *([1] * (low_out.ndim - 1)))
    mixed = (low_in.float() + alpha * (low_out.float() - low_in.float())).to(low_out.dtype)
    # Keep the control's arithmetic identical, including cancellation rounding.
    return torch.where(alpha == 1, low_out, mixed)


def tail_scheduler(base, full_steps, offset):
    class TailScheduler(base):
        def set_timesteps(self, count, device, shift=None):
            if count != full_steps - offset:
                raise ValueError('Resume must retain the original Euler schedule')
            super().set_timesteps(full_steps, device, shift)
            self.sigmas = self.sigmas[offset:]
            self.timesteps = self.timesteps[offset:]
            self.num_inference_steps = count
    return TailScheduler()


class DeltaIntervention:
    def __init__(self, model, spec, arms):
        if len(spec['regions']) != 1 or spec.get('detail_skip') != 'adaptive_parent_v1':
            raise ValueError('Probe requires exactly one adaptive region')
        self.region = region = spec['regions'][0]
        if spec.get('preserve_output') or region['start_block'] != 6 or region['end_block'] != 22:
            raise ValueError('Probe requires coarse-only 6F16C6F')
        if any(s['destination_before'] == 6 for s in spec['skips']):
            raise ValueError('Input capture must precede other skip merges')
        if any(r['after_block'] == 21 for r in spec['refiners']) or any(s['source_after'] == 21 for s in spec['skips']):
            raise ValueError('Coarse output capture must follow all region extensions')
        self.arms, self.stats = arms, []
        self.handles = [model.blocks[6].register_forward_pre_hook(self.begin),
                        model.blocks[21].register_forward_hook(self.finish),
                        model.rewiring_detail_gates.regions[region['id']].register_forward_hook(self.gate)]

    def begin(self, module, inputs):
        self.low_in = inputs[0].detach()

    def finish(self, module, inputs, output):
        self.normal = output.detach()
        if len(self.arms) != output.shape[0]:
            raise ValueError('Each batch item must have one declared intervention')
        delta = output.float() - self.low_in.float()
        self.stats = [float(v) for v in delta.square().flatten(1).mean(1).sqrt()]
        return blend_delta(self.low_in, output, [a['alpha'] for a in self.arms])

    def gate(self, module, inputs, output):
        from examples.anima_detail_gate_growth import gain_delta
        indices = [index for index, arm in enumerate(self.arms) if arm['fixed_gate']]
        if not indices:
            return output
        if self.arms[0]['alpha'] != 1.:
            raise ValueError('The reference row must retain the normal trajectory')
        saved, coarse, factor = inputs
        normal = self.normal[:1, 0].movedim(-1, 1)
        reference_delta, _ = gain_delta(module, saved[:1], normal, factor)
        selected = saved[indices].float()
        detail = selected - F.interpolate(F.avg_pool2d(selected, factor), size=saved.shape[-2:], mode='nearest')
        # Share the baseline multiplier, while retaining each arm's own detail.
        output[indices] = F.interpolate(reference_delta, size=saved.shape[-2:], mode='nearest') * detail
        return output

    def close(self):
        for handle in self.handles:
            handle.remove()


def prepare(args):
    import psutil
    torch.set_num_threads(2)
    if sys.platform == 'win32':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)), \
         patch.object(torch.cuda, '_lazy_init', return_value=None), \
         patch.object(torch._C, '_cuda_init', return_value=None):
        from core.models.anima.anima_loader import discover_anima_components, load_qwen3_text_encoder, load_t5_tokenizer
        from core.models.anima.anima_pipeline_ops import encode_prompt
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'manifest.json').exists():
        raise ValueError('A frozen manifest already exists')
    before = api('training/runs/184/status')
    save(args.output / 'run_before.json', before)
    save(args.output / 'active_before.json', api('training/active'))
    settings = json.loads(args.settings.read_text(encoding='utf-8'))
    cases = [dict(label=label, positive=settings['prompts'][index]['positive'],
                  negative=settings['prompts'][index]['negative'], seed=int(settings['seed']))
             for label, index in [('sophie_close', 2), ('sophie_full', 3)]]
    plans = []
    for item in json.loads(args.inputs.read_text(encoding='utf-8')):
        if item['dtype'] != 'bf16' or any(row['path'] == item['path'] for row in plans):
            continue
        debug = torch.load(item['path'], weights_only=True, map_location='cpu')
        if not debug['caption'].startswith('general,') or debug['prediction_target'] != 'velocity':
            raise ValueError('Quantitative inputs must be general-rated velocity examples')
        plans.append(dict(path=item['path'], label=item['label'], shape=list(debug['latents'].shape),
                          caption=debug['caption'], sha256=digest(item['path'])))
    del debug
    discovered = discover_anima_components(str(args.companion))
    encoder, tokenizer = load_qwen3_text_encoder(discovered['text_encoder'], device='cpu', dtype=torch.bfloat16)
    encoder.eval()
    t5 = load_t5_tokenizer()
    texts = list(dict.fromkeys([c[k] for c in cases for k in ('positive', 'negative')] + [p['caption'] for p in plans]))
    contexts = {}
    for index, text in enumerate(texts):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            contexts[text] = encode_prompt(encoder, tokenizer, t5, text, device='cpu', dtype=torch.bfloat16)
        print('ENCODED', index + 1, len(texts), flush=True)
    torch.save(contexts, args.output / 'contexts.pt')
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as handle:
        metadata = handle.metadata()
    manifest = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint),
        checkpoint_step=metadata['step'], cases=cases, inputs=plans, arms=ARMS,
        te=str(discovered['text_encoder']), te_sha256=digest(discovered['text_encoder']),
        config=json.loads(metadata['transformer_config']), spec=json.loads(metadata['sushi.rewire.spec']),
        alignment=json.loads(metadata['component.vae.alignment']),
        quant_sigmas=[.03, .25, .8], seed=settings['seed'], width=1024, height=1024, steps=40, cfg=3.5,
        fixed_gate='At each step/CFG branch: share the 100% reference trajectory gate multiplier; apply it to each arm own detail',
        precision='FP32 weights/state/CFG/Euler; BF16 model autocast; native SDPA; TF32 disabled',
        input_limit='Saved BF16 clean/velocity tensors construct x_t=x_clean+sigma*v; same rounded target in every arm')
    assert not torch.cuda.is_initialized()
    save(args.output / 'manifest.json', manifest)
    print('PREPARED', manifest['checkpoint_step'], manifest['checkpoint_sha256'], flush=True)


class StreamedModel:
    def __init__(self, path, metadata, *, resident=False, min_gpu_free_gib=6., cancel_path=None):
        import psutil
        from accelerate import init_empty_weights
        from core.models.anima.anima_models import Anima
        from core.models.anima.residual_unet import restore_topology
        from core.models.components.spatial_swap import install
        from core.models.anima.anima_attention import set_attention_backend
        from core.attention import AttentionMode
        self.path, self.handles = path, []
        self.cancel_path = cancel_path
        self.resident, self.min_gpu_free_gib, self.loaded = resident, min_gpu_free_gib, set()
        with init_empty_weights():
            self.model = model = Anima(**metadata['config'])
            install(model, metadata['alignment'])
            restore_topology(model, metadata['spec'])
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            self.names = list(handle.keys())
            known = model.state_dict()
            shared = {name.removeprefix('net.'): handle.get_tensor(name).clone() for name in self.names
                      if name.startswith('net.') and not name.startswith('net.blocks.') and name.removeprefix('net.') in known}
        loaded = model.load_state_dict(shared, strict=False, assign=True)
        if loaded.unexpected_keys or any(not key.startswith('blocks.') for key in loaded.missing_keys):
            raise ValueError(f'Incomplete frozen state: {loaded}')
        del shared, known
        model.eval().requires_grad_(False)
        set_attention_backend(model, 'native', AttentionMode.INFERENCE)
        self.psutil = psutil
        self.contexts = {}

    def adapt_contexts(self, contexts):
        for text, row in contexts.items():
            with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=False):
                self.contexts[text] = self.model._preprocess_text_embeds(row['prompt_embeds'], row['t5_input_ids'],
                    row['t5_attn_mask'], row['source_mask']).float().cpu()
        self.model.llm_adapter.to('meta')
        blocks, adapter = self.model._modules.pop('blocks'), self.model._modules.pop('llm_adapter')
        try:
            self.model.cuda()
        finally:
            self.model._modules['blocks'], self.model._modules['llm_adapter'] = blocks, adapter
        for index, block in enumerate(blocks):
            self.handles.append(block.register_forward_pre_hook(self.load(index), prepend=True))
            if not self.resident:
                self.handles.append(block.register_forward_hook(self.release))
        gc.collect()

    def load(self, index):
        def callback(module, inputs):
            if self.cancel_path is not None:
                check_cancel(self.cancel_path)
            if index == 0 or not self.resident and index in (6, 22):
                torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            if free < self.min_gpu_free_gib * 2**30 or self.psutil.virtual_memory().available < 3 * 2**30:
                raise RuntimeError('Probe stopped to preserve production GPU/host headroom')
            if index in self.loaded:
                return
            prefix = f'net.blocks.{index}.'
            with safe_open(str(self.path), framework='pt', device='cpu') as stream:
                weights = {name[len(prefix):]: stream.get_tensor(name).clone() for name in self.names if name.startswith(prefix)}
            module.load_state_dict(weights, strict=True, assign=True)
            module.requires_grad_(False).cuda()
            if self.resident:
                self.loaded.add(index)
        return callback

    @staticmethod
    def release(module, inputs, output):
        # Retire weights only after their CUDA kernels have finished reading.
        torch.cuda.synchronize()
        module.to('meta')

    def context(self, text, batch):
        return self.contexts[text].to('cuda', dtype=torch.bfloat16).expand(batch, -1, -1)


def probe(args):
    import psutil
    require_stopped_training()
    cancel_path = args.output / 'CANCEL_REQUESTED'
    check_cancel(cancel_path)
    torch.set_num_threads(2)
    if sys.platform == 'win32':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.gpu_budget_gib * 2**30 / total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    manifest = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
    checkpoint = Path(manifest['checkpoint'])
    assert digest(checkpoint) == manifest['checkpoint_sha256']
    started = time.monotonic()
    streamed = StreamedModel(checkpoint, manifest, resident=args.resident,
                             min_gpu_free_gib=args.min_gpu_free_gib, cancel_path=cancel_path)
    streamed.adapt_contexts(torch.load(args.output / 'contexts.pt', map_location='cpu', weights_only=True))
    model = streamed.model
    arms = manifest['arms'] if args.batch == 8 else manifest['arms'][:4]
    report_path = args.output / f'{args.phase}_report.json'
    if report_path.exists():
        raise ValueError('Do not overwrite an existing probe report')
    report = dict(complete=False, checkpoint_sha256=manifest['checkpoint_sha256'], checkpoint_step=manifest['checkpoint_step'],
                  gpu_budget_gib=args.gpu_budget_gib, min_gpu_free_gib=args.min_gpu_free_gib,
                  resident=args.resident, batch=args.batch, rows=[], phase=args.phase)
    save(report_path, report)
    intervention = DeltaIntervention(model, manifest['spec'], arms)

    def forward(state, sigma, text):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            return model(x=state.to('cuda', dtype=torch.bfloat16),
                timesteps=torch.full((state.shape[0],), sigma, device='cuda', dtype=torch.bfloat16),
                context=streamed.context(text, state.shape[0]),
                padding_mask=torch.zeros((state.shape[0], 1, *state.shape[-2:]), device='cuda', dtype=torch.bfloat16)).float()

    arm_groups = [manifest['arms']] if args.batch == 8 else [manifest['arms'][:4], manifest['arms'][4:]]
    if args.phase in ('pilot', 'quant'):
        for plan in manifest['inputs'][:1] if args.phase == 'pilot' else manifest['inputs']:
            debug = torch.load(plan['path'], weights_only=True, map_location='cpu')
            assert digest(plan['path']) == plan['sha256']
            clean, target = debug['latents'].float().unsqueeze(2), debug['actual_velocity'].float().unsqueeze(2)
            sigmas = [.25] if args.phase == 'pilot' else manifest['quant_sigmas']
            for sigma in sigmas:
                references = None
                for group in arm_groups:
                    intervention.arms = group
                    state = (clean + sigma * target).expand(len(group), -1, -1, -1, -1).contiguous()
                    tick = time.monotonic()
                    prediction = forward(state, sigma, plan['caption']).cpu()
                    if references is None:
                        references = prediction[0].clone()
                    for index, arm in enumerate(group):
                        error = prediction[index:index+1] - target
                        mse = float(error.square().mean())
                        row = dict(input=plan['label'], sigma=sigma,
                            model_sigma=float(torch.tensor(sigma, dtype=torch.bfloat16)), **arm, velocity_mse=mse,
                            clean_mse=sigma**2*mse, prediction_delta_mse=float((prediction[index]-references).square().mean()),
                            coarse_delta_rms=intervention.stats[index], seconds_per_batch=time.monotonic()-tick)
                        report['rows'].append(row)
                    if len(group) == 8:
                        torch.testing.assert_close(prediction[0], prediction[4], rtol=0, atol=0)
                    report.update(elapsed_seconds=time.monotonic()-started,
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                    save(report_path, report)
                    print('QUANTIFIED', plan['label'], sigma, report['rows'][-len(group):], flush=True)
            del debug, clean, target, state, prediction
    else:
        real_randn, real_mask = torch.randn, ops._prepare_padding_mask
        for case in manifest['cases']:
            noise = real_randn((1,64,1,64,64), device='cuda', dtype=torch.float32,
                               generator=torch.Generator(device='cuda').manual_seed(case['seed']))
            for group in arm_groups:
                intervention.arms = group
                count = len(group)
                offset, initial = 0, noise.expand(count, -1, -1, -1, -1)
                if args.resume_from is not None:
                    prior_manifest = json.loads((args.resume_from/'manifest.json').read_text(encoding='utf-8'))
                    for key in ('checkpoint_sha256','cases','steps','cfg','width','height','arms'):
                        if prior_manifest[key] != manifest[key]:
                            raise ValueError(f'Resume conditions differ: {key}')
                    candidates = sorted(args.resume_from.glob(f'trajectory_{case["label"]}_{group[0]["label"]}_s*.pt'))
                    if candidates:
                        prior = torch.load(candidates[-1], map_location='cpu', weights_only=True)
                        if (prior['checkpoint_sha256'] != manifest['checkpoint_sha256'] or prior['arms'] != group
                                or prior['seed'] != case['seed'] or prior['case'] != case['label']):
                            raise ValueError('Trajectory identity mismatch')
                        offset = int(prior['completed_steps'])
                        initial = prior['latents'].cuda()
                        if initial.shape != (count,64,1,64,64) or initial.dtype != torch.float32 or not torch.isfinite(initial).all():
                            raise ValueError('Invalid resume state')
                        if model.vae_latent_bridge.declaration.get('noise_output') != 'estimated_residual_v1':
                            raise ValueError('Resume requires state-estimated noise, without an initial-noise dependency')
                        print('RESUME_TRAJECTORY', case['label'], group[0]['label'], offset, flush=True)
                def shared_noise(*shape, **kwargs):
                    shape = shape[0] if len(shape) == 1 else shape
                    if tuple(shape) != tuple(noise.shape):
                        raise ValueError('Unexpected sampler random draw')
                    return initial.clone()
                def mask(batch, height, width, device, dtype):
                    return real_mask(count, height, width, device, dtype)
                def context(text):
                    return dict(prompt_embeds=streamed.context(text, count), t5_input_ids=None,
                                t5_attn_mask=None, source_mask=None)
                def progress(index, total_steps, latent, *_):
                    check_cancel(cancel_path)
                    completed = offset + index + 1
                    if index == 0 or completed % 10 == 0:
                        print('DENOISE', case['label'], group[0]['label'], completed, manifest['steps'],
                              'elapsed', round(time.monotonic()-started,1), flush=True)
                    if completed % 10 == 0:
                        torch.save(dict(completed_steps=completed, latents=latent.detach().cpu(),
                            checkpoint_sha256=manifest['checkpoint_sha256'], case=case['label'],
                            arms=group, seed=case['seed']),
                            args.output/f'trajectory_{case["label"]}_{group[0]["label"]}_s{completed:02d}.pt')
                    if count == 8:
                        torch.testing.assert_close(latent[0], latent[4], rtol=0, atol=0)
                if not 0 <= offset <= manifest['steps']:
                    raise ValueError('Invalid completed step count')
                scheduler = tail_scheduler(AnimaFlowMatchScheduler, manifest['steps'], offset)
                with patch.object(torch, 'randn', side_effect=shared_noise), \
                     patch.object(ops, '_prepare_padding_mask', side_effect=mask), \
                     torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    latent = (initial.clone() if offset == manifest['steps'] else
                        ops.sample_txt2img(model, scheduler, context(case['positive']),
                        context(case['negative']), 1024, 1024, manifest['steps'] - offset, manifest['cfg'],
                        torch.Generator(device='cuda').manual_seed(case['seed']), 'cuda', torch.bfloat16,
                        step_callback=progress, advanced_cfg={'cfg_schedule_type':'constant'}, spectrum_params={}))
                if not torch.isfinite(latent).all() or latent.shape != (count,64,1,64,64):
                    raise ValueError('Invalid generation')
                if count == 8:
                    torch.testing.assert_close(latent[0], latent[4], rtol=0, atol=0)
                for index, arm in enumerate(group):
                    destination = args.output / f'{case["label"]}_{arm["label"]}.pt'
                    if destination.exists():
                        raise ValueError('Refusing to overwrite a generation')
                    torch.save(latent[index:index+1].cpu(), destination)
                    report['rows'].append(dict(case=case['label'], **arm, latent=str(destination),
                        latent_rms=float(latent[index].float().square().mean().sqrt())))
                report.update(elapsed_seconds=time.monotonic()-started,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                save(report_path, report)
                print('GENERATED', case['label'], group[0]['label'], flush=True)
    intervention.close()
    report.update(complete=True, elapsed_seconds=time.monotonic()-started)
    save(report_path, report)
    save(args.output / f'run_after_{args.phase}.json', api('training/runs/184/status'))
    print('COMPLETE', args.phase, report['elapsed_seconds'], flush=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare','pilot','quant','generate'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--companion', type=Path)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--gpu-budget-gib', type=float, default=4.)
    parser.add_argument('--min-gpu-free-gib', type=float, default=6.)
    parser.add_argument('--resident', action='store_true')
    parser.add_argument('--batch', type=int, choices=[4,8], default=8)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('DRY RUN:', args.phase, args.output)
        return
    if args.phase == 'prepare':
        prepare(args)
    else:
        probe(args)


if __name__ == '__main__':
    main()
