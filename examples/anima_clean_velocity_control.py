"""Opt-in paired native-clean continuation; never installs experimental weights."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


class LossControl:
    """Replace only the trainer's unreduced prediction MSE, inside one process."""
    def __init__(self, functional, sigma, mode, floor):
        self.functional, self.sigma = functional, sigma
        self.mode, self.floor, self.calls = mode, floor, 0

    def __getattr__(self, name):
        return getattr(self.functional, name)

    def mse_loss(self, prediction, target, *args, **kwargs):
        value = self.functional.mse_loss(prediction, target, *args, **kwargs)
        if kwargs.get('reduction') != 'none':
            return value
        self.calls += 1
        if self.calls != 1 or value.ndim != 4 or value.shape[0] != self.sigma.numel():
            raise ValueError('Expected exactly one native image prediction loss')
        self.clean_per_sample = value.detach().mean((1, 2, 3))
        weight = self.sigma.float().clamp_min(self.floor).reciprocal().square()
        self.weights = weight.detach()
        return value * weight[:, None, None, None] if self.mode == 'velocity' else value


def make_plan(updates, count, batch_size):
    import random
    rng = random.Random(817263)
    order, plan = [], []
    for update in range(updates):
        if len(order) < batch_size:
            cycle = list(range(count)); rng.shuffle(cycle); order.extend(cycle)
        indices, order = order[:batch_size], order[batch_size:]
        sigma = [(rng.random()+(update*batch_size+i) % 8)/8 for i in range(batch_size)]
        plan.append(dict(update=update+1, indices=indices, sigma=sigma,
                         null=[rng.random() < .1 for _ in indices], noise_seed=917263+update,
                         model_seed=2037000+update))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'output', 'artifacts'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=('clean', 'velocity'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    from urllib.request import urlopen
    with urlopen('http://127.0.0.1:8000/api/v1/training/active', timeout=15) as response:
        if json.load(response)['is_running']:
            raise RuntimeError('An active training run must stop cooperatively before this probe')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import bitsandbytes as bnb
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler, calculate_shift_anima
    from core.models.anima.checkpointing import configure
    from core.models.components.target_channel_io import predicts_clean
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import anima_ops
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from examples.anima_direct_native_support import fixture_trainer, context_on_device
    from examples.anima_probe_control import save_snapshot
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.mem_get_info()[0] < 30*2**30:
        raise RuntimeError('Require 30 GiB free before loading the paired probe')
    args.output.mkdir(parents=True, exist_ok=True); args.artifacts.mkdir(parents=True, exist_ok=True)
    if (args.output/'result.json').exists():
        raise FileExistsError('Preserve the existing arm result')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    for name, record in manifest['files'].items():
        if digest(record['copy']) != record['sha256']:
            raise ValueError('Source or fixture changed: '+name)
    config = manifest['config']
    floor, updates, batch_size = manifest['sigma_floor'], manifest['updates'], manifest['batch_size']
    if not 0 < floor < 1 or args.arm not in ('clean', 'velocity'):
        raise ValueError('Invalid loss control')
    plan = make_plan(updates, 8, batch_size)
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    save(args.output/'plan.json', plan)
    checkpoint = manifest['files']['checkpoint']['copy']
    components = load_anima_components(checkpoint, companion_path=manifest['companion'],
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae, encoder = components['transformer'], components['vae'], components['text_encoder']
    assert predicts_clean(model) and model.in_channels == model.out_channels == 64
    assert not hasattr(model.vae_latent_bridge, 'output_noise')
    assert len(model.blocks) == 28 and model.patch_spatial == 2
    fixtures = torch.load(manifest['files']['fixtures']['copy'], map_location='cpu', weights_only=True)
    contexts = torch.load(manifest['files']['contexts']['copy'], map_location='cpu', weights_only=True)
    assert len(fixtures) == 10 and all(row['clean'].shape == (1, 64, 64, 64) for row in fixtures)
    cases = manifest['generations']
    encoder.cuda().eval().requires_grad_(False)
    with torch.no_grad():
        for i, case in enumerate(cases):
            for part in ('positive', 'negative'):
                key = f'g{i}_{part}'
                encoded = ops.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
                    case[part], device='cuda', dtype=torch.bfloat16)
                contexts[key] = {k: v.cpu() for k, v in encoded.items()}
    encoder.cpu(); del components['text_encoder'], encoder; gc.collect(); torch.cuda.empty_cache()
    model.float().eval().requires_grad_(False).cuda(); vae.float().eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    report = dict(arm=args.arm, complete=False, source_step=manifest['source_step'],
        source_sha256=manifest['files']['checkpoint']['sha256'], plan_sha256=plan_hash,
        sigma_floor=floor, weight_cap=1/floor**2, updates=updates, batch_size=batch_size,
        data='8 fixed general training images; 2 disjoint validation images; cached native codec latents',
        architecture='Anima flat ssDiT28, D2048, patch2, N1024 at1024square; native clean64; no output R/U-Net/refiner',
        vae='Qwen2.1 C64 W/H16; normalized native state[B,64,1,64,64]',
        precision='FP32 weights, BF16 training/inference; FP32 loss/state/CFG/Euler/VAE',
        objective='MSE(q,z)' if args.arm == 'clean' else 'mean_i MSE(q_i,z_i)/max(sigma_i,1/64)^2',
        weighting_normalized=False, production_promoted=False, training=[], evaluations={}, generations={})

    @torch.no_grad()
    def generate(label):
        model.eval(); set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
        rows = []
        for i, case in enumerate(cases):
            c = context_on_device(contexts[f'g{i}_positive'], torch.bfloat16)
            u = context_on_device(contexts[f'g{i}_negative'], torch.bfloat16)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = ops.sample_txt2img(model, AnimaFlowMatchScheduler(), c, u, 1024, 1024,
                    40, 3.5, torch.Generator(device='cuda').manual_seed(611809507), 'cuda',
                    torch.bfloat16, advanced_cfg={'cfg_schedule_type': 'constant'}, spectrum_params={})
            assert latent.shape == (1, 64, 1, 64, 64) and torch.isfinite(latent).all()
            stem = label+'_'+case['label']
            torch.save(latent.cpu(), args.output/(stem+'.pt'))
            vae.cuda()
            ops.vae_decode_latents(vae, latent.float())[0].convert('RGB').save(args.output/(stem+'.png'))
            vae.cpu(); torch.cuda.empty_cache()
            rows.append(dict(case, file=str(args.output/(stem+'.png')), seed=611809507, steps=40,
                cfg=3.5, shift=float(calculate_shift_anima(4096))))
            print('GENERATED', args.arm, stem, flush=True)
        report['generations'][label] = rows

    @torch.no_grad()
    def evaluate(label):
        model.eval(); set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
        result = []
        for case in fixtures[8:]:
            clean = case['clean'].cuda().to(torch.bfloat16)
            context = context_on_device(contexts[case['label']], torch.bfloat16)
            for sigma in (0., 1e-5, 1/128, 1/64, .03125, .0625, .125, .25, .5, .95):
                errors = []
                for seed in (911001, 911002):
                    generator = torch.Generator(device='cuda').manual_seed(seed)
                    noise = torch.randn(clean.shape, device='cuda', dtype=torch.bfloat16, generator=generator)
                    t = torch.tensor([sigma], device='cuda', dtype=torch.bfloat16)
                    state = ((1-t[:, None, None, None])*clean+t[:, None, None, None]*noise)[:, :, None]
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        q = model(x=state, timesteps=t, context=context['prompt_embeds'],
                            padding_mask=torch.zeros(1, 1, 64, 64, device='cuda'),
                            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
                            source_attention_mask=context['source_mask'], return_clean_prediction=True)
                    errors.append(float((q[:, :, 0].float()-clean.float()).square().mean()))
                error = sum(errors)/len(errors)
                actual_sigma = float(t[0])
                result.append(dict(case=case['label'], sigma=actual_sigma, clean_mse=error,
                    capped_velocity_equivalent_mse=error/max(actual_sigma, floor)**2,
                    velocity_equivalent_mse=error/actual_sigma**2 if actual_sigma else None))
        report['evaluations'][label] = result
        save(args.output/'result.json', report)
        print('EVALUATED', args.arm, label, flush=True)

    generate('initial'); evaluate('initial')
    trainer = fixture_trainer(model, vae, config)
    trainer.vae_identity, trainer.bundle_vae = components['declared_vae'], True
    del components; gc.collect()
    model.requires_grad_(True).train()
    adapter = AnimaFullParameterAdapter(trainer)
    optimizer = bnb.optim.AdamW8bit(adapter.arch_param_groups(), lr=config['learning_rate'],
        betas=(config['optimizer_beta1'], config['optimizer_beta2']), eps=config['optimizer_epsilon'],
        weight_decay=config['optimizer_weight_decay'])

    class Restore(BaseTrainer):
        def setup_trainable_parameters(self): raise AssertionError('Restore only')
        def save_checkpoint(self, *a, **k): raise AssertionError('Restore only')
        def load_checkpoint(self, *a, **k): raise AssertionError('Restore only')

    owner = Restore.__new__(Restore); owner.__dict__.update(vars(trainer))
    owner._build_ema_param_name_map = lambda: {id(p): 'transformer.'+n for n, p in model.named_parameters()}
    saved = torch.load(manifest['files']['optimizer']['copy'], map_location='cpu', weights_only=False)
    assert owner._load_one_optimizer_state(optimizer, saved, 'paired loss control')
    by_name = {name: saved['state'][key] for names, group in zip(saved['_sushi_param_names'], saved['param_groups'])
               for name, key in zip(names, group['params']) if key in saved['state']}
    kept, elements = 0, 0
    for name, parameter in model.named_parameters():
        previous = by_name.get('transformer.'+name)
        if previous is None: continue
        kept += 1
        for key, value in previous.items():
            actual = optimizer.state[parameter][key]
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(), actual.cpu()), (name, key)
                elements += value.numel()
            else: assert value == actual
    assert kept == len(by_name)
    report['optimizer_restore'] = dict(states=kept, elements=elements, bit_identical=True)
    del saved, by_name; gc.collect(); torch.cuda.empty_cache()
    # Keep continuation rates, not a second warmup or the restored group's schedule metadata.
    expected_rates = {g['name']: g['lr'] for g in adapter.arch_param_groups()}
    for group in optimizer.param_groups: group['lr'] = expected_rates[group['name']]
    report['learning_rates'] = expected_rates
    model.enable_gradient_checkpointing(); configure(model, config)
    clipper = FusedGradClipper(config['fused_grad_clip_factor'], config['fused_grad_clip_warmup_steps'])
    clipper.name_parameters({id(p): n for n, p in model.named_parameters()})
    started = time.monotonic()
    for item in plan:
        update = item['update']
        model.train(); set_attention_backend(model, 'sdpa', AttentionMode.TRAINING)
        chosen = [fixtures[i] for i in item['indices']]
        clean = torch.cat([row['clean'] for row in chosen]).cuda()
        keys = ['' if null else row['label'] for row, null in zip(chosen, item['null'])]
        context = {key: torch.cat([contexts[label][key] for label in keys]) for key in contexts[keys[0]]}
        sigma = torch.tensor(item['sigma'], device='cuda', dtype=torch.bfloat16)
        trainer._active_mnt_noise = torch.randn(clean.shape, device='cuda', dtype=torch.bfloat16,
            generator=torch.Generator(device='cuda').manual_seed(item['noise_seed']))
        torch.manual_seed(item['model_seed']); torch.cuda.manual_seed_all(item['model_seed'])
        optimizer.zero_grad(set_to_none=True)
        controller = LossControl(anima_ops.F, sigma, args.arm, floor)
        with patch.object(anima_ops, 'F', controller):
            loss, _, _ = anima_ops.train_step(trainer, clean, context['prompt_embeds'], context, timesteps=sigma)
        assert controller.calls == 1 and torch.isfinite(loss)
        loss.backward()
        assert model.vae_latent_bridge.output_time.grad is not None
        for group in optimizer.param_groups:
            for parameter in group['params']: clipper.clip(parameter, optimizer)
        clipping = clipper.take_step_summary()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        row = dict(update=update, clean_mse=float(controller.clean_per_sample.mean()), loss=float(loss.detach()),
            sigma=sigma.tolist(), grad_norm=float(norm), global_clipped=bool(norm > config['max_grad_norm']),
            elapsed=time.monotonic()-started, per_parameter_clipping=clipping)
        if update in (1, 250, updates):
            row['noise_sha256'] = hashlib.sha256(
                trainer._active_mnt_noise.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        report['training'].append(row)
        if update % 25 == 0 or update == 1:
            save(args.output/'result.json', report)
            print('UPDATE', args.arm, update, 'loss', row['loss'], 'clean', row['clean_mse'],
                  'norm', row['grad_norm'], 'elapsed', round(row['elapsed'], 1), flush=True)
        if update in (250, updates):
            generate(f'u{update:05d}'); evaluate(f'u{update:05d}')
            for entry in ('run184-loss-control-20261019', 'run184-loss-control-weights-20261019'):
                import subprocess
                subprocess.run([sys.executable, str(root/'tools/probe_inventory.py'), 'refresh', '--id', entry], check=True)
        if (args.output.parent/'pause.request.json').exists():
            report['paused_at_update'] = update; break
    model.eval()
    snapshot = save_snapshot(args.artifacts, model, optimizer, update=update,
        source_sha256=report['source_sha256'], extra=dict(arm=args.arm, plan_sha256=plan_hash,
        clipper_seen={n: clipper._seen.get(id(p), 0) for n, p in model.named_parameters()},
        clipper_scale={n: clipper._scale[id(p)].cpu() for n, p in model.named_parameters() if id(p) in clipper._scale}))
    report.update(snapshot=snapshot, completed_updates=update, complete=update == updates,
        elapsed_seconds=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    assert digest(checkpoint) == report['source_sha256']
    save(args.output/'result.json', report)
    print('COMPLETE', args.arm, update, flush=True)


if __name__ == '__main__':
    main()
