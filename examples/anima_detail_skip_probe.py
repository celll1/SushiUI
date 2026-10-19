"""Offline acceptance of an additive detail-gate migration; never changes a run."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
from types import SimpleNamespace
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'backend')]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def append_candidate(source, destination, model):
    """Retain the original tensor payload; add only the declared zero gates."""
    import torch
    from core.rewiring.spec import checkpoint_metadata
    with source.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(length))
        prefix = 'net.' if 'net.x_embedder.proj.1.weight' in header else ''
        metadata = header['__metadata__']
        metadata.update(checkpoint_metadata(model._residual_unet_spec))
        for key in ('sushi.hybrid.initialization', 'sushi.hybrid.initialization_sha256'):
            metadata.pop(key, None)
        offset = max(value['data_offsets'][1] for key, value in header.items() if key != '__metadata__')
        payloads = []
        for name, value in model.rewiring_detail_gates.state_dict().items():
            if value.dtype != torch.float32 or torch.count_nonzero(value):
                raise ValueError('Acceptance artifact must contain pristine FP32 identity gates')
            key = prefix + 'rewiring_detail_gates.' + name
            if key in header:
                raise ValueError('Source already contains detail gates')
            payload = value.detach().cpu().numpy().tobytes()
            header[key] = dict(dtype='F32', shape=list(value.shape), data_offsets=[offset, offset + len(payload)])
            offset += len(payload)
            payloads.append(payload)
        encoded = json.dumps(header, separators=(',', ':')).encode()
        encoded += b' ' * (-len(encoded) % 8)
        with destination.open('xb') as target:
            target.write(struct.pack('<Q', len(encoded))); target.write(encoded)
            shutil.copyfileobj(stream, target, 8 * 1024**2)
            for payload in payloads:
                target.write(payload)
    return digest(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'contexts', 'cases', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    with urlopen('http://127.0.0.1:8000/api/v1/training/active', timeout=20) as stream:
        if json.load(stream)['is_running']:
            raise RuntimeError('Do not start GPU acceptance while training is active')
    import torch
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.attention import AttentionMode
    from core.models.common.vae_source import load_declared_latent_io
    from core.models.components.spatial_swap import restored_image_codec
    from core.models.anima.residual_unet import configure_training_topology
    from core.models.anima.vae_alignment import split_passthrough_io
    from core.rewiring.detail_gate import DetailGate
    from core.rewiring.transition import prepare_optimizer
    from core.training.base_trainer import BaseTrainer
    from examples.anima_direct_native_support import context_on_device
    if torch.cuda.mem_get_info()[0] < 30 * 2**30:
        raise RuntimeError('Acceptance requires at least 30 GiB free VRAM')
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    for item in manifest['files'].values():
        assert digest(item['copy']) == item['sha256']
    source = Path(manifest['files']['checkpoint']['copy'])
    model = load_anima_dit(str(source), dtype=torch.float32).cuda().eval().requires_grad_(False)
    assert model.in_channels == model.out_channels == 80
    assert model.vae_latent_bridge.declaration.get('output_prediction', 'velocity') == 'velocity'
    assert not hasattr(model, 'latent_detail_refiner')
    set_attention_backend(model, 'native', AttentionMode.INFERENCE)
    resolved = load_declared_latent_io(str(source), arch='anima')
    vae, _ = restored_image_codec(resolved.load_module(torch_dtype=torch.float32), resolved,
                                  model.vae_latent_bridge.declaration)
    vae.eval().requires_grad_(False)
    contexts = torch.load(args.contexts, map_location='cpu', weights_only=True)
    cases = json.loads(args.cases.read_text(encoding='utf-8'))
    report = dict(complete=False, source_step=manifest['source_step'], source_sha256=digest(source),
        architecture='Anima D2048; internal80; 6F16C6F+SDXL-like; N4096/1024/4096 at1024square',
        vae='Qwen2.1 C64; native normalized diffusion[B,64,1,64,64]; W/H stride16',
        prediction='Unchanged velocity head, bridge and estimated-noise R; unweighted velocity loss',
        generation='FP32 weights/state/CFG/Euler/VAE; BF16 autocast; native SDPA; Euler40; constant CFG3.5',
        results={}, limitations=['Synthetic backward checks do not measure trained image quality.'])
    def flush():
        save(args.output / 'report.json', report)

    @torch.no_grad()
    def generate(label):
        rows = []
        for case in cases:
            c, u = [context_on_device(contexts[case[key]], torch.bfloat16) for key in ('positive', 'negative')]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = ops.sample_txt2img(model, AnimaFlowMatchScheduler(), c, u, 1024, 1024, 40, 3.5,
                    torch.Generator(device='cuda').manual_seed(case['seed']), 'cuda', torch.bfloat16,
                    advanced_cfg={'cfg_schedule_type': 'constant'}, spectrum_params={})
            assert latent.shape == (1, 64, 1, 64, 64) and torch.isfinite(latent).all()
            torch.save(latent.cpu(), args.output / f'{label}_{case["label"]}.pt')
            vae.cuda()
            ops.vae_decode_latents(vae, latent.float())[0].convert('RGB').save(args.output / f'{label}_{case["label"]}.png')
            vae.cpu(); torch.cuda.empty_cache()
            row = dict(case)
            if label != 'before':
                baseline = torch.load(args.output / f'before_{case["label"]}.pt', weights_only=True)
                row['latent_mse'] = float((latent.cpu() - baseline).square().mean())
                row['max_abs'] = float((latent.cpu() - baseline).abs().max())
                assert row['latent_mse'] == 0
            rows.append(row)
            print('GENERATED', label, case['label'], row.get('latent_mse'), flush=True)
        report['results'][label] = rows; flush()

    generate('before')
    original = dict(model.named_parameters())
    target = dict(model._residual_unet_spec, detail_skip='adaptive_parent_v1')
    config = dict(manifest['source_config'], training_method='full_finetune', dit_structure_transition=True,
                  dit_rewiring_mode='configure', dit_rewiring_spec=target)
    configure_training_topology(model, config, resuming=True)
    assert all(dict(model.named_parameters())[name] is parameter for name, parameter in original.items()
               if not name.startswith(('rewiring_modules.', 'token_lift_io.', 'parent_token_io.', 'rewiring_preservation.')))
    report['transition'] = model._dit_structure_transition
    report['target_spec'] = model._residual_unet_spec
    generate('gated')
    candidate = args.output / 'candidate.safetensors'
    report['candidate_sha256'] = append_candidate(source, candidate, model)
    report['candidate'] = str(candidate)
    del original, model
    gc.collect(); torch.cuda.empty_cache()
    model = load_anima_dit(str(candidate), dtype=torch.float32).cuda().eval().requires_grad_(False)
    set_attention_backend(model, 'native', AttentionMode.INFERENCE)
    generate('reloaded')
    split_passthrough_io(model)
    # Use the actual named-state path after restoring the training IO layout.
    saved = torch.load(manifest['files']['optimizer']['copy'], map_location='cpu', weights_only=False)
    assert '_sushi_param_names' in saved and saved['_sushi_opt_class'] == 'AdamW8bit'
    live = {'transformer.' + n: p for n, p in model.named_parameters()}
    model.requires_grad_(False)
    groups, active = [], set()
    for names, group in zip(saved['_sushi_param_names'], saved['param_groups']):
        parameters = [live[name] for name in names]
        for p in parameters:
            p.requires_grad_(True); active.add(id(p))
        groups.append(dict(group, params=parameters))
    extra = list(model.rewiring_detail_gates.parameters())
    for p in extra:
        p.requires_grad_(True)
    groups.append(dict(params=extra, lr=config['learning_rate']))
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(groups, lr=config['learning_rate'])
    trainer = SimpleNamespace(transformer=model, device='cuda', log_prefix='[DetailGateProbe]')
    model._dit_structure_transition = report['transition']
    trainer._build_ema_param_name_map = lambda: {id(p): 'transformer.' + n for n, p in model.named_parameters()}
    trainer._optimizer_state_entry_fits_param = BaseTrainer._optimizer_state_entry_fits_param
    prepared = prepare_optimizer(trainer, [optimizer], [saved])[0]
    names = [[trainer._build_ema_param_name_map()[id(p)] for p in group['params']] for group in optimizer.param_groups]
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer, optimizer, prepared,
        prepared['_sushi_param_names'], names, 'source')
    checked = 0
    for names_before, group in zip(saved['_sushi_param_names'], saved['param_groups']):
        for name, key in zip(names_before, group['params']):
            if key not in saved['state']:
                continue
            restored = optimizer.state[live[name]]
            for state_name, expected in saved['state'][key].items():
                actual = restored[state_name]
                if torch.is_tensor(expected):
                    assert torch.equal(actual.cpu(), expected)
                else:
                    assert actual == expected
            checked += 1
    assert checked and all(not optimizer.state[p] for p in extra)
    report['optimizer_restored'] = dict(bit_identical_records=checked, fresh_gate_parameters=sum(p.numel() for p in extra))
    del saved, prepared
    gc.collect(); torch.cuda.empty_cache()
    model.train(); model.enable_gradient_checkpointing(cpu_offload=True)
    context = context_on_device(contexts[cases[0]['positive']], torch.bfloat16)
    losses, gradients = [], []
    for index in range(2):
        optimizer.zero_grad(set_to_none=True)
        state = torch.randn((1, 64, 1, 16, 16), device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(x=state, timesteps=torch.tensor([.25], device='cuda'), context=context['prompt_embeds'],
                padding_mask=torch.zeros(1, 1, 16, 16, device='cuda'), target_input_ids=context['t5_input_ids'],
                target_attention_mask=context['t5_attn_mask'], source_attention_mask=context['source_mask'])
            loss = output.float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0 for p in extra)
        gradients.append([p.grad.detach().cpu().tolist() for p in extra])
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        assert torch.isfinite(norm)
        optimizer.step(); losses.append(float(loss.detach()))
        print('CANARY_UPDATE', index, losses[-1], flush=True)
    report['canary'] = dict(losses=losses, gate_gradients=gradients,
        learned_coefficients=[p.detach().cpu().tolist() for p in extra], excluded_from_production=True)
    assert all(torch.count_nonzero(p) for p in extra)
    report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    report['complete'] = True; flush()
    print('DETAIL_SKIP_GPU_ACCEPTED', flush=True)


if __name__ == '__main__':
    main()
