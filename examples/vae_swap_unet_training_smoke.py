"""Opt-in real Anima U-Net generation, full backward/update and artifact reload."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'backend')]
os.environ['HF_HUB_OFFLINE'] = '1'

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--companion-model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), indent=2)); return
    if args.steps < 1 or min(args.width, args.height) < 32 or args.width % 32 or args.height % 32:
        raise ValueError('Generation dimensions must align to native Anima parent patches')
    from core.models.anima.anima_loader import load_anima_components, load_anima_dit
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.residual_unet import configure_training_topology
    from core.attention import AttentionMode
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from examples.vae_swap_token_lift_probe import PROMPTS, generate
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    components = load_anima_components(args.checkpoint, companion_path=args.companion_model,
        dit_dtype=torch.bfloat16, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        cond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            PROMPTS[0]['prompt'], device='cuda', dtype=torch.bfloat16)
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            '', device='cuda', dtype=torch.bfloat16)
    del encoder
    torch.cuda.empty_cache()
    x = torch.randn(1, 64, 1, 32, 32, device='cuda')
    clock = torch.tensor([.5], device='cuda')
    kwargs = dict(padding_mask=x.new_zeros(1, 1, 32, 32), target_input_ids=cond['t5_input_ids'],
        target_attention_mask=cond['t5_attn_mask'], source_attention_mask=cond['source_mask'])
    with torch.no_grad():
        expected = model(x, clock, cond['prompt_embeds'].float(), **kwargs)
    config = dict(training_method='full_finetune', dit_rewiring_mode='configure', learning_rate=1e-7)
    spec = configure_training_topology(model, config)
    if not spec.get('token_lift'):
        raise ValueError('This smoke requires a supported target-native parent-lift preset')
    with torch.no_grad():
        actual = model(x, clock, cond['prompt_embeds'].float(), **kwargs)
    report = dict(checkpoint=args.checkpoint, spec=spec, vae=components['vae_identity'],
        training_smoke='One synthetic 512px batch, full-model backward, SGD update; not a training-quality evaluation',
        initialization_mse=float((actual-expected).square().mean()),
        added_parameters=sum(p.numel() for p in model.token_lift_io.parameters()))
    assert report['initialization_mse'] < 1e-9
    print('PARITY', report['initialization_mse'], flush=True)
    noise = torch.randn(1, 64, 1, args.height//16, args.width//16,
        generator=torch.Generator().manual_seed(PROMPTS[0]['seed']))
    latent, stats = generate(model, noise, cond, uncond, args, 'production_unet')
    fine = (args.height//16)*(args.width//16)
    assert stats['block_tokens'] == [fine]*2+[fine//4]*24+[fine]*2
    torch.save(latent, output/'initial_latent.pt')
    report['generation'] = stats
    model.train().requires_grad_(True)
    model.local_refiner_training_mode = 'joint'
    model.enable_gradient_checkpointing()
    trainer = SimpleNamespace(transformer=model, config=config, learning_rate=1e-7, unet_lr=None,
        vae=components['vae'], vae_identity=components['declared_vae'], bundle_vae=True,
        arch=SimpleNamespace(name='anima'))
    adapter = AnimaFullParameterAdapter(trainer)
    optimizer = torch.optim.SGD(adapter.arch_param_groups(), foreach=False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prediction = model(x.to(torch.bfloat16), clock.to(torch.bfloat16), cond['prompt_embeds'], **kwargs)
        loss = (prediction.float()-torch.randn_like(prediction.float())).square().mean()
    loss.backward()
    report['gradients'] = {name: float(p.grad.float().norm()) for name, p in model.token_lift_io.named_parameters()}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in (*model.token_lift_io.parameters(), model.blocks[0].self_attn.q_proj.weight))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    model.disable_gradient_checkpointing()
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        updated = model(x.to(torch.bfloat16), clock.to(torch.bfloat16), cond['prompt_embeds'], **kwargs).float().cpu()
    model.cpu()
    path = adapter.write_checkpoint(1, 0, output/'full_update.safetensors')
    del adapter, trainer, optimizer, model, actual, expected, prediction, loss
    gc.collect()
    torch.cuda.empty_cache()
    restored = load_anima_dit(str(path), dtype=torch.bfloat16).cuda().eval()
    set_attention_backend(restored, 'sdpa', AttentionMode.INFERENCE)
    from core.models.anima.vae_alignment import split_passthrough_io
    split_passthrough_io(restored)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        reloaded = restored(x.to(torch.bfloat16), clock.to(torch.bfloat16), cond['prompt_embeds'], **kwargs).float().cpu()
    report['reload_mse'] = float((reloaded-updated).square().mean())
    report['saved_path'] = str(path)
    assert report['reload_mse'] < 1e-10
    del restored
    gc.collect()
    torch.cuda.empty_cache()
    vae = components['vae'].cuda().eval().requires_grad_(False)
    with torch.no_grad():
        vae_decode_latents(vae, latent.cuda())[0].save(output/'initial.png')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', report, flush=True)


if __name__ == '__main__':
    main()
