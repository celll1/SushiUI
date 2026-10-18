"""Opt-in copied-checkpoint migration: native64 IO, no bridge/R, shared DiT untouched."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'optimizer', 'state', 'companion', 'params', 'cases', 'output', 'artifact-dir'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--ridge', type=float, default=.01)
    parser.add_argument('--reuse-captures', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from PIL import Image
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.native_io_conversion import convert, migrate_optimizer, output_features, RidgeProjection
    from core.models.anima.partition_global import AnimaPartitionGlobalAdapter
    from core.models.components.native_codec_io import declaration, restore_codec
    from core.training.base_trainer import BaseTrainer
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.image_preprocessing import flatten_to_rgb
    from core.models.anima import anima_pipeline_ops as ops
    from examples.anima_direct_native_support import (
        digest, shared_digest, forward, evaluate, generate, save_json, fixture_trainer)
    from types import SimpleNamespace
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    destination = args.artifact_dir/'native64_step_133852.safetensors'
    if destination.exists():
        raise ValueError('Never overwrite a completed migration artifact')
    config = json.loads(args.params.read_text(encoding='utf-8-sig'))
    selection = json.loads(args.cases.read_text(encoding='utf-8'))
    source_state = json.loads(args.state.read_text(encoding='utf-8'))
    if source_state['global_step'] != 133852 or source_state.get('occurrence_gradients'):
        raise ValueError('This control requires the completed133852 optimizer boundary')
    report = dict(source=str(args.checkpoint), source_sha256=digest(args.checkpoint), source_step=133852,
        source_optimizer_sha256=digest(args.optimizer), source_state_sha256=digest(args.state),
        ridge=args.ridge, architecture='Anima flat28 / patch2 / N1024 D2048 / native64 / no bridge, R, refiner or U-Net',
        vae='Qwen2.1 VAE64ch, W/H16x, native normalized state [B,64,1,H/16,W/16]', evaluations={}, generations={})
    previous = json.loads((args.output/'migration.json').read_text()) if args.reuse_captures else None
    if previous is not None:
        assert previous['source_sha256'] == report['source_sha256'] and not previous.get('complete')
        report.update(evaluations=previous['evaluations'], generations=previous['generations'], reused_pilot_captures=True)
    save_json(args.output/'migration.json', report)
    c = load_anima_components(str(args.checkpoint), companion_path=str(args.companion),
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae, encoder = c['transformer'], c['vae'], c['text_encoder']
    model.float().eval().requires_grad_(False)
    vae.float().eval().requires_grad_(False)
    report['shared_sha256_before'] = shared_digest(model)
    if previous is not None:
        assert report['shared_sha256_before'] == previous['shared_sha256_before']
    all_cases = selection['calibration']+selection['heldout']
    contexts = {}
    encoder.cuda().eval().requires_grad_(False)
    texts = {'': '', **{case['label']: case['caption'] for case in all_cases+selection['generations']}}
    with torch.no_grad():
        for key, text in texts.items():
            result = ops.encode_prompt(encoder, c['tokenizer'], c['t5_tokenizer'], text, device='cuda', dtype=torch.bfloat16)
            contexts[key] = {k: v.cpu() for k, v in result.items()}
    encoder.cpu(); del c['text_encoder'], encoder; gc.collect(); torch.cuda.empty_cache()
    if not args.reuse_captures:
        torch.save(contexts, args.output/'contexts.pt')
    trainer = fixture_trainer(model, vae, config)
    if args.reuse_captures:
        fixtures = torch.load(args.output/'fixtures.pt', map_location='cpu', weights_only=True)
        assert [{k:v for k,v in row.items() if k!='clean'} for row in fixtures] == all_cases
        cached = torch.load(args.output/'contexts.pt', map_location='cpu', weights_only=True)
        assert all(torch.equal(v,cached[key][k]) for key,row in contexts.items() for k,v in row.items())
    else:
        fixtures = []
        vae.cuda()
        with torch.no_grad():
            for i, case in enumerate(all_cases):
                if case['rating'] != 'general' or digest(case['path']) != case['source_sha256']:
                    raise ValueError('Calibration selection no longer matches audited general-rated source')
                torch.manual_seed(611809508+i)
                with Image.open(case['path']) as im:
                    if min(im.size) < 1024:raise ValueError('Calibration refuses tiny-image upscaling')
                    flatten_to_rgb(im).resize((1024, 1024), Image.Resampling.LANCZOS).save(args.output/f'{case["label"]}_teacher.png')
                    clean = BaseTrainer.encode_image(trainer, im, target_width=1024, target_height=1024, bucket_strategy='resize')
                assert clean.shape == (1,64,64,64)
                ops.vae_decode_latents(vae, clean.float().cuda())[0].convert('RGB').save(args.output/f'{case["label"]}_vae.png')
                fixtures.append(dict(case, clean=clean.cpu()))
                print('ENCODED', case['label'], flush=True)
        vae.cpu(); torch.cuda.empty_cache()
        torch.save(fixtures, args.output/'fixtures.pt')
    heldout = fixtures[len(selection['calibration']):]
    model.cuda(); set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    if not args.reuse_captures:
        report['evaluations']['before'] = evaluate(model, vae, heldout, contexts, args.output, 'before')
        for bf16 in (False, True):
            name = 'before_bf16' if bf16 else 'before_fp32'
            report['generations'][name] = generate(model, vae, selection['generations'], contexts, args.output, name, production_bf16=bf16)
    save_json(args.output/'migration.json', report)
    incoming, global_fit = RidgeProjection(), RidgeProjection()
    captured, records = {}, []
    cached_records = torch.load(args.output/'distillation.pt',map_location='cpu',weights_only=True) if args.reuse_captures else None
    handle = model.x_embedder.register_forward_hook(lambda module, inputs, output: captured.update(embedding=output.detach()))
    global_adapter = getattr(model, 'anima_partition_global_adapter', None)
    with torch.no_grad():
        for i, case in enumerate(fixtures[:len(selection['calibration'])]):
            clean = case['clean'].float().cuda()[:, :, None]
            for j, sigma in enumerate((.0625, .125, .25, .5, .8, 1.)):
                noise = torch.randn(clean.shape, device='cuda', generator=torch.Generator(device='cuda').manual_seed(41791+i*100+j))
                state = (1-sigma)*clean+sigma*noise
                pad = torch.zeros(1,1,1,64,64,device='cuda')
                packed = model.x_embedder.proj[0](torch.cat((state,pad),1))[..., :-4]
                predictions = {}
                for key in (case['label'], ''):
                    index = i*6+j
                    if cached_records is not None:
                        record = cached_records[index]
                        assert record['label'] == case['label'] and record['sigma'] == sigma
                        assert torch.equal(record['state'],state.cpu())
                        if key:
                            forward(model,state,sigma,contexts[key])
                        predictions[key] = record['predictions'][key]
                    else:
                        predictions[key] = forward(model, state, sigma, contexts[key]).cpu()
                    if key:
                        incoming.add(packed, captured['embedding'])
                if global_adapter is not None:
                    mapped = model.vae_latent_bridge.flow_state(state[:, :, 0], torch.tensor([sigma], device='cuda'))[:, :, None]
                    old_grid = global_adapter._features(mapped)
                    grid = AnimaPartitionGlobalAdapter._features(SimpleNamespace(latent_channels=64), state)
                    targets = torch.cat([getattr(global_adapter, k)(old_grid) for k in ('key','value','query')], -1)
                    global_fit.add(grid, targets)
                records.append(dict(label=case['label'], sigma=sigma, state=state.cpu(), predictions=predictions))
            print('CAPTURED_TEACHER', case['label'], flush=True)
    handle.remove(); captured.clear()
    torch.save(records, args.output/'distillation.pt')
    mask_weight = model.x_embedder.proj[1].weight[:, -4:].detach().clone()
    input_weight = incoming.finish(args.ridge).float()
    receipt = convert(model)
    with torch.no_grad():
        model.x_embedder.proj[1].weight.copy_(torch.cat((input_weight, mask_weight), 1))
        if global_adapter is not None:
            weights = global_fit.finish(args.ridge).float().chunk(3, dim=0)
            for key, value in zip(('key','value','query'), weights):getattr(model.anima_partition_global_adapter,key).weight.copy_(value)
    del incoming, global_fit, global_adapter, input_weight
    outgoing = RidgeProjection()
    handle = model.final_layer.linear.register_forward_pre_hook(lambda module, inputs: captured.update(features=inputs[0].detach()))
    with torch.no_grad():
        for record in records:
            for key, target in record['predictions'].items():
                forward(model, record['state'].cuda(), record['sigma'], contexts[key])
                outgoing.add(captured['features'], output_features(target.cuda()))
        model.final_layer.linear.weight.copy_(outgoing.finish(args.ridge).float())
    handle.remove(); captured.clear(); del outgoing, records
    vae, resolved = restore_codec(vae, c['declared_vae'], declaration(model))
    trainer.vae = vae; trainer.vae_identity = resolved; trainer.bundle_vae = True
    report['conversion'] = receipt
    report['evaluations']['converted'] = evaluate(model, vae, heldout, contexts, args.output, 'converted')
    for bf16 in (False, True):
        name = 'converted_bf16' if bf16 else 'converted_fp32'
        report['generations'][name] = generate(model, vae, selection['generations'], contexts, args.output, name, production_bf16=bf16)
    native = torch.randn(1,64,1,48,80,device='cuda')
    with torch.no_grad():assert forward(model,native,.5,contexts['']).shape == native.shape
    model.cpu(); gc.collect(); torch.cuda.empty_cache()
    report['shared_sha256_after'] = shared_digest(model)
    assert report['shared_sha256_after'] == report['shared_sha256_before']
    saved = AnimaFullParameterAdapter(trainer).write_checkpoint(133852, source_state['epoch'], destination)
    report['checkpoint'] = str(saved); report['checkpoint_sha256'] = digest(saved)
    payload = torch.load(args.optimizer, map_location='cpu', weights_only=False)
    converted, report['optimizer_migration'] = migrate_optimizer(payload)
    optimizer_path = Path(str(saved).replace('.safetensors', '_optimizer.pt'))
    torch.save(converted, optimizer_path); del payload, converted; gc.collect()
    state_path = Path(str(saved).replace('.safetensors', '_state.json'))
    shutil.copy2(args.state, state_path)
    report.update(optimizer=str(optimizer_path), optimizer_sha256=digest(optimizer_path),
        state=str(state_path), state_sha256=digest(state_path), complete=True)
    assert report['state_sha256'] == report['source_state_sha256']
    assert digest(args.checkpoint) == report['source_sha256']
    save_json(args.output/'migration.json', report)
    print('COMPLETE', args.output, flush=True)


if __name__ == '__main__':main()
