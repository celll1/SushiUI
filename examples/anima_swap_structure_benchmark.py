"""Opt-in isolated Anima native / ND swap / parent U-Net / hybrid GPU benchmark."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

CASES = ('original', 'swap_nd', 'unet', 'hybrid', 'swap_coarse_reference')


def summary(values):
    ordered = sorted(values)
    quartiles = statistics.quantiles(ordered, n=4, method='inclusive')
    return dict(median=statistics.median(ordered), mean=statistics.mean(ordered),
                minimum=min(ordered), maximum=max(ordered), q25=quartiles[0], q75=quartiles[2])


def measure(function, *, warmup, iterations, events=False):
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for index in range(warmup):
        result = function(None)
        torch.cuda.synchronize()
        if not math.isfinite(result):
            raise ValueError('Nonfinite warmup loss/output')
    startup_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples, stages = [], []
    baseline = torch.cuda.memory_allocated()
    for index in range(iterations):
        markers = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if events else None
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function(markers)
        torch.cuda.synchronize()
        samples.append(time.perf_counter()-start)
        if not math.isfinite(result):
            raise ValueError('Nonfinite measured loss/output')
        if markers:
            stages.append([markers[i].elapsed_time(markers[i+1])/1000 for i in range(3)])
    steady_peak = torch.cuda.max_memory_allocated()
    return dict(seconds=summary(samples), iterations_per_second=1/statistics.median(samples),
        baseline_allocated_bytes=baseline, startup_peak_allocated_bytes=startup_peak,
        steady_peak_allocated_bytes=steady_peak, peak_allocated_bytes=max(startup_peak, steady_peak),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), samples_seconds=samples,
        cuda_stage_seconds=None if not stages else {
            name: summary([row[i] for row in stages])
            for i, name in enumerate(('forward_loss', 'backward', 'clip_optimizer'))})


def cell(args):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.residual_unet import configure_training_topology, restore_topology
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.training.local_refiner import detach
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.optimizer_factory import OptimizerFactory
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = args.original if args.case == 'original' else args.swap
    print('LOAD', args.case, 'batch', args.batch, flush=True)
    model = load_anima_dit(checkpoint, dtype=torch.bfloat16)
    detach(SimpleNamespace(), model)
    restore_topology(model, None)
    if args.case in ('swap_nd', 'unet', 'hybrid'):
        spec = configure_training_topology(model,
            dict(training_method='full_finetune', dit_rewiring_mode='configure', latent_refiner='off'))
        if spec.get('token_lift') != 'anima_parent_2x2_v1':
            raise ValueError('Benchmark requires the validated Anima v2/Qwen parent lift')
        if args.case == 'swap_nd':
            spec = dict(spec, regions=[])
        elif args.case == 'hybrid':
            spec = default_hybrid_spec(spec, {'main': model.model_channels})
        restore_topology(model, spec)
    if model.model_channels != 2048 or len(model.blocks) != 28:
        raise ValueError('Expected official Anima width/block count')
    if getattr(model, 'rewiring_preservation', None) is not None:
        raise ValueError('Benchmark must not replay a fine teacher')
    model.to(dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    inference_dtypes = {str(dtype): sum(p.numel() for p in model.parameters() if p.dtype == dtype)
                        for dtype in {p.dtype for p in model.parameters()}}
    if set(inference_dtypes) != {'torch.bfloat16'}:
        raise ValueError(f'Inference weight precision is not uniform: {inference_dtypes}')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    cached = torch.load(args.conditioning, weights_only=True, map_location='cpu')
    def conditioning(prefix):
        return {key: cached[prefix+'_'+key].repeat_interleave(args.batch, 0).cuda()
                for key in ('prompt_embeds', 't5_input_ids', 't5_attn_mask', 'source_mask')}
    cond, uncond = conditioning('portrait'), conditioning('uncond')
    native = args.case == 'original'
    scale, channels = (8, 16) if native else (16, 64)
    height, width = args.height//scale, args.width//scale
    generator = torch.Generator().manual_seed(731)
    clean = torch.randn(args.batch, channels, 1, height, width, generator=generator).cuda()
    noise = torch.randn(clean.shape, generator=generator).cuda()
    state, target = ((clean+noise)*.5).bfloat16(), noise-clean
    clock = torch.full((args.batch,), .5, dtype=torch.bfloat16, device='cuda')
    mask = torch.zeros(args.batch, 1, height, width, device='cuda', dtype=torch.bfloat16)
    def predict(context):
        return model(state, clock, context['prompt_embeds'], padding_mask=mask,
            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
            source_attention_mask=context['source_mask'])
    fine = (args.height//16)*(args.width//16)
    expected = ([fine]*28 if args.case in ('original', 'swap_nd') else [fine//4]*28
                if args.case == 'swap_coarse_reference' else [fine]*2+[fine//4]*24+[fine]*2)
    observed = []
    handles = [block.register_forward_pre_hook(lambda _, values: observed.append(values[0].shape[2]*values[0].shape[3]))
               for block in model.blocks]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        check = predict(cond)
        assert check.shape == state.shape and torch.isfinite(check).all()
    del check
    for handle in handles:
        handle.remove()
    if observed != expected:
        raise ValueError(f'Unexpected token schedule: {observed}')
    del cached
    report = dict(case=args.case, batch=args.batch, width=args.width, height=args.height,
        native_latent_shape=list(state.shape), block_tokens=observed, hidden_width=model.model_channels,
        parameters=sum(p.numel() for p in model.parameters()),
        hybrid_parameters=sum(p.numel() for n,p in model.named_parameters() if n.startswith('rewiring_modules.')),
        inference_model_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
        inference_parameter_dtypes=inference_dtypes,
        gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
        dtype='Inference BF16 weights; training FP32 master weights; BF16 autocast for both',
        attention='torch SDPA', refiner='off',
        conditioning='cached real TE output; LLM adapter evaluated; 512 target slots',
        optimizer='repo OptimizerFactory AdamW8bit; LR1e-7; global clip1; SR off',
        checkpointing='all28 standard; no CPU offload or block swap',
        ema=False, gradient_accumulation=1, warmup=args.warmup,
        training_iterations=args.training_iterations, inference_iterations=args.inference_iterations)
    @torch.inference_mode()
    def infer(_):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            conditioned = predict(cond)
            unconditional = predict(uncond)
            value = unconditional.float()+3.5*(conditioned.float()-unconditional.float())
        return float(value[0, 0, 0, 0, 0])
    report['inference_cfg_step'] = measure(infer, warmup=args.warmup, iterations=args.inference_iterations)
    print('INFERENCE', args.case, args.batch, report['inference_cfg_step']['seconds']['median'], flush=True)
    model.float().train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    set_attention_backend(model, 'sdpa', AttentionMode.TRAINING)
    trainer = SimpleNamespace(transformer=model, config=dict(training_method='full_finetune', learning_rate=1e-7),
        learning_rate=1e-7, unet_lr=None)
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    optimizer = OptimizerFactory.create_optimizer('adamw8bit', groups, 1e-7, weight_decay=.01)
    parameters = list(model.parameters())
    report['training_model_bytes'] = sum(p.numel()*p.element_size() for p in parameters)
    report['training_parameter_dtypes'] = {
        str(dtype): sum(p.numel() for p in parameters if p.dtype == dtype)
        for dtype in {p.dtype for p in parameters}}
    if set(report['training_parameter_dtypes']) != {'torch.float32'}:
        raise ValueError('Training master weights are not uniformly FP32')
    def train(markers):
        optimizer.zero_grad(set_to_none=True)
        if markers: markers[0].record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = predict(cond)
            loss = (prediction.float()-target).square().mean()
        if markers: markers[1].record()
        loss.backward()
        if markers: markers[2].record()
        torch.nn.utils.clip_grad_norm_(parameters, 1., foreach=True)
        optimizer.step()
        if markers: markers[3].record()
        return float(loss.detach())
    report['training_update'] = measure(train, warmup=args.warmup, iterations=args.training_iterations, events=True)
    report['optimizer_state_entries'] = len(optimizer.state)
    report['parameters_with_grad'] = sum(p.numel() for p in parameters if p.grad is not None)
    if report['parameters_with_grad'] < .99*report['parameters']:
        raise ValueError('Training benchmark unexpectedly left many model parameters frozen')
    print('TRAINING', args.case, args.batch, report['training_update']['seconds']['median'], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/f'{args.case}_b{args.batch}.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--swap', required=True)
    parser.add_argument('--conditioning', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--batch', type=int, choices=(1, 4), default=1)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--training-iterations', type=int, default=10)
    parser.add_argument('--inference-iterations', type=int, default=20)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.width % 32 or args.height % 32 or min(args.width, args.height, args.warmup) < 1:
        raise ValueError('Positive 32px-aligned dimensions and warmup are required')
    if min(args.training_iterations, args.inference_iterations) < 4:
        raise ValueError('At least four measured iterations are required')
    if args.case:
        cell(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    for case_name in CASES:
        for batch in (1, 4):
            command = [sys.executable, str(Path(__file__).resolve()), '--original', args.original, '--swap', args.swap,
                '--conditioning', str(args.conditioning), '--output', str(args.output), '--case', case_name,
                '--batch', str(batch), '--width', str(args.width), '--height', str(args.height),
                '--warmup', str(args.warmup), '--training-iterations', str(args.training_iterations),
                '--inference-iterations', str(args.inference_iterations), '--execute']
            print('START', case_name, batch, flush=True)
            with (args.output/f'{case_name}_b{batch}.log').open('w', encoding='utf-8') as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if completed.returncode:
                raise RuntimeError(f'{case_name} batch{batch} failed; inspect its log')
            print('DONE', case_name, batch, flush=True)
    reports = [json.loads((args.output/f'{case_name}_b{batch}.json').read_text()) for case_name in CASES for batch in (1, 4)]
    (args.output/'report.json').write_text(json.dumps(reports, indent=2)+'\n', encoding='utf-8')
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
