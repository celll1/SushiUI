"""Bounded matched training profile; production must be stopped before --execute."""
import argparse
import ast
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'tools'))


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tree_hash(value):
    import torch
    result = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous()
            result.update(str((x.dtype, tuple(x.shape))).encode())
            result.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=str):
                result.update(str(key).encode()); visit(x[key])
        elif isinstance(x, (list, tuple)):
            for row in x: visit(row)
        else:
            result.update(repr(x).encode())
    visit(value)
    return result.hexdigest()


def idle():
    from urllib.request import urlopen
    for endpoint in ('training/active', 'generation/status'):
        with urlopen('http://127.0.0.1:8000/api/v1/' + endpoint, timeout=45) as response:
            row = json.load(response)
        assert (not row['is_running']) if endpoint.startswith('training') else row['status'] in ('idle', 'completed', 'error', 'cancelled'), row


def baseline_methods():
    import core.training.base_trainer as bt
    source = subprocess.check_output(['git', 'show', 'a976fb616:backend/core/training/base_trainer.py'], cwd=ROOT, text=True, encoding='utf-8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'BaseTrainer')
    namespace = dict(vars(bt))
    for name in ('_calculate_grad_norms', '_clip_nonfused_parameters'):
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<committed-reference>', 'exec'), namespace)
    return namespace['_calculate_grad_norms'], namespace['_clip_nonfused_parameters']


class Timers:
    def __init__(self): self.rows = []
    @contextmanager
    def span(self, name):
        import torch
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(); begin = time.perf_counter()
        with torch.profiler.record_function('training_probe::' + name):
            yield
        cpu = (time.perf_counter() - begin) * 1000
        end.record(); self.rows.append((name, start, end, cpu))
    def finish(self):
        import torch
        torch.cuda.synchronize()
        return {name: {'cuda_ms': a.elapsed_time(b), 'cpu_ms': cpu} for name, a, b, cpu in self.rows}


def anima(args, receipt, progress):
    idle()
    import torch
    import yaml
    from PIL import Image
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompts_batched, vae_encode_image
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    import core.training.base_trainer as bt
    from core.training.optimizer_factory import OptimizerFactory
    from core.training.multiscale_optimizer import split_epsilon_groups
    from agent_image_policy import admit_general
    from urllib.request import urlopen
    protected = json.loads((args.evidence / 'production-protected.json').read_text())
    for row in protected['files']:
        assert digest_file(row['path']) == row['sha256'], 'Protected source changed'
    production = yaml.safe_load((args.evidence / 'production-config-original.yaml').read_text())['config']['process'][0]
    config = production['train']
    assert config['multiscale_optimizer_epsilon'] == 1e-10
    manifest = json.loads((args.evidence / 'general-fixture-private.json').read_text())
    for row in manifest['records']:
        with urlopen(f'http://127.0.0.1:8000/api/v1/datasets/{row["dataset_id"]}/items/{row["item_id"]}', timeout=45) as response:
            admit_general(json.load(response), row['image_path'])
        assert digest_file(row['image_path']) == row['image_sha256']
    checkpoint = (next(x['path'] for x in protected['files'] if x['path'].endswith('.safetensors'))
                  if args.graph == 'hybrid' else production['model']['name_or_path'])
    progress('loading', graph=args.graph)
    parts = load_anima_components(checkpoint, companion_path=production['model']['name_or_path'], device='cpu',
                                 dit_dtype=torch.float32, te_dtype=torch.float32, vae_dtype=torch.float32)
    model, vae, te = (parts[k] for k in ('transformer', 'vae', 'text_encoder'))
    initial = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    pixels = torch.load(args.output.parent / 'general-pixels.pt', map_location='cpu', weights_only=True)
    assert tuple(pixels.shape) == (8, 3, 1024, 1024)
    latents = []
    vae.cuda().eval().requires_grad_(False)
    for index, pixel in enumerate(pixels):
        torch.manual_seed(185010 + index); torch.cuda.manual_seed_all(185010 + index)
        with torch.no_grad():
            latent = vae_encode_image(vae, Image.fromarray(pixel.permute(1, 2, 0).numpy()), 'cuda', torch.float32).squeeze(2)
        assert torch.isfinite(latent).all(); latents.append(latent.cpu())
    vae.cpu(); del pixels, pixel, latent; gc.collect(); torch.cuda.empty_cache()
    te.cuda().eval().requires_grad_(False)
    conditions = []
    prompts = [row['caption'] for row in manifest['records']] + ['', manifest['records'][0]['caption']]
    for start in range(0, len(prompts), 2):
        with torch.no_grad():
            rows = encode_prompts_batched(te, parts['tokenizer'], parts['t5_tokenizer'], prompts[start:start+2], device='cuda')
        conditions.extend([{k: v.detach().cpu() for k, v in row.items()} for row in rows])
    te.cpu(); del te, rows; gc.collect(); torch.cuda.empty_cache()
    for row in conditions:
        for key, dim in {'prompt_embeds': 3, 'source_mask': 2, 't5_input_ids': 2, 't5_attn_mask': 2}.items():
            if row[key].ndim == dim - 1: row[key] = row[key].unsqueeze(0)
            assert row[key].ndim == dim
    payload = None
    named = {'transformer.' + n: p for n, p in model.named_parameters()}
    if args.graph == 'hybrid':
        path = next(x['path'] for x in protected['files'] if x['path'].endswith('_optimizer.pt'))
        payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        assert payload['_sushi_opt_class'] == 'AdamW8bit' and len(payload['state']) == 942
        owned = [n for group in payload['_sushi_param_names'] for n in group]
        model.requires_grad_(False)
        for name in owned: named[name].requires_grad_(True)
    else:
        model.requires_grad_(True); owned = list(named)
    model.cuda(); model.enable_gradient_checkpointing()
    model._training_gradient_checkpointing_blocks = config['dit_gradient_checkpointing_blocks']
    model._training_gradient_checkpointing_policy = config['dit_gradient_checkpointing_policy']
    named = {'transformer.' + n: p for n, p in model.named_parameters()}
    set_attention_backend(model, 'flash', AttentionMode.TRAINING)
    old_norm, old_clip = baseline_methods()
    receipt.update(source_step=protected['step'], graph=args.graph, parameters=len(owned),
                   epsilon=1e-10 if payload else None, precision='FP32 weights, BF16 training autocast',
                   scope='Direct real full-network flow steps and shared trainer optimizer/telemetry/clip; excludes worker startup, dataset decoding, DB writes',
                   fixture_sha256=digest_file(args.evidence / 'general-fixture-public.json'), trials=[])
    def make_optimizer():
        owner = SimpleNamespace(config=dict(config, multiscale_optimizer_epsilon=1e-10 if payload else None),
            trains_base_weights=True, is_anima=True, is_moss_image=False, transformer=model,
            blocks_to_swap=0, num_optimizer_groups=0, device=torch.device('cuda'), log_prefix='[matched-profile]',
            use_fused_backward=False, fused_optimizer_groups=None, optimizers=None,
            _grad_norm_entry_cache=tuple((named[n], 'unet') for n in owned),
            _grad_norm_values_printed=True, _grad_norm_debug_printed=True)
        owner._build_ema_param_name_map = lambda: {id(p): n for n, p in named.items()}
        owner._optimizer_state_entry_fits_param = bt.BaseTrainer._optimizer_state_entry_fits_param
        owner._load_optimizer_state_by_parameter_name = bt.BaseTrainer._load_optimizer_state_by_parameter_name.__get__(owner)
        groups = ([dict(group, params=[named[n] for n in names]) for group, names in
                   zip(payload['param_groups'], payload['_sushi_param_names'], strict=True)] if payload else [{'params': list(named.values())}])
        groups = split_epsilon_groups(owner, groups, 'adamw8bit')
        opt = OptimizerFactory.create_optimizer('adamw8bit', groups, learning_rate=7.5e-7, betas=(.9,.999), eps=1e-8, weight_decay=.01)
        if payload:
            assert bt.BaseTrainer._load_one_optimizer_state(owner, opt, copy.deepcopy(payload), 'matched protected production')
            assert len(opt.state) == 942 and not owner._optimizer_state_partially_fresh
        owner.optimizer = opt
        bt.setup_fused_grad_clip(owner, [opt])
        return owner, opt
    def example(step):
        indices = [(step * args.batch + j) % 8 for j in range(args.batch)]
        rng = torch.Generator(device='cuda').manual_seed(185100 + step)
        clean = torch.cat([latents[i] for i in indices]).cuda().to(torch.bfloat16)
        noise = torch.randn(clean.shape, device='cuda', dtype=clean.dtype, generator=rng)
        sigma = torch.rand(len(indices), device='cuda', generator=rng).to(clean)
        dropped = (torch.rand(len(indices), device='cuda', generator=rng) < config['cfg_uncond_drop_rate']).cpu().tolist()
        rows = [conditions[8 if dropped[j] else i] for j, i in enumerate(indices)]
        cond = {}
        for key in rows[0]:
            length = max(row[key].shape[1] for row in rows)
            values = []
            for row in rows:
                value = row[key]; shape = list(value.shape); shape[1] = length - shape[1]
                values.append(torch.cat((value, torch.zeros(shape, dtype=value.dtype)), dim=1))
            cond[key] = torch.cat(values).cuda()
        weight = sigma[:, None, None, None]
        inputs = dict(x=((1-weight)*clean + weight*noise).unsqueeze(2), timesteps=sigma, context=cond['prompt_embeds'],
            padding_mask=torch.zeros(len(indices),1,*clean.shape[-2:],device='cuda',dtype=clean.dtype),
            target_input_ids=cond['t5_input_ids'],target_attention_mask=cond['t5_attn_mask'],source_attention_mask=cond['source_mask'])
        return inputs, noise-clean
    def step(owner, opt, arm, number):
        torch.manual_seed(185200+number); torch.cuda.manual_seed_all(185200+number)
        model.train(); opt.zero_grad(set_to_none=True); timers = Timers()
        torch.cuda.synchronize(); begin = time.perf_counter()
        with timers.span('input'):
            inputs, target = example(number)
        with timers.span('forward'):
            with torch.autocast('cuda', dtype=torch.bfloat16): prediction = model(**inputs).squeeze(2)
            loss = (prediction.float()-target.float()).square().mean()
        with timers.span('backward'): loss.backward()
        with timers.span('loss_wait'): value = float(loss.detach())
        assert math.isfinite(value)
        with timers.span('norm'):
            norms = old_norm(owner) if arm == 'reference' else bt.BaseTrainer._calculate_grad_norms(owner)
        with timers.span('adaptive_clip'):
            old_clip(owner) if arm == 'reference' else bt.BaseTrainer._clip_nonfused_parameters(owner)
        with timers.span('global_clip'): global_norm = bt.BaseTrainer._clip_global_grad_norm(owner, config['max_grad_norm'])
        with timers.span('optimizer'): opt.step()
        with timers.span('metrics'): summary = owner._fused_grad_clipper.take_step_summary(include_topk=number % 10 == 0)
        torch.cuda.synchronize(); elapsed = (time.perf_counter()-begin)*1000
        row = dict(step=number, loss=value, norm=norms[0], global_norm=float(global_norm), whole_ms=elapsed,
                   stages=timers.finish(), summary=summary)
        del inputs,target,prediction,loss,global_norm
        return row
    signatures = []
    for repeat, arm in enumerate(('reference','candidate','candidate','reference')):
        idle(); model.load_state_dict(initial, strict=True)
        owner, opt = make_optimizer(); torch.cuda.reset_peak_memory_stats()
        trial = dict(arm=arm, repeat=repeat, steps=[]); receipt['trials'].append(trial)
        for number in range(args.warmup + args.steps):
            if number == args.warmup:
                clipper = owner._fused_grad_clipper
                clipper._seen = {key: max(value, clipper.warmup_steps) for key, value in clipper._seen.items()}
                trial['clip_scale_calibration_steps'] = args.warmup
                trial['clip_phase'] = 'post-warmup with matched short calibration scales'
            trial['steps'].append(step(owner, opt, arm, number))
            progress('training', graph=args.graph, arm=arm, repeat=repeat, step=number)
        trial['peak_allocated'] = torch.cuda.max_memory_allocated()
        trial['peak_reserved'] = torch.cuda.max_memory_reserved()
        trial['median_whole_ms'] = statistics.median(row['whole_ms'] for row in trial['steps'][args.warmup:])
        scales = [owner._fused_grad_clipper._scale[id(named[n])] for n in owned if id(named[n]) in owner._fused_grad_clipper._scale]
        if not args.timing_only:
            trial['signature'] = dict(weights=tree_hash(model.state_dict()), optimizer=tree_hash(opt.state_dict()),
                                      scales=tree_hash(scales), seen=tree_hash([owner._fused_grad_clipper._seen.get(id(named[n])) for n in owned]),
                                      losses=[row['loss'] for row in trial['steps']], norms=[row['norm'] for row in trial['steps']])
        else:
            trial['signature'] = dict(losses=[row['loss'] for row in trial['steps']], norms=[row['norm'] for row in trial['steps']])
        signatures.append(trial['signature'])
        opt.zero_grad(set_to_none=True); del opt,owner,scales,clipper; gc.collect(); torch.cuda.empty_cache()
    receipt['full_backward_repeat_bitwise_equal'] = all(value == signatures[0] for value in signatures)
    receipt['reference_repeat_bitwise_equal'] = signatures[0] == signatures[-1]
    receipt['reference_repeat_loss_max_delta'] = max(abs(a-b) for a,b in zip(signatures[0]['losses'],signatures[-1]['losses']))
    reference = statistics.median(t['median_whole_ms'] for t in receipt['trials'] if t['arm']=='reference')
    candidate = statistics.median(t['median_whole_ms'] for t in receipt['trials'] if t['arm']=='candidate')
    receipt['timing'] = dict(reference_ms=reference,candidate_ms=candidate,reduction_percent=100*(1-candidate/reference))
    if args.timing_only:
        receipt['timing_only'] = True
        model.cpu();vae.cpu()
        del model,vae,parts,initial,payload,named,latents,conditions
        return
    # Separate backward repeats are nondeterministic even reference vs reference.
    # Compare the update operators from one identical real-network gradient instead.
    model.load_state_dict(initial, strict=True)
    owner,opt=make_optimizer()
    opt.zero_grad(set_to_none=True); model.train()
    torch.manual_seed(186000);torch.cuda.manual_seed_all(186000)
    inputs,target=example(123)
    with torch.autocast('cuda',dtype=torch.bfloat16): prediction=model(**inputs).squeeze(2)
    loss=(prediction.float()-target.float()).square().mean();loss.backward()
    assert math.isfinite(float(loss.detach()))
    shared_gradients={n:named[n].grad.detach().cpu() for n in owned if named[n].grad is not None}
    assert shared_gradients
    opt.zero_grad(set_to_none=True)
    del owner,opt,inputs,target,prediction,loss
    gc.collect();torch.cuda.empty_cache()
    proofs=[]
    source_weights=tree_hash(initial)
    from core.training.optimizers.fused_grad_norm import gradient_norm
    for arm in ('reference','candidate'):
        model.load_state_dict(initial,strict=True)
        owner,opt=make_optimizer()
        clipper=owner._fused_grad_clipper
        for index,n in enumerate(owned):
            if n not in shared_gradients:continue
            param=named[n];param.grad=shared_gradients[n].cuda()
            clipper._scale[id(param)]=gradient_norm(param.grad).mul(.001 if index%7==0 else 1.)
            clipper._seen[id(param)]=clipper.warmup_steps
        values=old_norm(owner) if arm=='reference' else bt.BaseTrainer._calculate_grad_norms(owner)
        assert math.isfinite(values[0])
        old_clip(owner) if arm=='reference' else bt.BaseTrainer._clip_nonfused_parameters(owner)
        global_norm=bt.BaseTrainer._clip_global_grad_norm(owner,config['max_grad_norm'])
        gradient_hash=tree_hash([named[n].grad for n in owned])
        opt.step()
        summary=clipper.take_step_summary(include_topk=True)
        assert summary and summary.get('clipped_parameters',0)>0
        model.eval();inputs,target=example(321)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): prediction=model(**inputs)
        proof=dict(weights=tree_hash(model.state_dict()),optimizer=tree_hash(opt.state_dict()),
            scales=tree_hash([clipper._scale.get(id(named[n])) for n in owned]),
            seen=tree_hash([clipper._seen.get(id(named[n])) for n in owned]),
            gradients=gradient_hash,output=tree_hash(prediction),norms=values,summary=summary)
        assert proof['weights']!=source_weights
        proofs.append(proof);receipt['shared_gradient_update_proofs']=proofs
        progress('shared_gradient_exact_update',arm=arm,clipped=summary['clipped_parameters'])
        opt.zero_grad(set_to_none=True)
        del opt,owner,clipper,param,inputs,target,prediction,global_norm
        gc.collect();torch.cuda.empty_cache()
    assert proofs[0]==proofs[1], 'Identical-gradient update operator differs'
    receipt['shared_gradient_update_bitwise_equal']=True
    receipt['real_updated_parameters']=len(shared_gradients)
    del shared_gradients

    # Diagnostic instrumentation is deliberately excluded from the ordinary timings.
    from anima_profile_spans import Spans, instrument_anima
    owner,opt = make_optimizer(); spans=Spans(torch,cuda=True,annotations=True)
    patches=instrument_anima(model,spans)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
            step(owner,opt,'candidate',99)
        receipt['model_spans'] = spans.summary()
        events=profile.key_averages()
        receipt['profiler']=[dict(name=e.key,calls=e.count,cpu_us=e.self_cpu_time_total,
            device_us=getattr(e,'self_device_time_total',0.)) for e in sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:35]]
    finally: patches.close()
    opt.zero_grad(set_to_none=True)
    model.cpu(); vae.cpu()
    del opt,owner,model,vae,parts,initial,payload,named,latents,conditions,signatures



def ltx(args, receipt, progress):
    idle()
    import torch
    from diffusers import LTX2VideoTransformer3DModel
    from core.training.ops.ltx2_ops import setup_wrapper
    from core.training.adapters.ltx2_adapter import Ltx2LoRAAdapter
    from safetensors.torch import load_file
    torch.manual_seed(127)
    inner = LTX2VideoTransformer3DModel(in_channels=8,out_channels=8,num_attention_heads=2,attention_head_dim=16,
        cross_attention_dim=32,audio_in_channels=4,audio_out_channels=4,audio_num_attention_heads=2,audio_attention_head_dim=8,
        audio_cross_attention_dim=16,num_layers=3,use_prompt_embeddings=False,cross_attn_mod=True,audio_cross_attn_mod=True,
        gated_attn=True,audio_gated_attn=True).cuda()
    inner.requires_grad_(False)
    adapter=Ltx2LoRAAdapter(SimpleNamespace(transformer=inner,config={}),4,6,torch.float32)
    layers={}; count=adapter.apply_lora_to_unet(layers); assert count>0
    owner=SimpleNamespace(is_ltx2=True,transformer=inner,transformer_original=inner,tread_config=dict(drop_ratio=.5,start_block=0,end_block=2),blockskip_config=None,log_prefix='[CUDA LTX]')
    setup_wrapper(owner); wrapper=owner.ltx2_block_loop_wrapper
    params=[p for p in inner.parameters() if p.requires_grad]
    assert params and len(params)==count*2
    frozen={n:p.detach().clone() for n,p in inner.named_parameters() if not p.requires_grad}
    initial={n:p.detach().clone() for n,p in inner.named_parameters() if p.requires_grad}
    inputs=dict(hidden_states=torch.randn(1,32,8,device='cuda',requires_grad=True),audio_hidden_states=torch.randn(1,3,4,device='cuda',requires_grad=True),
        encoder_hidden_states=torch.randn(1,3,32,device='cuda'),audio_encoder_hidden_states=torch.randn(1,3,16,device='cuda'),
        timestep=torch.tensor([500.],device='cuda'),audio_timestep=torch.tensor([500.],device='cuda'),
        sigma=torch.tensor([.5],device='cuda'),audio_sigma=torch.tensor([.5],device='cuda'),
        encoder_attention_mask=torch.ones(1,3,device='cuda'),audio_encoder_attention_mask=torch.ones(1,3,device='cuda'),
        num_frames=2,height=4,width=4,fps=24.,audio_num_frames=3,isolate_modalities=True,return_dict=False)
    receipt.update(scope='Real native tiny LTX-2.3 CUDA; official local weights incomplete, official-weight acceptance pending',adapter_targets=count,cases=[])
    for routing,checkpoint in ((False,False),(True,False),(True,True)):
        inner.load_state_dict({**frozen,**initial},strict=True)
        inner.enable_gradient_checkpointing() if checkpoint else inner.disable_gradient_checkpointing()
        wrapper.train();wrapper.attach_tread(dict(drop_ratio=.5,start_block=0,end_block=2) if routing else None)
        opt=torch.optim.AdamW(params,lr=1e-3);observed=[]
        handles=[block.register_forward_pre_hook(lambda m,a,k:observed.append(((k['hidden_states'] if 'hidden_states' in k else a[0]).shape[1],(k['audio_hidden_states'] if 'audio_hidden_states' in k else a[1]).shape[1])),with_kwargs=True) for block in inner.transformer_blocks]
        losses=[]
        for number in range(2):
            opt.zero_grad(set_to_none=True);video,audio=wrapper(**inputs)
            assert video.shape==inputs['hidden_states'].shape and audio.shape==inputs['audio_hidden_states'].shape
            loss=video.square().mean()+audio.square().mean();loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            opt.step();losses.append(float(loss.detach()))
        for handle in handles:handle.remove()
        assert all(torch.equal(p,frozen[n]) for n,p in inner.named_parameters() if n in frozen)
        changed=sum(int(torch.count_nonzero(p-initial[n])) for n,p in inner.named_parameters() if n in initial)
        assert changed>0
        assert any(pair==(16,3) for pair in observed) if routing else all(pair==(32,3) for pair in observed)
        wrapper.attach_tread(None);wrapper.eval()
        with torch.no_grad():
            actual=wrapper(**inputs);expected=inner(**inputs)
        assert all(torch.equal(a,b) for a,b in zip(actual,expected))
        path=args.output/f'ltx-route{int(routing)}-checkpoint{int(checkpoint)}.safetensors'
        adapter.save_checkpoint(layers,2,1,path)
        saved=load_file(str(path));assert all(torch.isfinite(v).all() for v in saved.values())
        receipt['cases'].append(dict(routing=routing,checkpoint=checkpoint,losses=losses,updated_elements=changed,
            frozen_equal=True,sampling_full_exact=True,observed=observed,saved_tensors=len(saved)))
        progress('ltx',routing=routing,checkpoint=checkpoint)
        del opt,video,audio,loss,actual,expected,saved,handles
    wrapper.attach_tread(None);inner.cpu()
    del inner,wrapper,owner,adapter,layers,params,frozen,initial,inputs


def stress(args,receipt,progress):
    idle()
    import torch
    from core.training.optimizers.fused_grad_norm import FusedGradNormAccumulator,attach_grad_norm_accumulator
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    receipt['cases']=[]
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        for monitor in (False,True):
            a=[torch.nn.Parameter(torch.zeros(1024,device='cuda',dtype=dtype)) for _ in range(3)]
            b=[torch.nn.Parameter(p.clone().detach()) for p in a]
            old,new=(FusedGradClipper(8.,warmup_steps=1,monitor_only=monitor) for _ in range(2))
            owner=SimpleNamespace()
            for step,factor in enumerate((1.,0.,10000.,.01,2.)):
                acc=FusedGradNormAccumulator(keep_raw_norms=not monitor);acc.begin_step(True)
                for i,(p,q) in enumerate(zip(a,b)):
                    torch.manual_seed(155+step+i)
                    p.grad=None if i==2 and step%2 else torch.randn_like(p)*factor
                    q.grad=None if p.grad is None else p.grad.clone();acc.record(q)
                acc._ordinary_finite=True
                attach_grad_norm_accumulator(owner,acc)
                handled=not monitor and new.clip_many(b,owner)
                for p,q in zip(a,b):
                    # Monitor-only retains the committed squared-norm cache behavior.
                    old.clip(p,owner if monitor else None)
                    if not handled:new.clip(q,owner)
                    if p.grad is not None:
                        assert torch.equal(p.grad,q.grad)
                        if not monitor:assert torch.equal(old._scale[id(p)],new._scale[id(q)])
                old.take_step_summary();new.take_step_summary()
            receipt['cases'].append(dict(dtype=str(dtype),monitor_only=monitor,steps=5,gradients_equal=True))
            del a,b,old,new,owner,acc,p,q
    progress('shared_stress',cases=len(receipt['cases']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',choices=('anima','ltx','stress'),required=True)
    parser.add_argument('--graph',choices=('hybrid','native'),default='hybrid')
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--timing-only',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    assert args.batch in (1,2,4) and args.steps>=2 and args.warmup>=1
    if not args.execute:
        print('DRY_RUN_NO_CUDA',args.case,args.graph);return
    idle();args.output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    receipt=dict(complete=False,case=args.case,phase='starting',source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        script_sha256=digest_file(__file__),gpu=torch.cuda.get_device_name(),torch=torch.__version__,warmup=args.warmup,steps=args.steps,batch=args.batch)
    def progress(phase,**kwargs):
        receipt.update(phase=phase,progress=kwargs,updated_utc=time.time());write(args.output/'receipt.json',receipt);print(phase,kwargs,flush=True)
    progress('starting')
    try:
        globals()[args.case](args,receipt,progress)
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache();torch._C._cuda_clearCublasWorkspaces();gc.collect();torch.cuda.empty_cache()
        receipt['release']=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
        assert receipt['release']==dict(allocated=0,reserved=0),receipt['release']
        receipt.update(complete=True,phase='complete');write(args.output/'receipt.json',receipt);print('COMPLETE',receipt['release'],flush=True)
    except BaseException as exc:
        receipt.update(phase='failed',error=repr(exc));write(args.output/'receipt.json',receipt);raise


if __name__=='__main__':main()
