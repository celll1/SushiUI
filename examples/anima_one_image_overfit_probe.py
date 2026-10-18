"""Opt-in one-image Full FT of a pinned Anima swap; never initializes a dataset run."""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)



def _select_probe_case(selection, name):
    cases = selection['cases']
    name = name or selection.get('default_case')
    if name is None:
        defaults = Path(_shared_repo_path('local/probe_private_defaults.json'))
        if defaults.is_file():
            configured = json.loads(defaults.read_text(encoding='utf-8')).get('anima_one_image_overfit_case')
            if any(case['label'] == configured for case in cases):
                name = configured
    if name is None and len(cases) == 1:
        return cases[0]
    if name is None:
        raise ValueError('Select --case or default_case in the private selection manifest')
    return next(case for case in cases if case['label'] == name)

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


SIGMAS = (.0625, .125, .25, .5, .75, .95)
EVAL_SEEDS = (911001, 911002, 911003, 911004)
GENERATION_SEEDS = (611809507, 918273645)


def save_report(output, report):
    temporary = output/'overfit.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(output/'overfit.json')


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lift_feature_lr_groups(model, groups, factor):
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('Lift feature LR factor must be finite and positive')
    names = {'token_lift_io.fine_input.weight', 'token_lift_io.phase'}
    selected = {name: p for name, p in model.named_parameters() if name in names}
    if set(selected) != names:
        raise ValueError('Lift feature LR requires an installed parent-token lift')
    ids = {id(p) for p in selected.values()}
    owners = [g for g in groups if any(id(p) in ids for p in g['params'])]
    if len(owners) != 1 or owners[0]['name'] != 'base':
        raise ValueError('Expected both lift features in the original base group')
    owner = owners[0]
    assert sum(id(p) in ids for p in owner['params']) == len(ids)
    record = dict(names=sorted(names),parameters=sum(p.numel() for p in selected.values()),
                  original_group=owner['name'],original_lr=owner['lr'],lr=owner['lr']*factor,
                  position_mix_lr=owner['lr'],factor=factor)
    if factor == 1:
        return groups,record
    result = []
    for group in groups:
        result.append(dict(group,params=[p for p in group['params'] if id(p) not in ids]))
    result.append(dict(owner,name='lift_features',params=list(selected.values()),lr=record['lr']))
    before = [id(p) for g in groups for p in g['params']]
    after = [id(p) for g in result for p in g['params']]
    assert len(after) == len(set(after)) == len(before) and set(after) == set(before)
    return result,record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--companion', required=True)
    parser.add_argument('--params', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--case')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights-output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--initial-overlay', type=Path)
    parser.add_argument('--initial-updates', type=int, default=0)
    parser.add_argument('--training-seed', type=int, default=817263)
    parser.add_argument('--token-policy', choices=('target_native','preserve_nd'), default='target_native')
    parser.add_argument('--comparison-baseline', type=Path)
    parser.add_argument('--weights-format', choices=('safetensors','torch_gzip'), default='safetensors')
    parser.add_argument('--lift-feature-lr-factor',type=float,default=1.)
    parser.add_argument('--lr-control-baseline',type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    if args.updates < 1:
        raise ValueError('Updates must be positive')
    if not math.isfinite(args.lift_feature_lr_factor) or args.lift_feature_lr_factor<=0:
        raise ValueError('Lift feature LR factor must be finite and positive')
    if args.lift_feature_lr_factor!=1 and (args.token_policy!='preserve_nd' or args.lr_control_baseline is None):
        raise ValueError('A lift LR change requires preserved N and a completed preserved-N control')
    if args.lr_control_baseline is not None and args.token_policy!='preserve_nd':
        raise ValueError('The LR control requires a preserved-N experiment')
    if args.initial_updates<0 or ((args.initial_overlay is None)!=(args.initial_updates==0)):
        raise ValueError('An initial overlay and its positive update count must be supplied together')
    if args.token_policy=='preserve_nd' and (args.comparison_baseline is None or args.initial_overlay is not None):
        raise ValueError('The preserved-N comparison requires a native baseline and starts from the pinned source')
    checkpoint = args.checkpoint.resolve(strict=True)
    weights_output = args.weights_output.resolve()
    if weights_output == checkpoint or any(part.casefold()=='training' for part in weights_output.parts):
        raise ValueError('Experimental weights must be outside production training storage')
    if weights_output.exists() or (args.output/'overfit.json').exists():
        raise ValueError('Use a fresh output/weight file; completed or interrupted probes are not overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    weights_output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    from PIL import Image
    import torch
    import bitsandbytes as bnb
    from safetensors.torch import save_file
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.training.base_trainer import BaseTrainer
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.ops import anima_ops
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from core.training.image_preprocessing import flatten_to_rgb
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads(args.params.read_text(encoding='utf-8'))
    case = _select_probe_case(json.loads(args.selection.read_text(encoding='utf-8')), args.case)
    if case['rating'] != 'general' or checksum(case['path']) != case['source_sha256']:
        raise ValueError('Teacher rating/source hash does not match the audited selection')
    report = dict(source_checkpoint=str(checkpoint), source_sha256=checksum(checkpoint),
        source_step=129000, teacher=case, size=[1024, 1024], latent=[1,64,1,64,64],
        architecture='Anima flat ssDiT 28 blocks, patch2, N1024, D2048',
        vae='Qwen-Image2.1 64ch/16x native normalized latent',
        topology='target_native; U-Net/SDXL-like/refiner OFF',
        precision='FP32 master weights/VAE/state/CFG/Euler; BF16 DiT; TF32 OFF',
        attention='SDPA', optimizer='fresh AdamW8bit; source optimizer is not modified or imported',
        sampling='Euler40, fixed shift3; primary CFG1; secondary CFG3.5 seed611809507',
        loss='Production anima_ops.train_step velocity MSE, no auxiliary losses',
        cfg_dropout='Disabled deliberately: one fixed conditional caption for this memorization test',
        lr_schedule='Constant configured group LRs after the configured 200-update linear fresh-optimizer warmup',
        sigma_sampling='Uniform [0,1], sequential eight-bin stratification; fresh BF16 noise every update',
        training_seed=args.training_seed, eval_seeds=list(EVAL_SEEDS), generation_seeds=list(GENERATION_SEEDS),
        initial_updates=args.initial_updates,
        updates_requested=args.updates, updates_completed=0, evaluations={}, generations={}, training=[],
        limitations='One-image memorization and fresh optimizer, not a continuation of the production batch/optimizer history.',
        weights_overlay=str(weights_output))
    report.update(token_policy=args.token_policy,N=1024 if args.token_policy=='target_native' else 4096,
                  D=2048,weights_format=args.weights_format,phase_observations={},
                  lift_feature_lr_factor=args.lift_feature_lr_factor)
    if report['source_sha256'] != 'e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca':
        raise ValueError('This controlled probe requires the audited step129000 checkpoint')
    save_report(args.output, report)
    components = load_anima_components(str(checkpoint), companion_path=args.companion,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae, encoder = (components[key] for key in ('transformer','vae','text_encoder'))
    model.float().eval().requires_grad_(False)
    vae.float().eval().requires_grad_(False)
    assert not getattr(model, '_residual_unet_spec', None)
    assert getattr(model, 'latent_detail_refiner', None) is None
    assert model.vae_latent_bridge.declaration['passthrough'] == 'full'
    assert model.vae_latent_bridge.declaration['token_policy'] == 'target_native'
    encoder.cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = [ops.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
                    text, device='cuda', dtype=torch.bfloat16) for text in (case['caption'], '')]
    encoder.cpu(); del encoder; gc.collect(); torch.cuda.empty_cache()
    torch.save([{key:value.cpu() for key,value in context.items()} for context in contexts], args.output/'contexts.pt')
    trainer = SimpleNamespace(config=config, transformer=model, transformer_original=model,
        learning_rate=config['learning_rate'], unet_lr=None, device=torch.device('cuda'),
        vae=vae, vae_dtype=torch.float32, training_dtype=torch.bfloat16, mixed_precision=True,
        reconstruction_loss_weight=0., timestep_sampler=None, repa_enable=False,
        is_minit2i=False, is_sensenova=False, is_qwen_image_21=False, is_ming_image_01=False,
        _latent_encoding_mode='swap_onthefly', log_prefix='[OneImageOverfit]')
    captured = {}
    def capture_encode(owner, pixels, **kwargs):
        captured['pixels'] = pixels.detach().cpu().clone()
        value = anima_ops.vae_encode(owner, pixels, **kwargs)
        captured['encoded_fp32'] = value.detach().cpu().clone()
        return value
    trainer.arch = SimpleNamespace(vae_encode=capture_encode)
    vae.cuda()
    torch.manual_seed(611809508)
    with Image.open(case['path']) as image:
        assert min(image.size) >= 1024
        reference = flatten_to_rgb(image).resize((1024,1024), Image.Resampling.LANCZOS)
        reference.save(args.output/'teacher_pixels.png')
        clean = BaseTrainer.encode_image(trainer, image, target_width=1024, target_height=1024,
                                        bucket_strategy='resize')
    expected = torch.from_numpy(np.asarray(reference).astype(np.float32)/255)
    expected = ((expected-.5)*2).permute(2,0,1)[None]
    assert torch.equal(captured['pixels'], expected)
    assert clean.shape == (1,64,64,64) and clean.dtype == torch.bfloat16
    torch.save(clean, args.output/'clean_train.pt')
    torch.save(captured['encoded_fp32'], args.output/'encoded_fp32.pt')
    with torch.no_grad():
        ops.vae_decode_latents(vae, clean.float().cuda())[0].save(args.output/'vae_before.png')
        ops.vae_decode_latents(vae, captured['encoded_fp32'].cuda())[0].save(args.output/'vae_fp32.png')
    report['preprocess'] = 'Real BaseTrainer.encode_image: alpha onto white, one direct Lanczos resize; exact pre-VAE pixel match'
    report['posterior'] = 'One actual training posterior sample, seed611809508; stored BF16 clean latent fixed for all updates/evaluations'
    report['pixel_max_abs_error'] = 0.
    vae.cpu(); gc.collect(); torch.cuda.empty_cache()
    model.requires_grad_(True)
    trainer.transformer = model
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    if args.initial_overlay is not None:
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(args.initial_overlay),framework='pt',device='cpu') as artifact:
            if artifact.metadata()['source_sha256'] != report['source_sha256']:
                raise ValueError('Overlay source checkpoint mismatch')
            if int(artifact.metadata()['updates']) != args.initial_updates:
                raise ValueError('Overlay update count mismatch')
        model.load_state_dict(load_file(str(args.initial_overlay),device='cpu'),strict=True)
        report['initial_overlay'] = str(args.initial_overlay.resolve())
        report['initial_overlay_sha256'] = checksum(args.initial_overlay)
    report['groups'] = [{key:value for key,value in group.items() if key != 'params'} |
                       {'parameters':sum(p.numel() for p in group['params'])} for group in groups]
    assert not ({id(p) for group in groups for p in group['params']} & {id(p) for p in vae.parameters()})
    model.cuda().eval()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    clean = clean.float().cuda()
    padding = torch.zeros(1,1,64,64,device='cuda',dtype=torch.bfloat16)
    eval_noises = [torch.randn(clean.shape,device='cuda',dtype=torch.float32,
                   generator=torch.Generator(device='cuda').manual_seed(seed)) for seed in EVAL_SEEDS]
    torch.save([noise.cpu() for noise in eval_noises], args.output/'eval_noises.pt')
    context, uncond = contexts
    def forward(state, sigma, *, fp32=False):
        from contextlib import nullcontext
        dtype=torch.float32 if fp32 else torch.bfloat16
        with (nullcontext() if fp32 else torch.autocast('cuda',dtype=torch.bfloat16)):
            return model(x=state[:, :, None].to(dtype),
                timesteps=torch.tensor([sigma],device='cuda',dtype=dtype),
                context=context['prompt_embeds'].to(dtype),padding_mask=padding.to(dtype),
                target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask'])[:, :, 0].float()
    if args.token_policy=='preserve_nd':
        baseline=json.loads((args.comparison_baseline/'overfit.json').read_text(encoding='utf-8'))
        assert baseline['complete'] and baseline['source_sha256']==report['source_sha256']
        assert baseline['updates_completed']==args.updates
        assert baseline['training_seed']==args.training_seed and baseline['teacher']==case
        assert baseline['clipping']==dict(factor=config['fused_grad_clip_factor'],
            warmup=config['fused_grad_clip_warmup_steps'],global_clip=config['max_grad_norm'])
        for filename,current in [('clean_train.pt',clean.bfloat16().cpu()),('encoded_fp32.pt',captured['encoded_fp32'])]:
            assert torch.equal(current,torch.load(args.comparison_baseline/filename,map_location='cpu',weights_only=True))
        previous_contexts=torch.load(args.comparison_baseline/'contexts.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(current[key].cpu(),prior[key]) for current,prior in zip(contexts,previous_contexts) for key in current)
        prior_noises=torch.load(args.comparison_baseline/'eval_noises.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(noise.cpu(),prior) for noise,prior in zip(eval_noises,prior_noises))
        native_predictions={}
        with torch.no_grad():
            for sigma in SIGMAS:
                state=(1-sigma)*clean+sigma*eval_noises[0]
                result=state-sigma*forward(state,sigma)
                assert torch.equal(result.cpu(),torch.load(args.comparison_baseline/f'u00000_single_s{sigma:g}.pt',weights_only=True))
                native_predictions[sigma]=forward(state,sigma,fp32=True).cpu()
        from core.models.anima.residual_unet import configure_training_topology
        config.update(dit_structure_transition=True,vae_swap_token_policy='preserve_nd',
                      dit_rewiring_mode='configure',dit_rewiring_spec=None)
        configure_training_topology(model,config,resuming=True)
        assert model._residual_unet_spec['regions']==[]
        assert model._residual_unet_spec['token_lift']=='anima_parent_2x2_v1'
        groups=AnimaFullParameterAdapter(trainer).arch_param_groups()
        report['groups']=[{key:value for key,value in group.items() if key!='params'} |
                         {'parameters':sum(p.numel() for p in group['params'])} for group in groups]
        assert {g['name']:g['lr'] for g in report['groups']}=={g['name']:g['lr'] for g in baseline['groups']}
        report['transition']=model._dit_structure_transition
        report['architecture']='Anima flat ssDiT 28 blocks, native patch2 + 2x2 parent lift, N4096, D2048'
        report['topology']='preserve_nd; flat 28 fine blocks; U-Net/SDXL-like/refiner OFF'
        report['new_lift_parameters']=sum(p.numel() for p in model.token_lift_io.parameters())
        report['baseline_inputs_bit_identical']=True
        report['comparison_baseline']=str(args.comparison_baseline.resolve())
        report['fp32_initial_parity']={}
        with torch.no_grad():
            for sigma in SIGMAS:
                state=(1-sigma)*clean+sigma*eval_noises[0]
                expected=native_predictions[sigma].cuda();actual=forward(state,sigma,fp32=True)
                delta=actual-expected
                row=dict(mse=float(delta.square().mean()),max_abs=float(delta.abs().max()),
                    relative_rms=float(delta.square().mean().sqrt()/expected.square().mean().sqrt().clamp_min(1e-8)))
                assert row['relative_rms']<1e-4,row
                report['fp32_initial_parity'][str(sigma)]=row
                print('INITIAL_PARITY',sigma,row,flush=True)
        unmodified_groups=report['groups']
        groups,report['lift_feature_lr_change']=lift_feature_lr_groups(model,groups,args.lift_feature_lr_factor)
        report['groups']=[{key:value for key,value in group.items() if key!='params'} |
                         {'parameters':sum(p.numel() for p in group['params'])} for group in groups]
        if args.lr_control_baseline is not None:
            lr_control=json.loads((args.lr_control_baseline/'overfit.json').read_text(encoding='utf-8'))
            assert lr_control['complete'] and lr_control['N']==4096 and lr_control['D']==2048
            assert lr_control['source_sha256']==report['source_sha256'] and lr_control['teacher']==case
            assert lr_control['updates_completed']==args.updates and lr_control['training_seed']==args.training_seed
            assert lr_control['groups']==unmodified_groups
            report['lr_control_baseline']=str(args.lr_control_baseline.resolve())
    phase_capture={'enabled':False,'values':{}}
    handles=[]
    block_counts=[]
    for block in model.blocks:
        handles.append(block.register_forward_pre_hook(lambda m,a:block_counts.append(int(a[0].shape[2]*a[0].shape[3]))))
    def phase_hook(name,tuple_output=False):
        def capture(module,inputs,output):
            if not phase_capture['enabled']:return
            value=(output[0] if tuple_output else output).detach().float()
            b,t,h,w,d=value.shape
            children=value.reshape(b,t,h//2,2,w//2,2,d).permute(0,1,2,4,3,5,6).reshape(-1,4,d)
            phase_capture['values'][name]=float((children-children.mean(1,keepdim=True)).square().mean().sqrt())
        return capture
    if args.token_policy=='preserve_nd':
        model.token_lift_io.register_forward_hook(phase_hook('input_child_difference_rms',True))
        model.blocks[-1].register_forward_hook(phase_hook('last_block_child_difference_rms'))
    @torch.no_grad()
    def evaluate(update, generate=False):
        model.eval(); set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
        rows = []
        for sigma in SIGMAS:
            errors = []
            for index,noise in enumerate(eval_noises):
                state = (1-sigma)*clean+sigma*noise
                phase_capture['enabled']=args.token_policy=='preserve_nd' and sigma==.25 and index==0
                prediction = forward(state,sigma)
                phase_capture['enabled']=False
                result = state-sigma*prediction
                vmse = float((prediction-(noise-clean)).square().mean())
                cmse = float((result-clean).square().mean())
                assert abs(cmse-sigma*sigma*vmse) <= max(1e-8,cmse*1e-5)
                errors.append({'velocity_mse':vmse,'clean_mse':cmse})
                if index == 0:
                    torch.save(result.cpu(),args.output/f'u{update:05d}_single_s{sigma:g}.pt')
            rows.append(dict(sigma=sigma,errors=errors,
                velocity_mse=sum(row['velocity_mse'] for row in errors)/len(errors),
                clean_mse=sum(row['clean_mse'] for row in errors)/len(errors)))
        report['evaluations'][str(update)] = rows
        if args.token_policy=='preserve_nd':
            report['phase_observations'][str(update)]=dict(phase_capture['values'],
                parameter_norms={name:float(p.detach().float().norm()) for name,p in model.token_lift_io.named_parameters()})
        if generate:
            for seed,cfg in [(seed,1.) for seed in GENERATION_SEEDS]+[(GENERATION_SEEDS[0],3.5)]:
                with patch.object(ops,'calculate_shift_anima',return_value=3.),torch.autocast('cuda',dtype=torch.bfloat16):
                    value = ops.sample_txt2img(model,AnimaFlowMatchScheduler(),context,uncond,
                        1024,1024,40,cfg,torch.Generator(device='cuda').manual_seed(seed),
                        'cuda',torch.bfloat16,spectrum_params={})
                assert torch.isfinite(value).all()
                stem = f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}'
                torch.save(value.cpu(),args.output/(stem+'.pt'))
                report['generations'][stem] = dict(update=update,seed=seed,cfg=cfg,steps=40,shift=3.)
        save_report(args.output,report)
        print('EVALUATION',update,[(row['sigma'],round(row['velocity_mse'],6)) for row in rows],flush=True)
        model.train(); set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
    evaluate(0,generate=True)
    if args.lr_control_baseline is not None:
        initial_files=list(args.output.glob('u00000*.pt'))
        assert len(initial_files)==9
        for path in initial_files:
            assert torch.equal(torch.load(path,map_location='cpu',weights_only=True),
                torch.load(args.lr_control_baseline/path.name,map_location='cpu',weights_only=True)),path.name
        report['lr_control_initial_predictions_and_generations_bit_identical']=len(initial_files)
    report['block_N']=block_counts[:len(model.blocks)]
    assert report['block_N']==[report['N']]*len(model.blocks)
    for handle in handles:handle.remove()
    model.enable_gradient_checkpointing()
    from core.models.anima.checkpointing import configure as configure_checkpointing
    configure_checkpointing(model,config)
    report['checkpoint_modes'] = [block.gradient_checkpoint_mode for block in model.blocks]
    optimizer = bnb.optim.AdamW8bit(groups,lr=config['learning_rate'],betas=(config['optimizer_beta1'],config['optimizer_beta2']),
        eps=config['optimizer_epsilon'],weight_decay=config['optimizer_weight_decay'])
    clipper = FusedGradClipper(config['fused_grad_clip_factor'],config['fused_grad_clip_warmup_steps'])
    clipper.name_parameters({id(p):name for name,p in model.named_parameters()})
    report['clipping'] = dict(factor=clipper.factor,warmup=clipper.warmup_steps,
                             global_clip=float(config['max_grad_norm']))
    base_lrs = [group['lr'] for group in optimizer.param_groups]
    warmup = int(config['lr_warmup_steps'])
    torch.manual_seed(report['training_seed'])
    training_generator = torch.Generator(device='cuda').manual_seed(report['training_seed'])
    started = time.monotonic()
    milestones = {100,300,600,args.updates}
    for update in range(1,args.updates+1):
        multiplier = min((update-1)/warmup,1.) if warmup else 1.
        for group,base_lr in zip(optimizer.param_groups,base_lrs):
            group['lr'] = base_lr*multiplier
        sigma = (torch.rand(1,device='cuda',generator=training_generator)+(update-1)%8)/8
        optimizer.zero_grad(set_to_none=True)
        loss,prediction_loss,reconstruction = anima_ops.train_step(trainer,clean,context['prompt_embeds'],context,timesteps=sigma)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward()
        active = sum(p.numel() for p in model.parameters() if p.grad is not None)
        if update == 1:
            if args.lr_control_baseline is not None:
                assert float(prediction_loss)==lr_control['training'][0]['velocity_mse']
                report['lr_control_first_training_loss_bit_identical']=True
            report['gradient_coverage_first_update'] = active/sum(p.numel() for p in model.parameters())
            assert report['gradient_coverage_first_update'] > .99
            if args.token_policy=='preserve_nd':
                report['lift_gradient_norms_first_update']={name:float(p.grad.float().norm())
                    for name,p in model.token_lift_io.named_parameters() if p.grad is not None}
                assert report['lift_gradient_norms_first_update']['fine_input.weight']>0
                assert report['lift_gradient_norms_first_update']['phase']>0
        for group in optimizer.param_groups:
            for parameter in group['params']:
                clipper.clip(parameter,optimizer)
        summary = clipper.take_step_summary(include_topk=(update%100==0))
        limit = float(config['max_grad_norm'])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),limit if limit>0 else float('inf'),error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        record = dict(update=update,sigma=float(sigma),velocity_mse=float(prediction_loss),
                      clean_mse=float(reconstruction),lr_multiplier=multiplier,
                      global_norm_before_clip=float(norm),clip=summary,elapsed=time.monotonic()-started)
        report['training'].append(record); report['updates_completed'] = update
        if update%10 == 0 or update == 1:
            save_report(args.output,report); print('UPDATE',json.dumps(record),flush=True)
        if update in milestones:
            evaluate(update,generate=(update == args.updates))
    report['train_elapsed_seconds'] = time.monotonic()-started
    report['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
    if args.token_policy=='preserve_nd':
        assert report['phase_observations'][str(args.updates)]['input_child_difference_rms']>0
        assert [row['sigma'] for row in report['training']]==[row['sigma'] for row in baseline['training'][:args.updates]]
    if args.lr_control_baseline is not None:
        assert [(row['sigma'],row['lr_multiplier']) for row in report['training']]==[
            (row['sigma'],row['lr_multiplier']) for row in lr_control['training']]
        assert report['clipping']==lr_control['clipping']
        report['lr_control_sigma_lr_schedule_and_clip_identical']=True
    del optimizer; model.cpu(); gc.collect(); torch.cuda.empty_cache()
    state={name:value.detach().contiguous() for name,value in model.state_dict().items()}
    metadata={'source_sha256':report['source_sha256'],'updates':str(args.initial_updates+args.updates),
              'format':'DiT-only experimental overlay, not standalone combined checkpoint',
              'token_policy':args.token_policy,'lift_feature_lr_factor':str(args.lift_feature_lr_factor)}
    if args.weights_format=='torch_gzip':
        with gzip.open(weights_output,'wb',compresslevel=1) as stream:
            torch.save(dict(state_dict=state,metadata=metadata),stream)
    else:
        save_file(state,str(weights_output),metadata=metadata)
    report['overlay_sha256'] = checksum(weights_output)
    vae.cuda()
    decoded = []
    for path in sorted(args.output.glob('u*.pt')):
        with torch.no_grad():
            value = torch.load(path,weights_only=True,map_location='cpu').float().cuda()
            image = ops.vae_decode_latents(vae,value)[0].convert('RGB')
            image.save(path.with_suffix('.png'))
        decoded.append(path.stem)
        del value; torch.cuda.empty_cache()
        print('DECODED',path.stem,flush=True)
    with torch.no_grad():
        image = ops.vae_decode_latents(vae,clean)[0].convert('RGB')
        image.save(args.output/'vae_after.png')
    with Image.open(args.output/'vae_before.png') as before:
        report['vae_before_after_max_pixel_error'] = int(abs(np.asarray(before).astype(int)-np.asarray(image).astype(int)).max())
    assert report['vae_before_after_max_pixel_error'] == 0
    report['decoded'] = decoded
    report['source_sha256_after'] = checksum(checkpoint)
    assert report['source_sha256_after'] == report['source_sha256']
    report['complete'] = True
    save_report(args.output,report)
    print('COMPLETE',args.output,flush=True)


if __name__ == '__main__':
    main()
