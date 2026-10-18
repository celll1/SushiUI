"""Short copied-run training with shared optimizer moments; never promotes a run."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('migration', 'fixtures', 'contexts', 'cases', 'params', 'companion', 'output', 'artifact-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--updates', type=int, default=200)
    parser.add_argument('--body-lr', type=float)
    parser.add_argument('--io-lr', type=float)
    parser.add_argument('--evaluate-every', type=int, default=0)
    parser.add_argument('--teacher-checkpoint', type=Path)
    parser.add_argument('--input-floor', type=float, default=0.)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import bitsandbytes as bnb
    from core.models.anima.anima_loader import load_anima_components, load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.vae_alignment import latent_geometry
    from core.attention import AttentionMode
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import anima_ops
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from core.models.anima.checkpointing import configure as configure_checkpointing
    from examples.anima_probe_control import pause_requested
    from examples.anima_direct_native_support import (
        digest, evaluate, generate, save_json, fixture_trainer, context_on_device, forward, verify_source_predictions)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    migration = json.loads(args.migration.read_text())
    config = json.loads(args.params.read_text(encoding='utf-8-sig'))
    if args.body_lr is not None:
        if not 0 < args.body_lr < 1:raise ValueError('Invalid private-probe body LR')
        config['learning_rate'] = args.body_lr
    if args.io_lr is not None:
        if not 0 < args.io_lr < 1:raise ValueError('Invalid private-probe IO LR')
        config['vae_swap_io_lr_factor'] = args.io_lr/config['learning_rate']
    selection = json.loads(args.cases.read_text())
    assert migration['complete'] and digest(migration['checkpoint']) == migration['checkpoint_sha256']
    assert digest(migration['optimizer']) == migration['optimizer_sha256']
    c = load_anima_components(migration['checkpoint'], companion_path=str(args.companion),
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae = c['transformer'], c['vae']
    del c['text_encoder']; gc.collect()
    model.float().cuda().eval().requires_grad_(True)
    vae.float().eval().requires_grad_(False)
    assert latent_geometry(model) == (16,64) and not hasattr(model, 'vae_latent_bridge')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    contexts = torch.load(args.contexts, weights_only=True, map_location='cpu')
    fixtures = torch.load(args.fixtures, weights_only=True, map_location='cpu')
    train = fixtures[:len(selection['calibration'])]; heldout = fixtures[len(train):]
    report = dict(source_step=133852, global_step_unchanged_for_production=True,
        checkpoint=migration['checkpoint'], source_optimizer=migration['optimizer'],
        training='Production velocity loss, FP32 weights/BF16 compute, carried AdamW8bit moments',
        body_lr=config['learning_rate'], io_lr=config['learning_rate']*config['vae_swap_io_lr_factor'],
        adapter_lr=config.get('adapter_lr'), private_lr_override=args.body_lr is not None or args.io_lr is not None,
        temporary_initializer_teacher=bool(args.teacher_checkpoint),
        evaluations={}, generations={}, intermediate_evaluations=[], training_updates=[], complete=False)
    report['evaluations']['reloaded'] = evaluate(model, vae, heldout, contexts, args.output, 'reloaded')
    replay = generate(model, vae, selection['generations'][:1], contexts, args.output, 'reloaded_fp32')
    case = selection['generations'][0]['label']
    expected = torch.load(args.migration.parent/f'converted_fp32_{case}.pt', weights_only=True)
    actual = torch.load(args.output/f'reloaded_fp32_{case}.pt', weights_only=True)
    assert torch.equal(actual, expected), 'Saved native model did not replay the conversion generation exactly'
    report['saved_model_fp32_generation_bit_identical'] = True
    if args.input_floor:
        from core.models.anima.native_io_conversion import condition_input
        with torch.no_grad():
            weight,report['input_conditioning']=condition_input(model.x_embedder.proj[1].weight,args.input_floor)
            model.x_embedder.proj[1].weight.copy_(weight)
    trainer = fixture_trainer(model, vae, config)
    trainer.vae_identity = c['declared_vae']; trainer.bundle_vae = True
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    optimizer = bnb.optim.AdamW8bit(groups, lr=config['learning_rate'], betas=(config['optimizer_beta1'],config['optimizer_beta2']),
        eps=config['optimizer_epsilon'], weight_decay=config['optimizer_weight_decay'])
    class RestoreHarness(BaseTrainer):
        def setup_trainable_parameters(self): raise AssertionError('restore harness only')
        def save_checkpoint(self, *a, **k): raise AssertionError('restore harness only')
        def load_checkpoint(self, *a, **k): raise AssertionError('restore harness only')
    owner = RestoreHarness.__new__(RestoreHarness)
    owner.__dict__.update(vars(trainer))
    owner._build_ema_param_name_map = lambda: {id(p): 'transformer.'+n for n,p in model.named_parameters()}
    saved = torch.load(migration['optimizer'], map_location='cpu', weights_only=False)
    assert owner._load_one_optimizer_state(optimizer, saved, 'native64 canary'), 'Shared optimizer restore failed'
    saved_by_name = {name: saved['state'][key] for names, group in zip(saved['_sushi_param_names'], saved['param_groups'])
        for name,key in zip(names,group['params']) if key in saved['state']}
    kept, preserved_elements = [], 0
    for name, parameter in model.named_parameters():
        old = saved_by_name.get('transformer.'+name)
        if old is None:continue
        loaded = optimizer.state.get(parameter)
        assert loaded is not None, name
        for key,value in old.items():
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(), loaded[key].cpu()), (name,key)
                preserved_elements += value.numel()
            else:assert value == loaded[key], (name,key)
        kept.append(name)
    assert kept and len(kept) == len(migration['optimizer_migration']['kept'])
    io_ids = {id(model.x_embedder.proj[1].weight),id(model.final_layer.linear.weight)}
    assert all(not optimizer.state.get(p) for group in optimizer.param_groups for p in group['params'] if id(p) in io_ids)
    report['optimizer_restore'] = dict(shared_parameters=len(kept), preserved_state_elements=preserved_elements,
        every_retained_tensor_bit_identical=True, native_io_moments_fresh=True,
        groups=[{k:v for k,v in g.items() if k!='params'} for g in optimizer.param_groups])
    save_json(args.output/'canary.json',report)
    del saved, saved_by_name;gc.collect()
    teacher=None;student_output={};capture=capture_input=None
    if args.teacher_checkpoint:
        assert digest(args.teacher_checkpoint)==migration['source_sha256']
        teacher=load_anima_dit(str(args.teacher_checkpoint),dtype=torch.float32,latent_channels=64)
        teacher.float().eval().requires_grad_(False).cuda()
        set_attention_backend(teacher,'sdpa',AttentionMode.INFERENCE)
        captures=torch.load(args.migration.parent/'distillation.pt',weights_only=True,map_location='cpu')
        report['teacher_replay']=verify_source_predictions(teacher,captures,contexts)
        del captures
        capture_input=model.register_forward_pre_hook(lambda module,inputs,kwargs:student_output.update(
            state=kwargs['x'].detach(),sigma=kwargs['timesteps'].detach()),with_kwargs=True)
        capture=model.register_forward_hook(lambda module,inputs,result:student_output.update(prediction=result))
        report['training']='Temporary offline source-prediction distillation; teacher outputs are loss targets only, never student inputs'
        report['teacher_sha256']=migration['source_sha256']
        report['initializer_conditions']='25% null, 25% generic portrait/landscape, 50% calibration caption; held-out captions excluded'
        save_json(args.output/'canary.json',report)
    model.enable_gradient_checkpointing();configure_checkpointing(model, config)
    clipper = FusedGradClipper(config['fused_grad_clip_factor'],config['fused_grad_clip_warmup_steps'])
    clipper.name_parameters({id(p):name for name,p in model.named_parameters()})
    generator = torch.Generator(device='cuda').manual_seed(817263)
    condition_generator = torch.Generator(device='cuda').manual_seed(612783)
    base_lrs = [group['lr'] for group in optimizer.param_groups]
    model.train();set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
    started = time.monotonic()
    for update in range(1,args.updates+1):
        for group,base_lr in zip(optimizer.param_groups,base_lrs):
            group['lr'] = base_lr*min((update-1)/200,1.) if group['name']=='vae_swap_io' else base_lr
        sample = train[(update-1+(update-1)//8)%len(train)]
        clean = sample['clean'].cuda()
        sigma = (torch.rand(1,device='cuda',generator=generator)+(update-1)%8)/8
        trainer._active_mnt_noise = torch.randn(clean.shape,device='cuda',dtype=torch.bfloat16,generator=generator)
        context_key=sample['label']
        if teacher is not None:
            draw=float(torch.rand((),device='cuda',generator=condition_generator))
            if draw<.25:context_key=''
            elif draw<.5:context_key=selection['generations'][int((draw-.25)*8)]['label']
        context = context_on_device(contexts[context_key], torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        loss, prediction_loss, reconstruction = anima_ops.train_step(trainer, clean, context['prompt_embeds'], context, timesteps=sigma)
        transfer_loss=None
        if teacher is not None:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                state=student_output.pop('state');actual_sigma=student_output.pop('sigma')
                target=forward(teacher,state,float(actual_sigma),contexts[context_key])
            loss=(student_output.pop('prediction').float()-target.float()).square().mean()
            transfer_loss=float(loss.detach())
        assert torch.isfinite(loss), update
        loss.backward()
        for group in optimizer.param_groups:
            for parameter in group['params']:clipper.clip(parameter,optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        record = dict(update=update, case=sample['label'], sigma=float(sigma), velocity_mse=float(prediction_loss),
            global_norm_before_clip=float(norm), elapsed=time.monotonic()-started)
        if transfer_loss is not None:record.update(source_prediction_mse=transfer_loss,null_condition=context_key=='')
        report['training_updates'].append(record)
        if update%10==0:
            save_json(args.output/'canary.json',report);print('UPDATE',record,flush=True)
        if args.evaluate_every and update % args.evaluate_every == 0:
            set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
            scores=evaluate(model,vae,heldout,contexts,args.output,f'update{update}',save_single=False,teacher=teacher)
            report['intermediate_evaluations'].append(dict(update=update,evaluations=scores))
            save_json(args.output/'canary.json',report)
            model.train();set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
        if pause_requested(args.output, update, None):
            report['paused_at_completed_update'] = update
            args.updates = update
            break
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE);model.eval()
    report['evaluations']['trained'] = evaluate(model, vae, heldout, contexts, args.output, 'trained',teacher=teacher)
    if capture is not None:capture.remove()
    if capture_input is not None:capture_input.remove()
    student_output.clear()
    if teacher is not None:
        teacher.cpu();del teacher;gc.collect();torch.cuda.empty_cache()
    for bf16 in (False,True):
        name = 'trained_bf16' if bf16 else 'trained_fp32'
        report['generations'][name] = generate(model, vae, selection['generations'], contexts, args.output, name, production_bf16=bf16)
    current_names = [['transformer.'+next(n for n,p in model.named_parameters() if p is parameter) for parameter in group['params']]
        for group in optimizer.param_groups]
    payload = optimizer.state_dict();payload['_sushi_opt_class'] = type(optimizer).__name__;payload['_sushi_param_names'] = current_names
    torch.save(payload,args.artifact_dir/'canary_optimizer.pt')
    del payload, optimizer;model.cpu();gc.collect();torch.cuda.empty_cache()
    checkpoint = AnimaFullParameterAdapter(trainer).write_checkpoint(args.updates,0,args.artifact_dir/f'canary_u{args.updates:05d}.safetensors')
    report.update(complete=True, checkpoint_after=str(checkpoint), checkpoint_after_sha256=digest(checkpoint),
        elapsed_seconds=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        initial_conversion_artifact=migration['checkpoint'], production_promoted=False)
    assert digest(migration['checkpoint']) == migration['checkpoint_sha256']
    save_json(args.output/'canary.json',report);print('COMPLETE',flush=True)


if __name__ == '__main__':main()
