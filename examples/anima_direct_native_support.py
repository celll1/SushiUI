"""Shared private-fixture evaluation for explicit native Anima migration probes."""
import gc
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def shared_digest(model, *, extra_exclude=()):
    from core.models.anima.native_io_conversion import changed_parameter
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if changed_parameter(name) or any(name.startswith(prefix) for prefix in extra_exclude):
            continue
        result.update(name.encode())
        result.update(str((tuple(value.shape), value.dtype)).encode())
        result.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def context_on_device(context, dtype=torch.float32):
    return {key: value.to(device='cuda', dtype=dtype if value.is_floating_point() else value.dtype)
            for key, value in context.items()}


def forward(model, state, sigma, context):
    c = context_on_device(context)
    b, _, _, h, w = state.shape
    return model(x=state.float(), timesteps=torch.full((b,), sigma, device='cuda', dtype=torch.float32),
        context=c['prompt_embeds'], padding_mask=torch.zeros(b, 1, h, w, device='cuda'),
        target_input_ids=c['t5_input_ids'], target_attention_mask=c['t5_attn_mask'], source_attention_mask=c['source_mask'])


@torch.no_grad()
def verify_source_predictions(model, captures, contexts):
    checked=0
    for index in (0,2,5):
        record=captures[index]
        for key,expected in record['predictions'].items():
            actual=forward(model,record['state'].cuda(),record['sigma'],contexts[key]).cpu()
            assert torch.equal(actual,expected),'Initializer teacher differs from the recorded source function'
            checked+=1
    return dict(checked=checked,source_fp32_predictions_bit_identical=True)


@torch.no_grad()
def evaluate(model, vae, fixtures, contexts, output, label, *, save_single=True, teacher=None):
    from core.models.anima import anima_pipeline_ops as ops
    model.eval()
    rows = {}
    for case in fixtures:
        clean = case['clean'].float().cuda()[:, :, None]
        rows[case['label']] = []
        for sigma in (.0625, .25, .5, .95):
            errors, transfer_errors = [], []
            for seed in (911001, 911002):
                noise = torch.randn(clean.shape, device='cuda', generator=torch.Generator(device='cuda').manual_seed(seed))
                state = (1-sigma)*clean + sigma*noise
                prediction = forward(model, state, sigma, contexts[case['label']])
                assert prediction.shape == clean.shape and torch.isfinite(prediction).all()
                errors.append(float((prediction-(noise-clean)).square().mean()))
                if teacher is not None:
                    target = forward(teacher,state,sigma,contexts[case['label']])
                    transfer_errors.append(float((prediction-target).square().mean()))
                if save_single and sigma == .25 and seed == 911001:
                    value = state-sigma*prediction
                    torch.save(value.cpu(), output/f'{label}_{case["label"]}_single_s0.25.pt')
                    vae.cuda()
                    ops.vae_decode_latents(vae, value)[0].convert('RGB').save(output/f'{label}_{case["label"]}_single_s0.25.png')
                    vae.cpu(); torch.cuda.empty_cache()
            row=dict(sigma=sigma, velocity_mse=sum(errors)/len(errors))
            if transfer_errors:row['source_prediction_mse']=sum(transfer_errors)/len(transfer_errors)
            rows[case['label']].append(row)
    print('EVALUATED', label, rows, flush=True)
    return rows


@torch.no_grad()
def generate(model, vae, cases, contexts, output, label, *, production_bf16=False):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima.vae_alignment import latent_geometry
    from core.models.components.native_io_calibration import NativeImageReadout
    model.eval()
    scale, channels = latent_geometry(model)
    declaration = getattr(getattr(model,'vae_latent_bridge',None),'declaration',{})
    layout = NativeImageReadout(channels,scale,model.patch_spatial,'inner',declaration.get('norm_pack',1))
    dtype = torch.bfloat16 if production_bf16 else torch.float32
    rows = {}
    for case in cases:
        height, width = case.get('height',1024), case.get('width',1024)
        shape = layout.state_shape(height,width)
        c, u = context_on_device(contexts[case['label']], dtype), context_on_device(contexts[''], dtype)
        precision = torch.autocast('cuda', dtype=torch.bfloat16) if production_bf16 else nullcontext()
        with precision, patch.object(ops, 'calculate_shift_anima', return_value=3.):
            value = ops.sample_txt2img(model, AnimaFlowMatchScheduler(), c, u, height, width, 40, case['cfg'],
                torch.Generator(device='cuda').manual_seed(case['seed']), 'cuda', dtype, spectrum_params={})
        if value.shape != shape or not torch.isfinite(value).all():
            raise ValueError('Migration generation broke the native codec geometry or produced nonfinite latents')
        stem = f'{label}_{case["label"]}'
        torch.save(value.cpu(), output/(stem+'.pt'))
        vae.cuda(); ops.vae_decode_latents(vae, value.float())[0].convert('RGB').save(output/(stem+'.png'))
        vae.cpu(); torch.cuda.empty_cache()
        rows[case['label']] = dict(seed=case['seed'], cfg=case['cfg'], steps=40, shift=3,
            dtype=str(dtype), model_input_dtype=str(dtype), integration_dtype=str(value.dtype),
            initial_noise_dtype='torch.float32', cfg_dtype='torch.float32',latent_shape=list(value.shape),
            width=width,height=height,channels=channels,spatial_scale=scale,
            native_tokens=(shape[-2]//layout.patch)*(shape[-1]//layout.patch),
            hidden_width=model.model_channels,patch=layout.patch)
        print('GENERATED', stem, flush=True)
    return rows


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fixture_trainer(model, vae, config):
    from types import SimpleNamespace
    from core.training.ops import anima_ops
    from core.training.arch.anima import AnimaArchHandler
    trainer = SimpleNamespace(config=config, transformer=model, transformer_original=model,
        learning_rate=config['learning_rate'], unet_lr=None, device=torch.device('cuda'),
        vae=vae, vae_dtype=torch.float32, training_dtype=torch.bfloat16, mixed_precision=True,
        reconstruction_loss_weight=0., timestep_sampler=None, repa_enable=False, is_minit2i=False,
        is_sensenova=False, is_qwen_image_21=False, is_ming_image_01=False,
        _latent_encoding_mode='swap_onthefly', log_prefix='[DirectNativeProbe]', arch=AnimaArchHandler())
    return trainer
