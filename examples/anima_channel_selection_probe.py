"""Separate output-channel pruning from R removal on a frozen source checkpoint."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def render_report(migration_dir, output, selection, report):
    from PIL import Image, ImageDraw, ImageFont
    titles = [('baseline','Original / 80 of 80 + R'),('all80_noR','80 of 80 / R removed'),
        ('selected64_R','Old16 + top48 / R retained'),('selected64_noR','Old16 + top48 / R removed'),
        ('old16_R','Old16 only / R retained'),('old16_noR','Old16 only / R removed')]
    headers = [
        'SOURCE133852 / Anima flat ssDiT28 / patch2 / N1024 D2048 / no U-Net, SDXL-like or refiner.',
        'Qwen2.1 VAE64ch, W/H16x / normalized native diffusion state B64x1x64x64 / image1024x1024.',
        'OUTPUT-ONLY ABLATION: original full IO80 INPUT and spatial bridge RETAINED in every column. Not a native64 conversion.',
        'Selected64 = ALL old16 plus top48 additional channels by contribution energy on 48 calibration states. No held-out ranking.',
        'PURE T2I noise + text only / Euler40, shift3 / FP32 weights, model, state, time, CFG and full-canvas VAE / PNG.',
        'R = source state-dependent estimated-noise output correction; R removed separately from output-channel masking.',
    ]
    size,gap,label_height = 320,12,76
    top = len(headers)*26+12
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    grid = Image.new('RGB',(len(titles)*(size+gap)+gap,top+len(selection['generations'])*(size+gap+label_height)),'#171b21')
    draw = ImageDraw.Draw(grid)
    for i,line in enumerate(headers):draw.text((12,8+i*26),line,font=font,fill='white')
    for i,case in enumerate(selection['generations']):
        for j,(arm,title) in enumerate(titles):
            x,y = gap+j*(size+gap),top+i*(size+gap+label_height)
            lines = [title,case['label'],f'seed{case["seed"]} / CFG{case["cfg"]:g}']
            for k,line in enumerate(lines):draw.text((x,y+k*24),line,font=small,fill='white')
            path = (migration_dir/f'before_fp32_{case["label"]}.png' if arm=='baseline' else output/f'{arm}_{case["label"]}.png')
            if path.exists():
                with Image.open(path) as value:grid.paste(value.convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(x,y+label_height))
            else:draw.text((x,y+label_height),'Generation failed; see selection.json',font=small,fill='white')
    grid.save(output/'matrix.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('migration', 'cases', 'companion', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2)); return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from torch.nn import functional as F
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    from examples.anima_direct_native_support import digest, forward, generate, save_json, verify_source_predictions
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    migration = json.loads((args.migration/'migration.json').read_text())
    assert digest(migration['source']) == migration['source_sha256']
    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output/'selection.json').exists(), 'Keep earlier diagnostic results'
    selection = json.loads(args.cases.read_text())
    contexts = torch.load(args.migration/'contexts.pt', map_location='cpu', weights_only=True)
    fixtures = torch.load(args.migration/'fixtures.pt', map_location='cpu', weights_only=True)
    captures = torch.load(args.migration/'distillation.pt', map_location='cpu', weights_only=True)
    c = load_anima_components(migration['source'], companion_path=str(args.companion),
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae = c['transformer'], c['vae']
    del c; gc.collect()
    model.float().eval().requires_grad_(False).cuda()
    vae.float().eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    parity = verify_source_predictions(model, captures, contexts)
    pair = model.vae_latent_bridge
    assert pair.declaration['old_channels'] == 16 and pair.output.projection.weight.shape[:2] == (64,80)
    original = pair.flow_velocity
    latest = {}
    mode = 'baseline'
    score_mode = False
    scores = torch.zeros(80, dtype=torch.float64, device='cuda')
    selected = None

    @torch.no_grad()
    def readout(value, **kwargs):
        prediction = original(value, **kwargs)
        assert kwargs['convention'] == 'eps_minus_x0' and value.dtype == torch.float32
        weight = pair.output.projection.weight
        old = F.conv2d(value[:,:16], weight[:,:16], padding=1)
        passed = F.conv2d(value[:,16:], weight[:,16:], padding=1)
        bias = -pair.output.projection.bias[None,:,None,None]
        estimate = pair.noise_prior.estimate(kwargs['x_t'], kwargs['sigma'])
        residual = pair.noise_alignment.residual(estimate)
        closure = float((old+passed+bias+residual-prediction).square().mean())
        assert closure < 1e-8, closure
        if score_mode:
            # Each group is one source channel's complete 3x3 contribution.
            contributions = F.conv2d(value, weight.permute(1,0,2,3).reshape(80*64,1,3,3),
                padding=1, groups=80).reshape(value.shape[0],80,64,*value.shape[-2:])
            scores.add_(contributions.double().square().mean((0,2,3,4)))
            assert float((contributions.sum(1)+bias+residual-prediction).square().mean()) < 1e-8
        outputs = dict(baseline=prediction, all80_noR=old+passed+bias,
            old16_R=old+bias+residual, old16_noR=old+bias)
        if selected is not None:
            pruned = F.conv2d(value[:,selected], weight[:,selected], padding=1)+bias
            outputs.update(selected64_R=pruned+residual, selected64_noR=pruned)
        latest.update(outputs=outputs, closure=closure)
        return outputs[mode]

    pair.flow_velocity = readout
    with torch.no_grad():
        score_mode = True
        for i,record in enumerate(captures):
            forward(model, record['state'].cuda(), record['sigma'], contexts[record['label']])
            if i % 12 == 11:print('RANKED', i+1, flush=True)
        score_mode = False
        # Preserve every old16 coordinate, then the 48 largest measured new terms.
        selected = torch.cat((torch.arange(16,device='cuda'), scores[16:].topk(48).indices+16)).sort().values
        arms = ['baseline','all80_noR','selected64_R','selected64_noR','old16_R','old16_noR']
        report = dict(source_sha256=migration['source_sha256'], source_step=133852,
            source_parity=parity, source_io=80, selected_channels=selected.cpu().tolist(),
            channel_score_mean_square=(scores/len(captures)).cpu().tolist(),
            ranking='Output contribution energy on 48 calibration states; preserve old16 plus top48 additional coordinates. Correlated energies are not causal importance.',
            architecture='Frozen Anima flat28/patch2/N1024/D2048, Qwen2.1 VAE64/16x, native state B64x1x64x64',
            scope='Output-only diagnostic, ORIGINAL FULL INPUT and spatial bridge retained; this is not a direct native64 migration.',
            precision='FP32 weights/DiT/state/time/CFG/VAE, TF32 off',
            evaluations={}, generations={}, maximum_closure_mse=0., complete=False)
        heldout = fixtures[len(selection['calibration']):]
        for case in heldout:
            clean = case['clean'].float().cuda()[:,:,None]
            report['evaluations'][case['label']] = []
            for sigma in (.0625,.25,.5,.95):
                errors = {key:[] for key in arms}
                for seed in (911001,911002):
                    noise = torch.randn(clean.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
                    state = (1-sigma)*clean+sigma*noise
                    forward(model,state,sigma,contexts[case['label']])
                    report['maximum_closure_mse'] = max(report['maximum_closure_mse'],latest['closure'])
                    for key,value in latest['outputs'].items():
                        errors[key].append(float((value[:,:,None]-(noise-clean)).square().mean()))
                report['evaluations'][case['label']].append(dict(sigma=sigma,mse={key:sum(values)/len(values) for key,values in errors.items()}))
            print('EVALUATED',case['label'],report['evaluations'][case['label']],flush=True)
        save_json(args.output/'selection.json',report)
        for arm in arms:
            mode = arm
            if arm == 'baseline':
                report['generations'][arm] = migration['generations']['before_fp32']
                continue
            try:
                report['generations'][arm] = generate(model,vae,selection['generations'],contexts,args.output,arm)
            except ValueError as error:
                report['generations'][arm] = dict(error=str(error))
            save_json(args.output/'selection.json',report)
        pair.flow_velocity = original
        report['complete'] = True
        save_json(args.output/'selection.json',report)
        render_report(args.migration,args.output,selection,report)
    print('COMPLETE',args.output,flush=True)


if __name__ == '__main__':main()
