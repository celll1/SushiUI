"""Opt-in native target-channel conversion, replay and generation validation."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--companion',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--converted-checkpoint',type=Path,required=True)
    parser.add_argument('--replay-only',action='store_true',help='Verify the already saved conversion without overwriting it')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:print(json.dumps(vars(args),default=str,indent=2));return
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file,load_file
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.target_channel_io import fuse
    from core.models.components.spatial_swap import artifact_metadata
    from core.attention import AttentionMode
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    before=json.loads((args.experiment/'overfit.json').read_text())
    source=Path(before['source_checkpoint'])
    assert digest(source)==before['source_sha256']
    assert args.converted_checkpoint.is_file() if args.replay_only else not args.converted_checkpoint.exists(), 'Never overwrite an existing audit checkpoint'
    components=load_anima_components(str(source),companion_path=args.companion,
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=components['transformer'],components['vae']
    del components['text_encoder'];gc.collect()
    assert getattr(model,'_residual_unet_spec',None) is None
    model.float().eval().requires_grad_(False).cuda()
    vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    contexts=torch.load(args.experiment/'contexts.pt',map_location='cpu',weights_only=True)
    context,uncond=[{key:value.cuda() for key,value in row.items()} for row in contexts]
    clean=torch.load(args.experiment/'clean_train.pt',map_location='cpu',weights_only=True).float().cuda()
    noises=[value.float().cuda() for value in torch.load(args.experiment/'eval_noises.pt',map_location='cpu',weights_only=True)]
    report=dict(source_checkpoint=str(source),source_sha256=before['source_sha256'],source_step=before['source_step'],
        checkpoint=str(args.converted_checkpoint),evaluations={},generations={},samples=[],
        architecture='Anima flat ssDiT28 / patch2 / N1024 D2048 / no U-Net or refiner',
        vae='Qwen2.1 VAE64ch / compression16x / native normalized state64x64x64',
        inference='SDPA, TF32 OFF, FP32 state/time/CFG/Euler and full-canvas VAE')
    @torch.no_grad()
    def evaluate(label,dtype):
        autocast=torch.autocast('cuda',dtype=torch.bfloat16) if dtype==torch.bfloat16 else nullcontext()
        rows=[]
        with autocast:
            for sigma in (.0625,.25,.5,.95):
                errors=[]
                for i,noise in enumerate(noises):
                    state=(1-sigma)*clean+sigma*noise
                    result=model(x=state[:,:,None].to(dtype),timesteps=torch.tensor([sigma],device='cuda',dtype=dtype),
                        context=context['prompt_embeds'].to(dtype),padding_mask=torch.zeros(1,1,64,64,device='cuda',dtype=dtype),
                        target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                        source_attention_mask=context['source_mask'])[:,:,0].float()
                    assert torch.isfinite(result).all()
                    errors.append(float((result-(noise-clean)).square().mean()))
                    if i==0:torch.save(result.cpu(),args.output/f'{label}_v_s{sigma:g}.pt')
                rows.append(dict(sigma=sigma,velocity_mse=sum(errors)/len(errors)))
            c32={key:value.float() if value.is_floating_point() else value for key,value in context.items()}
            u32={key:value.float() if value.is_floating_point() else value for key,value in uncond.items()}
            for seed,cfg in ((611809507,1.),(918273645,1.),(611809507,3.5)):
                with patch.object(ops,'calculate_shift_anima',return_value=3.):
                    latent=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),c32,u32,1024,1024,40,cfg,
                        torch.Generator(device='cuda').manual_seed(seed),'cuda',torch.float32,spectrum_params={})
                assert torch.isfinite(latent).all()
                name=f'{label}_t2i_seed{seed}_cfg{cfg:g}'
                torch.save(latent.cpu(),args.output/(name+'.pt'));report['samples'].append(name)
        report['evaluations'][label]=rows
        print('EVALUATED',label,rows,flush=True)
    for dtype,name in ((torch.float32,'fp32'),(torch.bfloat16,'bf16')):evaluate('before_'+name,dtype)
    model.cpu();gc.collect();torch.cuda.empty_cache()
    pair=fuse(model,model.vae_latent_bridge)
    report['target_channels']=model.in_channels
    report['parameters']=sum(p.numel() for p in model.parameters())
    with safe_open(str(source),framework='pt',device='cpu') as artifact:
        metadata=dict(artifact.metadata())
    config=json.loads(metadata['transformer_config'])
    config.update(in_channels=model.in_channels,out_channels=model.out_channels)
    metadata.update(artifact_metadata(model),transformer_config=json.dumps(config),
                    **{'sushi.target_channel_source_sha256':before['source_sha256']})
    from core.models.anima.partition_global import metadata as global_metadata
    metadata.update(global_metadata(model))
    if args.replay_only:
        with safe_open(str(args.converted_checkpoint),framework='pt',device='cpu') as artifact:
            for key,value in model.state_dict().items():
                assert torch.equal(value.cpu(),artifact.get_tensor('net.'+key)),key
    else:
        combined=load_file(str(source),device='cpu')
        combined={key:value for key,value in combined.items() if not key.startswith('net.')}
        combined.update({'net.'+key:value.detach().contiguous().cpu() for key,value in model.state_dict().items()})
        args.converted_checkpoint.parent.mkdir(parents=True,exist_ok=True)
        temporary=args.converted_checkpoint.with_suffix('.tmp')
        save_file(combined,str(temporary),metadata=metadata);temporary.replace(args.converted_checkpoint)
        del combined;gc.collect()
    report['checkpoint_sha256']=digest(args.converted_checkpoint)
    model.cuda()
    for dtype,name in ((torch.float32,'fp32'),(torch.bfloat16,'bf16')):evaluate('after_'+name,dtype)
    for precision in ('fp32','bf16'):
        rows=[]
        for sigma in (.0625,.25,.5,.95):
            a=torch.load(args.output/f'before_{precision}_v_s{sigma:g}.pt',weights_only=True)
            b=torch.load(args.output/f'after_{precision}_v_s{sigma:g}.pt',weights_only=True)
            rows.append(dict(sigma=sigma,prediction_difference_mse=float((a-b).square().mean()),max_abs=float((a-b).abs().max())))
        report[precision+'_replay']=rows
    model.cpu();gc.collect();torch.cuda.empty_cache();vae.cuda()
    with torch.no_grad():
        for name in report['samples']:
            latent=torch.load(args.output/(name+'.pt'),weights_only=True).float().cuda()
            ops.vae_decode_latents(vae,latent)[0].convert('RGB').save(args.output/(name+'.png'))
    assert digest(source)==before['source_sha256']
    report['complete']=True
    (args.output/'target_channel.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
