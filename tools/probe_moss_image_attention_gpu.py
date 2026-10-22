"""Actual dense MOSS CUDA kernel output/backward comparison with native SDPA."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.attention import install_attention
    from core.attention.observed import begin_generation,observed_backends
    from core.models.moss_image.residual_unet import restore_topology
    from moss_image_native_test import CONFIG
    from moss_image_parent_grid_test import parent_spec
    from moss_image_training_public_test import topology
    rows=[];identifier=710000;started=time.monotonic()
    def relative(a,b):return float((a.detach().float()-b.detach().float()).norm()/b.detach().float().norm().clamp_min(1e-8))
    for dtype in (torch.float16,torch.bfloat16):
        for profile in ('native','gated','parent'):
            torch.manual_seed(88)
            model=MOSSImageTransformer(**dict(CONFIG,num_layers=4,dim=128,ffn_dim=256,num_heads=1)).train()
            if profile!='native':
                restore_topology(model,parent_spec(model) if profile=='parent' else topology(model))
                if profile=='gated':model.rewiring_preservation.regions['middle'].gate.data.fill_(.6)
            model.to(device='cuda',dtype=dtype)
            x=torch.randn(2,8,4,4,device='cuda',dtype=dtype)
            text=torch.randn(2,7,16,device='cuda',dtype=dtype)
            mask=torch.tensor([[1,1,1,1,1,0,0],[1,1,1,1,1,1,1]],device='cuda',dtype=torch.bool)
            times=torch.tensor([200.,700.],device='cuda');probe=torch.randn_like(x)
            for checkpoint in (False,True):
                model.enable_gradient_checkpointing() if checkpoint else model.disable_gradient_checkpointing()
                baseline=None;reference=None
                for backend in ('native','flash','tq'):
                    owner_state();model.zero_grad(set_to_none=True)
                    install_attention(model,backend,training=True)
                    identifier+=1;begin_generation(identifier)
                    output=model(x,times,text,mask).sample
                    (output*probe).mean().backward();torch.cuda.synchronize()
                    gradients={name:parameter.grad.detach().clone() for name,parameter in model.named_parameters() if parameter.grad is not None}
                    if baseline is None:baseline=output.detach().clone();reference=gradients
                    errors=[relative(gradients[name],value) for name,value in reference.items() if value.float().norm()>1e-5]
                    output_error=relative(output,baseline)
                    assert torch.isfinite(output).all() and all(torch.isfinite(value).all() for value in gradients.values())
                    assert observed_backends(identifier)==(backend,),f'{backend} did not execute: {observed_backends(identifier)}'
                    # Quantized attention changes gradients; this is bounded integration, not quality acceptance.
                    assert output_error<(.15 if backend=='tq' else .03)
                    assert max(errors,default=0)<(.6 if backend=='tq' else .3)
                    rows.append(dict(dtype=str(dtype),profile=profile,checkpoint=checkpoint,backend=backend,observed=observed_backends(identifier),output_relative_l2=output_error,max_parameter_gradient_relative_l2=max(errors,default=0)))
                    print(json.dumps(rows[-1]),flush=True)
            model.eval();install_attention(model,'sage',training=False)
            identifier+=1;begin_generation(identifier)
            with torch.no_grad():output=model(x,times,text,mask).sample
            torch.cuda.synchronize()
            assert observed_backends(identifier)==('sage',) and torch.isfinite(output).all()
            rows.append(dict(dtype=str(dtype),profile=profile,backend='sage',observed=observed_backends(identifier),output_relative_l2=relative(output,baseline)))
            print(json.dumps(rows[-1]),flush=True)
            del model
    receipt=dict(scope='actual tiny MOSS CUDA FP16/BF16 native/gated/parent output and backward, checkpoint off/on; Sage inference only; not official-weight quality acceptance',rows=rows,seconds=time.monotonic()-started,device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(cases=len(rows),seconds=receipt['seconds'])),flush=True)


if __name__=='__main__':main()
