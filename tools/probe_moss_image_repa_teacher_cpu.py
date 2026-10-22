"""Real local SigLIP2 teacher and tiny MOSS alignment-only backward, with no CUDA."""
import argparse,json,sys,time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.teacher.is_dir() or not (args.teacher/'config.json').is_file():raise ValueError('Supply an existing local teacher snapshot')
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    import torch
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.cuda.is_available=lambda:False
    torch.set_num_threads(1)
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from core.training.repa import load_repa_encoder,RepaProjector,apply_repa_loss,take_repa_tap,assert_repa_teacher_fixed_resolution
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.repa import capture,metadata
    started=time.monotonic()
    declared=assert_repa_teacher_fixed_resolution('siglip2',siglip2_repo=str(args.teacher))
    teacher,dim,size=load_repa_encoder('siglip2',siglip2_repo=str(args.teacher),device='cpu',dtype=torch.bfloat16)
    assert size and size==declared
    torch.manual_seed(17)
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,num_layers=2,text_dim=16).train()
    model.enable_gradient_checkpointing();model._repa_tap_depth=0
    owner=SimpleNamespace(transformer=model,device=torch.device('cpu'),training_dtype=torch.float32,
        repa_enable=True,repa_align_depth=0,repa_size=size,repa_weight=.17,repa_proj_lr_factor=1.,
        repa_encoder=teacher,repa_projector=RepaProjector(32,dim),_repa_tap_module=model)
    metrics={};owner.log_extra_metric=lambda key,value:metrics.__setitem__(key,float(value))
    with Image.open(args.image) as image:pixels=torch.from_numpy(np.asarray(image.convert('RGB').resize((48,32)),dtype=np.float32).copy()).permute(2,0,1)[None]/127.5-1
    with capture(model,1,True) as state:model(torch.randn(1,8,2,3),torch.tensor([500.]),torch.randn(1,5,16))
    tapped=take_repa_tap(owner)
    loss=apply_repa_loss(owner,torch.zeros(()),tapped,pixels,*state.grid);loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.layers[0].parameters())
    assert all(p.grad is None for p in model.layers[1].parameters())
    assert all(p.dtype==torch.float32 and p.grad is not None and torch.isfinite(p.grad).all() for p in owner.repa_projector.parameters())
    identity=json.loads(next(iter(metadata(owner,'probe_step_000001.safetensors').values())))
    assert not torch.cuda.is_initialized()
    receipt=dict(scope='Real local fixed-square SigLIP2 teacher + tiny CPU MOSS checkpointed alignment-only backward; not official MOSS weights/dataset training or CUDA',teacher_type=type(teacher).__name__,teacher_dim=dim,teacher_size=size,teacher_dtype=str(next(teacher.parameters()).dtype),teacher_parameters=sum(p.numel() for p in teacher.parameters()),teacher_identity=identity['teacher'],teacher_configuration=identity['teacher_config'],image=args.image.name,tap_shape=list(tapped.shape),tap_grid=state.grid,loss=float(loss.detach()),metrics=metrics,student_prefix_gradient=True,student_tail_gradient=False,projector_fp32_gradients=True,teacher_gradients=False,cuda_initialized=False,seconds=time.monotonic()-started)
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
