"""Bounded official MOSS DiT adapter-gradient probe; synthetic conditioning, no training acceptance."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

from probe_moss_image_gpu import owner_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--algorithm',choices=('lora','loha','lokr'))
    parser.add_argument('--learning-rate',type=float)
    parser.add_argument('--weight-decompose',action='store_true')
    parser.add_argument('--materialize-base',action='store_true')
    args=parser.parse_args()
    before=owner_state()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from types import SimpleNamespace
    from api.param_defaults import TRAINING_DEFAULTS
    algorithm=args.algorithm or TRAINING_DEFAULTS['adapter_algorithm']
    learning_rate=args.learning_rate if args.learning_rate is not None else TRAINING_DEFAULTS['learning_rate']
    import math
    if not math.isfinite(learning_rate) or learning_rate<=0:raise ValueError('Learning rate must be finite and positive')
    from core.adapters.capability import adapter_training_refusal_reason
    refusal=adapter_training_refusal_reason('moss_image',algorithm,args.weight_decompose)
    if refusal:raise ValueError(refusal)
    from core.models.moss_image.relora import artifact_is_packed
    if args.weight_decompose and not args.materialize_base and artifact_is_packed(args.checkpoint):
        raise ValueError('DoRA probe requires an explicit floating base or --materialize-base')
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.lora import iter_targets,make_session,component
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<24*1024**3:
        raise RuntimeError('Probe requires24 GiB free CUDA memory')
    output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh probe output directory')
    output.mkdir(parents=True)
    torch.manual_seed(84)
    model=load_transformer(args.checkpoint,dtype=torch.bfloat16).requires_grad_(False)
    materialized=0
    if args.materialize_base:
        from core.models.common.convrot_int8_linear import materialize_convrot_linears
        materialized=materialize_convrot_linears(model,torch.bfloat16)
        model.requires_grad_(False)
    model.to('cuda')
    base_names=set(model.state_dict())
    def digest():
        values={key.replace('.original_module.','.') : value for key,value in model.state_dict().items()
                if key.replace('.original_module.','.') in base_names}
        result=hashlib.sha256()
        for key in sorted(values):
            result.update(key.encode());result.update(values[key].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return result.hexdigest()
    try:
        frozen_before=digest()
        trainer=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,
            unet_lr=learning_rate,config={},adapter_algorithm=algorithm,weight_decompose=args.weight_decompose)
        adapter=MossImageLoRAAdapter(trainer,4,4,lora_dtype=torch.float32)
        layers={}
        count=adapter.apply_lora_to_unet(layers)
        assert count==263
        optimizer=torch.optim.AdamW(adapter.setup_trainable_parameters(layers))
        params=[p for group in optimizer.param_groups for p in group['params']]
        model.enable_gradient_checkpointing();model.train()
        x=torch.randn(1,128,2,2,device='cuda',dtype=torch.float32)
        context=torch.randn(1,5,4096,device='cuda',dtype=torch.bfloat16)
        timestep=torch.tensor([500.],device='cuda')
        target=torch.randn_like(x)
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        with torch.no_grad():initial=model(x,timestep,context).sample.float()
        losses=[]
        for index in range(2):
            owner_state()
            optimizer.zero_grad(set_to_none=True)
            prediction=model(x,timestep,context).sample.float()
            loss=(prediction-target).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            nonzero=sum(int(bool(p.grad.abs().sum()>0)) for p in params)
            assert nonzero>0
            optimizer.step()
            losses.append(float(loss.detach()))
            print(f'update {index+1}/2 loss={losses[-1]} nonzero_gradients={nonzero}',flush=True)
        model.eval()
        with torch.no_grad():trained=model(x,timestep,context).sample.float()
        assert not torch.equal(initial,trained)
        frozen_after=digest()
        assert frozen_before==frozen_after
        checkpoint=output/'synthetic_probe_adapter.safetensors'
        adapter.save_checkpoint(layers,2,0,checkpoint)
        for _path,parent,slot,layer in list(iter_targets(model)):
            if isinstance(parent,torch.nn.ModuleDict):parent[slot]=layer.original_module
            else:setattr(parent,slot,layer.original_module)
        session=make_session(lambda value:value,lambda *args:None)
        try:
            assert session.load([{'path':str(checkpoint),'strength':1.}],[component(model)]).applied==263
            with torch.no_grad():restored=model(x,timestep,context).sample.float()
            max_difference=float((restored-trained).abs().max())
            relative_difference=float((restored-trained).norm()/trained.norm().clamp_min(1e-8))
            assert torch.isfinite(restored).all()
            if algorithm=='lora':torch.testing.assert_close(restored,trained,atol=0,rtol=0)
            else:assert relative_difference<.02,relative_difference
        finally:session.release()
        torch.cuda.synchronize()
        receipt=dict(scope=('official ConvRot source materialized to floating BF16 in memory; no floating original retained on disk; ' if materialized else 'official packed DiT; ')+'synthetic5-token conditioning,32px packed grid,2 adapter updates; no dataset/TE/optimizer-resume/live-training acceptance',
            checkpoint=str(args.checkpoint),algorithm=algorithm,weight_decompose=args.weight_decompose,materialized_layers=materialized,learning_rate=learning_rate,adapter_targets=count,rank=4,steps=2,losses=losses,
            frozen_sha256_before=frozen_before,frozen_sha256_after=frozen_after,
            restored_prediction_max_abs_difference=max_difference,restored_prediction_relative_l2=relative_difference,gradient_checkpointing=True,
            frozen_forward='materialized frozen BF16 Linear' if materialized else 'shared ConvRot fused forward with dequantized STE grad_input',
            seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),
            torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
    finally:
        model.to('cpu')
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
