"""Bounded real-DiT schedule acceptance; dry-run unless --execute is supplied."""
from contextlib import ExitStack
import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

CASES = ('flux-txt2img', 'flux-img2img', 'flux-inpaint', 'z-euler', 'z-euler_a',
         'z-heun', 'flux-preview-update', 'z-preview-update', 'flux-cancel', 'z-cancel')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def reference_mu(tokens, steps):
    if tokens > 4300:
        return float(.00016927 * tokens + .45666666)
    high = .00016927 * tokens + .45666666
    low = 8.73809524e-05 * tokens + 1.89833333
    return float(high + (steps - 200) * (high - low) / 190)


def reference_schedule(scheduler, steps, mu, device):
    from diffusers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler
    kwargs = dict(device=device, mu=mu)
    if isinstance(scheduler, FlowMatchHeunDiscreteScheduler):
        oracle = FlowMatchEulerDiscreteScheduler.from_config(dict(scheduler.config))
        oracle.set_timesteps(sigmas=np.linspace(1, 1 / steps, steps), **kwargs)
        scheduler.set_timesteps(steps, device=device)
        scheduler.sigmas = torch.cat((oracle.sigmas[:1], oracle.sigmas[1:-1].repeat_interleave(2), oracle.sigmas[-1:]))
        scheduler.timesteps = torch.cat((oracle.timesteps[:1], oracle.timesteps[1:].repeat_interleave(2)))
    else:
        scheduler.set_timesteps(sigmas=np.linspace(1, 1 / steps, steps), **kwargs)
    scheduler.set_begin_index(0)
    return scheduler.timesteps


class SyntheticVAE(torch.nn.Module):
    spatial_scale_factor = 8
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(latent_channels=4, scaling_factor=1., shift_factor=0.)
        self.last = None
    @property
    def dtype(self): return self.anchor.dtype
    def encode(self, pixels):
        value = F.interpolate(pixels.float(), scale_factor=1 / 8)
        value = torch.cat((value, value[:, :1]), dim=1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:value))
    def decode(self, latent, return_dict=False):
        self.last = latent.detach().float().cpu().clone()
        return (F.interpolate(latent[:, :3].float(), scale_factor=8),)


def ids(h, w, device):
    return torch.cartesian_prod(torch.tensor([0], device=device), torch.arange(h, device=device),
                               torch.arange(w, device=device), torch.tensor([0], device=device))[None]


def make_flux(device, dtype):
    from diffusers import Flux2Transformer2DModel
    model = Flux2Transformer2DModel(num_layers=2, num_single_layers=2, in_channels=16,
        num_attention_heads=2, attention_head_dim=8, axes_dims_rope=(2,2,2,2),
        joint_attention_dim=12, timestep_guidance_channels=8, mlp_ratio=1, guidance_embeds=True)
    return model.to(device=device, dtype=dtype)


def make_z(device, dtype):
    from core.models.zimage_transformer import ZImageTransformer2DModel
    return ZImageTransformer2DModel(in_channels=4, dim=24, n_layers=2, n_refiner_layers=1,
        n_heads=2, n_kv_heads=2, cap_feat_dim=12, axes_dims=[4,4,4], axes_lens=[128,64,64]).to(device=device,dtype=dtype)


def scheduler_snapshot(value):
    return dict(config=copy.deepcopy(dict(value.config)), index=value.step_index,
                sigmas=value.sigmas.detach().cpu().tolist(), timesteps=value.timesteps.detach().cpu().tolist())


def image_from_latent(value):
    value = value.detach().float().cpu()
    if value.ndim == 3:
        value = value.transpose(1, 2).reshape(1, 16, 4, 6)[:, :3]
    else:
        value = value[:, :3]
    array = ((F.interpolate(value, size=(64,96)).clamp(-1,1)[0].permute(1,2,0) + 1) * 127.5).byte().numpy()
    return Image.fromarray(array)


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)


def measure(device, function):
    sync(device)
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    result=function()
    sync(device)
    metrics=dict(seconds=time.perf_counter()-start)
    if device.type=='cuda':
        metrics.update(peak_allocated=torch.cuda.max_memory_allocated(device), peak_reserved=torch.cuda.max_memory_reserved(device))
    return result,metrics


def flux_case(route, device, dtype, folder, cancel=False):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.pipeline_backends import flux2 as backend
    class Owner(backend.Flux2Mixin):
        cancel_requested=False
        def _load_lora_flux2(self,*a): pass
        def _flux2_rewiring_metadata(self,*a): pass
        def _flux2_te_quantization_with_lora(self,value): return value
        def _flux2_runtime_int8(self,params,transformer,**kwargs): return transformer
        def _flux2_negpip_eligible(self,*a): return False
        def _flux2_build_fbcache(self,*a,**kw): return None
        def _flux2_cleanup(self,*a,**kw): pass
        def _apply_vae_tiling(self,*a): pass
        def _flux2_encode_conditioning(self,*a):
            text=torch.zeros(1,3,12,device=device,dtype=dtype)
            return (text,ids(1,3,device),text.clone(),ids(1,3,device),None,None),False,False,''
    owner=Owner();owner.device=device;owner.cancel_requested=cancel
    original=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    owner.flux2_components=dict(transformer=make_flux(device,dtype).eval(),vae=SyntheticVAE(),
        text_encoder=torch.nn.Linear(12,12),tokenizer=None,scheduler=original,config={})
    before=scheduler_snapshot(original)
    params=dict(prompt='synthetic acceptance',height=64,width=96,steps=8,cfg_scale=2.,seed=63,
                ancestral_seed=63,denoising_strength=.75,attention_type='native')
    initial=Image.new('RGB',(96,64),'blue')
    def generate():
        if route=='txt2img':return owner._generate_txt2img_flux2(dict(params))
        if route=='img2img':return owner._generate_img2img_flux2(dict(params),initial)
        return owner._generate_inpaint_flux2(dict(params),initial,Image.new('L',initial.size,128))
    outputs={};metrics={}
    for variant in (('candidate',) if cancel else ('legacy','candidate','reference')):
        def setup(scheduler,steps,tokens,where):
            if variant=='legacy':
                scheduler.set_timesteps(steps,device=where,mu=reference_mu(tokens,steps))
                scheduler.set_begin_index(0);return scheduler.timesteps
            return reference_schedule(scheduler,steps,reference_mu(tokens,steps),where)
        with ExitStack() as stack:
            stack.enter_context(patch.object(backend,'_vae_normalize',side_effect=lambda x,vae:x))
            stack.enter_context(patch.object(backend,'_vae_denormalize',side_effect=lambda x,vae:x))
            stack.enter_context(patch('core.vram_optimization.move_flux2_transformer_to_gpu',side_effect=lambda model,*a,**kw:model.to(device)))
            if variant!='candidate':stack.enter_context(patch.object(backend,'prepare_schedule',side_effect=setup))
            torch.manual_seed(606)
            if cancel:
                try:generate()
                except RuntimeError as exc:assert 'cancel' in str(exc).lower()
                else:raise AssertionError('Expected generation cancellation')
            else:
                result,metrics[variant]=measure(device,generate)
                result[0].save(folder/(variant+'.png'))
                outputs[variant]=owner.flux2_components['vae'].last.clone()
        assert scheduler_snapshot(original)==before
    if cancel:return dict(cancelled=True,source_scheduler_unchanged=True)
    torch.testing.assert_close(outputs['candidate'],outputs['reference'],rtol=1e-5,atol=1e-5)
    return dict(metrics=metrics,reference_max_abs=float((outputs['candidate']-outputs['reference']).abs().max()),
                legacy_max_abs=float((outputs['candidate']-outputs['legacy']).abs().max()),source_scheduler_unchanged=True)


def z_case(algorithm,device,dtype,folder,cancel=False):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.pipeline_backends import zimage as backend
    owner=backend.ZImageMixin();owner.device=device;owner.cancel_requested=cancel
    base=FlowMatchEulerDiscreteScheduler(shift=3.)
    owner.zimage_components=dict(transformer=make_z(device,dtype).eval(),vae=SyntheticVAE(),scheduler=base)
    before=scheduler_snapshot(base);outputs={};metrics={}
    variants=('candidate',) if cancel else (('candidate','reference') if algorithm=='heun' else ('legacy','candidate','reference'))
    for variant in variants:
        scheduler=owner._get_zimage_scheduler(algorithm)
        def setup(value,steps,h,w,where):
            if variant=='legacy':
                value.sigma_min=0.;value.set_timesteps(steps,device=where,mu=1.15)
                value.set_begin_index(0);return value.timesteps
            return reference_schedule(value,steps,1.15,where)
        def generate():
            return owner._zimage_denoising_loop(owner.zimage_components['transformer'],scheduler,
                [torch.zeros(3,12,device=device,dtype=dtype)],None,64,96,8,1.,False,
                torch.Generator(device=device).manual_seed(42),None,None)
        with ExitStack() as stack:
            if variant!='candidate':stack.enter_context(patch.object(backend,'prepare_schedule',side_effect=setup))
            torch.manual_seed(607)
            if cancel:
                try:generate()
                except RuntimeError as exc:assert 'cancel' in str(exc).lower()
                else:raise AssertionError('Expected generation cancellation')
            else:
                latent,metrics[variant]=measure(device,generate)
                outputs[variant]=latent.detach().float().cpu()
                image_from_latent(outputs[variant]).save(folder/(variant+'.png'))
                del latent
        assert scheduler_snapshot(base)==before
    if cancel:return dict(cancelled=True,source_scheduler_unchanged=True)
    torch.testing.assert_close(outputs['candidate'],outputs['reference'],rtol=1e-5,atol=1e-5)
    return dict(metrics=metrics,reference_max_abs=float((outputs['candidate']-outputs['reference']).abs().max()),
                legacy_max_abs=None if algorithm=='heun' else float((outputs['candidate']-outputs['legacy']).abs().max()),
                source_scheduler_unchanged=True,legacy_heun_comparison='not claimed' if algorithm=='heun' else None)


def preview_case(architecture,device,dtype,folder):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from core.training.ops import flux2_ops,zimage_ops
    flux=architecture=='flux'
    dtype = dtype if flux else torch.float32
    model=(make_flux if flux else make_z)(device,dtype).train()
    trainer=SimpleNamespace(transformer=model,transformer_original=model,device=device,log_prefix='[FlowProbe]',
        vae=SyntheticVAE().eval(),text_encoder=torch.nn.Linear(12,12).eval(),vae_dtype=torch.float32,
        training_dtype=dtype,mixed_precision=dtype!=torch.float32,output_dir=folder,
        wiring=SimpleNamespace(latent_channels=4,vae_scale_factor=8),
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=flux,shift=1. if flux else 3.))
    trainer.noise_scheduler=trainer.scheduler
    trainer.optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    captured=[]
    def encode(*args):
        return (torch.zeros(1,3,12,device=device,dtype=dtype),ids(1,3,device))
    trainer.encode_prompt_zimage=lambda *args:(torch.zeros(3,12,device=device,dtype=dtype),torch.ones(3,device=device,dtype=torch.bool))
    def decode(_trainer,latent,*args):
        captured.append(latent.detach().float().cpu().clone())
        return image_from_latent(latent)
    def update():
        trainer.optimizer.zero_grad(set_to_none=True)
        previous=[p.detach().clone() for p in model.parameters()]
        if flux:
            x=torch.linspace(-1,1,24*16,device=device,dtype=dtype).reshape(1,24,16)
            predicted=model(hidden_states=x,encoder_hidden_states=torch.zeros(1,3,12,device=device,dtype=dtype),
                timestep=torch.tensor([.5],device=device,dtype=dtype),img_ids=ids(4,6,device),txt_ids=ids(1,3,device),
                guidance=torch.ones(1,device=device,dtype=dtype),return_dict=False)[0]
        else:
            x=torch.linspace(-1,1,4*8*12,device=device,dtype=dtype).reshape(4,1,8,12)
            predicted=torch.stack(model([x],torch.tensor([.5],device=device,dtype=dtype),[torch.zeros(3,12,device=device,dtype=dtype)])[0])
        loss=predicted.float().square().mean();loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        trainer.optimizer.step()
        assert any(not torch.equal(old,p) for old,p in zip(previous,model.parameters()))
        return float(loss.detach())
    first=update()
    source=scheduler_snapshot(trainer.scheduler)
    states=copy.deepcopy(trainer.optimizer.state_dict())
    cpu_rng=torch.get_rng_state().clone()
    gpu_rng=torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
    with ExitStack() as stack:
        stack.enter_context(patch.object(flux2_ops,'_flux2_encode_prompt_for_sample',side_effect=encode))
        stack.enter_context(patch.object(flux2_ops,'_decode_flux2_latents',side_effect=decode))
        stack.enter_context(patch.object(zimage_ops,'_decode_zimage_latents',side_effect=decode))
        result,metrics=measure(device,lambda:(flux2_ops if flux else zimage_ops).generate_sample(
            trainer,'synthetic acceptance',height=64,width=96,num_inference_steps=8,guidance_scale=1.,seed=42))
    result.save(folder/'preview.png')
    assert scheduler_snapshot(trainer.scheduler)==source
    assert torch.equal(cpu_rng,torch.get_rng_state())
    if gpu_rng is not None:assert torch.equal(gpu_rng,torch.cuda.get_rng_state(device))
    actual=trainer.optimizer.state_dict()
    assert actual['param_groups']==states['param_groups']
    for key,values in states['state'].items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):assert torch.equal(value,actual['state'][key][name])
            else:assert value==actual['state'][key][name]
    assert model.training and not trainer.text_encoder.training and not trainer.vae.training
    second=update()
    return dict(owned_dtype=str(dtype),loss_before=first,loss_after=second,preview_metrics=metrics,
                source_scheduler_unchanged=True,optimizer_preserved=True,rng_preserved=True,
                modes_preserved=True,actual_updates=2,latent_finite=bool(torch.isfinite(captured[0]).all()))


def release(device):
    gc.collect()
    if device.type!='cuda':return dict(allocated=0,reserved=0)
    sync(device)
    clear=getattr(torch._C,'_cuda_clearCublasWorkspaces',None)
    if clear is not None:clear()
    torch.cuda.empty_cache()
    return dict(allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',choices=CASES,action='append')
    args=parser.parse_args()
    cases=args.case if args.case else list(CASES)
    if not args.execute:
        print(json.dumps(dict(dry_run=True,cases=cases,device=args.device,output=str(args.output))))
        return
    assert not args.output.exists(),'Fresh output required; preserve failed attempts'
    args.output.mkdir(parents=True)
    device=torch.device(args.device)
    if device.type=='cpu':
        torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None
        torch._C._cuda_init=lambda *a,**k:None
        torch.cuda.is_available=lambda:False
    dtype=torch.bfloat16 if device.type=='cuda' else torch.float32
    torch.set_num_threads(2)
    receipt=dict(complete=False,device=str(device),dtype=str(dtype),cases=[],
        boundary='Tiny real DiTs; synthetic conditioning/codec. No official-weight image quality acceptance.')
    write(args.output/'receipt.json',receipt)
    for name in cases:
        folder=args.output/name;folder.mkdir()
        write(args.output/'live.json',dict(case=name,started=time.time(),pid=__import__('os').getpid()))
        torch.manual_seed(812)
        try:
            if 'preview' in name:result=preview_case(name.split('-')[0],device,dtype,folder)
            elif name.startswith('flux-'):result=flux_case('txt2img' if name.endswith('cancel') else name.split('-')[1],device,dtype,folder,name.endswith('cancel'))
            else:result=z_case('euler' if name.endswith('cancel') else name.removeprefix('z-'),device,dtype,folder,name.endswith('cancel'))
            cleanup=release(device)
            assert cleanup==dict(allocated=0,reserved=0),cleanup
            receipt['cases'].append(dict(name=name,passed=True,result=result,release=cleanup))
        except BaseException:
            (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
            receipt['cases'].append(dict(name=name,passed=False,error_log=str(folder/'error.log')))
            write(args.output/'receipt.json',receipt)
            raise
        write(args.output/'receipt.json',receipt)
        print('CASE_PASSED',name,flush=True)
    receipt['complete']=True
    receipt['cuda_initialized']=torch.cuda.is_initialized()
    write(args.output/'receipt.json',receipt)
    write(args.output/'live.json',dict(complete=True,pid=__import__('os').getpid()))
    print('COMPLETE',len(cases),flush=True)


if __name__=='__main__':main()
