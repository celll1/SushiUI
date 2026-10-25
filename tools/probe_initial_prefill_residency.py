"""Synthetic shared prefill ownership probe; CPU by default, explicit --execute for CUDA."""
import argparse
import ast
import gc
import json
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'backend'))
    import torch
    if not args.execute:
        torch.cuda.is_available=lambda:False
        torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None
        torch._C._cuda_init=lambda *a,**k:None
    from core.training import optimizer_residency as residency
    from core.training.sample_occurrence import source_identity,text_buffer_key
    from core.training.startup_timing import startup_stage
    from PIL import Image
    device=torch.device('cuda:0' if args.execute else 'cpu')
    tree=ast.parse((root/'backend/core/training/base_trainer.py').read_text(encoding='utf-8'))
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and any(
        isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Name)
        and i.context_expr.func.id=='initial_prefill_residency' for i in n.items))
    function=ast.parse('def invoke():\n    pass').body[0]
    function.body=[block,ast.parse('return swap_buffer,latent_swap_buffer').body[0]]
    code=compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'real-prefill-block','exec')
    def check(text,trained,failure):
        torch.manual_seed(185)
        models=[torch.nn.Linear(32,32).to(device) for _ in range(3)]
        main,te,te2=models
        opts=[torch.optim.AdamW([main.weight],lr=.001),torch.optim.AdamW([main.bias],lr=.001)]
        if trained:opts.append(torch.optim.AdamW(te2.parameters(),lr=.001))
        parameter_ids={id(parameter) for model in (main,te2) for parameter in model.parameters()}
        for opt in opts:
            for group in opt.param_groups:
                for parameter in group['params']:parameter.grad=torch.ones_like(parameter)
            opt.step();opt.zero_grad(set_to_none=True)
        def snapshot():
            return [(tensor.device,tensor.detach().cpu().clone()) for opt in opts for state in opt.state.values() for tensor in state.values()]
        before=snapshot();events=[]
        owner=SimpleNamespace(optimizer=opts[0],fused_optimizer_groups=SimpleNamespace(optimizers=opts),
            _main_model_module=lambda:main,is_sdxl=True,is_moss_image=False,device=device,
            text_encoder=te,text_encoder_2=te2,arch=SimpleNamespace(cfg_null_stage='caption'),
            log_prefix='[synthetic SDXL ownership]',debug_vram=False,_temporal_spec=lambda:None,_aux_to_cpu=lambda x:x)
        def move_model(where):events.append(('main',where));main.to(where)
        def move_text(where):events.append(('text',where));te.to(where);te2.to(where)
        owner.move_main_model_to_cpu=lambda:move_model('cpu')
        owner.move_main_model_to_gpu=lambda:move_model(device)
        owner.move_text_encoder_to_cpu=lambda:move_text('cpu')
        owner.move_text_encoder_to_gpu=lambda:move_text(device)
        owner.move_vae_to_cpu=lambda:events.append(('vae','cpu'))
        owner.move_vae_to_gpu=lambda:events.append(('vae',str(device)))
        def relocate(opt,target):
            for state in opt.state.values():
                for key,value in list(state.items()):
                    if value.device.type!='cpu' or key!='step':state[key]=value.to(target)
        owner._relocate_main_model_optimizer_state=lambda target:[relocate(opt,target) for opt in opts[:2]]
        owner._relocate_text_encoder_optimizer_state=lambda target:[relocate(opt,target) for opt in opts[2:]]
        def caption(*a,**kw):
            with torch.no_grad():return te(torch.ones(1,32,device=device)),{'pooled':te2(torch.ones(1,32,device=device)).cpu()}
        def latent(**kw):
            if failure=='encode':raise ValueError('injected encode failure')
            if failure=='cancel':raise KeyboardInterrupt('injected cancellation')
            return torch.randn(1,4,4,device=device)
        owner.encode_caption=caption;owner.encode_image=latent;owner._check_stop_requested=lambda:None
        items=[({'image_path':'synthetic.png','caption':'synthetic','width':32,'height':32},SimpleNamespace(unique_id='fixture'))]
        namespace=dict(self=owner,batches=[items],swap_buffer={} if text else None,
            text_encoding_mode='swap_onthefly' if text else 'onthefly_gpu',latent_encoding_mode='swap_onthefly',
            text_encoding_swap_interval=1,latent_encoding_swap_interval=1,progress_callback=lambda **k:None,
            _cfg_null_rate=0,use_reference_images=False,bucket_strategy='fit',
            initial_prefill_residency=residency.initial_prefill_residency,nullcontext=nullcontext,startup_stage=startup_stage,
            torch=torch,tqdm=lambda values,**kw:values,text_buffer_key=text_buffer_key,source_identity=source_identity,
            Image=SimpleNamespace(open=lambda path:Image.new('RGB',(32,32))),log_reuse=lambda owner:None)
        exec(code,namespace)
        try:
            buffers=namespace['invoke']();assert failure is None
            assert len(buffers[1])==1 and (not text or len(buffers[0])==1)
        except (ValueError,KeyboardInterrupt) as error:
            assert failure and 'injected' in str(error)
        after=snapshot()
        assert len(before)==len(after)
        for (old_device,old),(new_device,new) in zip(before,after):
            assert old_device==new_device
            torch.testing.assert_close(old,new,rtol=0,atol=0)
        assert next(main.parameters()).device==device
        assert {id(parameter) for model in (main,te2) for parameter in model.parameters()}==parameter_ids
        expected_text=device if trained else torch.device('cpu')
        assert next(te2.parameters()).device==expected_text
        for opt in opts:
            previous=[parameter.detach().cpu().clone() for group in opt.param_groups for parameter in group['params']]
            for group in opt.param_groups:
                for parameter in group['params']:parameter.grad=torch.ones_like(parameter)
            opt.step()
            assert all(torch.isfinite(p).all() for group in opt.param_groups for p in group['params'])
            assert all(not torch.equal(old,parameter.detach().cpu()) for old,parameter in zip(previous,
                [parameter for group in opt.param_groups for parameter in group['params']]))
        return dict(text_swap=text,trained_te2=trained,failure=failure,state_exact=True,next_update_finite=True)
    result=dict(complete=False,execute=args.execute,scope='Synthetic SDXL paired-encoder ownership; not official SDXL quality or speed',cases=[])
    for text,trained in [(True,False),(False,True)]:
        for failure in [None,'encode','cancel']:result['cases'].append(check(text,trained,failure))
    gc.collect()
    if args.execute:
        from core.keep_hot import clear_blas_workspaces
        result['blas_pool_cleared']=clear_blas_workspaces()
        torch.cuda.synchronize();torch.cuda.empty_cache()
        result['allocated_after']=torch.cuda.memory_allocated();result['reserved_after']=torch.cuda.memory_reserved()
        assert result['allocated_after']==result['reserved_after']==0
    else:assert not torch.cuda.is_initialized()
    result['complete']=True;args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('PREFILL_OWNERSHIP_COMPLETE',len(result['cases']),args.execute)


if __name__=='__main__':main()
