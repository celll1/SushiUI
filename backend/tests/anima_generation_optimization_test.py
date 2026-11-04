"""CPU numerical, branch ownership and release oracles for generation options."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch

class OptimizationTests(unittest.TestCase):
    def setUp(self):
        for owner, name, value in (
            (torch.cuda, 'get_device_capability', lambda *a, **k: (8, 9)),
            (torch.cuda, '_lazy_init', lambda *a, **k: None),
            (torch._C, '_cuda_init', lambda *a, **k: None),
            (torch.cuda, 'is_available', lambda: False),
        ):
            guard=patch.object(owner,name,value);guard.start();self.addCleanup(guard.stop)
        torch.set_num_threads(2)

    def test_packing_order_shape_none_and_nonmutation(self):
        from core.inference.cfg_batch import pack_conditions
        p=dict(x=torch.ones(1,3,4),mask=None);n=dict(x=torch.zeros(1,3,4),mask=None)
        packed=pack_conditions(p,n)
        self.assertTrue(torch.equal(packed['x'][0],p['x'][0]))
        self.assertTrue(torch.equal(packed['x'][1],n['x'][0]))
        self.assertIsNone(packed['mask'])
        for bad in (dict(x=torch.ones(1,4,4),mask=None),dict(x=torch.ones(2,3,4),mask=None),dict(x=p['x'])):
            with self.assertRaises(ValueError):pack_conditions(p,bad)

    def test_pointwise_precision_and_grad_bypass(self):
        from core.inference.pointwise import modulate,gated_residual,fusion_scope,_compiled
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            with self.subTest(dtype=dtype):
                x=torch.randn(2,3,8).to(dtype);scale=torch.randn(2,1,8).to(dtype);shift=scale+1
                with patch('torch.compile',side_effect=AssertionError('CPU must not compile')),fusion_scope({}):
                    self.assertTrue(torch.equal(modulate(x,scale,shift),x*(1+scale)+shift))
                    self.assertTrue(torch.equal(gated_residual(x,scale,x),x+scale*x))
        x=torch.randn(2,3,requires_grad=True)
        with fusion_scope({}):gated_residual(x,x,x).sum().backward()
        torch.testing.assert_close(x.grad,1+2*x)
        _compiled.cache_clear()
        with patch('torch.compile',return_value='compiled') as compile:
            self.assertEqual(_compiled('modulate'),'compiled')
            self.assertTrue(compile.call_args.kwargs['options']['emulate_precision_casts'])
            self.assertFalse(compile.call_args.kwargs['options']['triton.cudagraphs'])
        _compiled.cache_clear()

    def test_fusion_exception_restores_scope(self):
        from core.models.anima.generation_optimization import optimized_sampler
        from core.inference.pointwise import _ACTIVE
        @optimized_sampler
        def run(spectrum_params):
            self.assertIsNotNone(_ACTIVE.get())
            raise InterruptedError('cancel')
        options=dict(anima_fuse_pointwise=True)
        with self.assertRaises(InterruptedError):run(options)
        self.assertIsNone(_ACTIVE.get());self.assertTrue(options['anima_fusion_actual']['restored'])

    def test_admission_refuses_branch_state(self):
        from core.models.anima.generation_optimization import cfg_pair
        model=torch.nn.Linear(1,1).eval();p=dict(x=torch.ones(1,3,4))
        for extra in (dict(do_cfg=False),dict(wrapped=True),dict(reference=True),dict(alignment={'noise':1})):
            opts=dict(anima_cfg_batch=True);kw=dict(do_cfg=True,wrapped=False,reference=False,alignment={});kw.update(extra)
            with torch.no_grad():self.assertIsNone(cfg_pair(model,opts,p,p,**kw))
            self.assertFalse(opts['anima_cfg_batch_actual']['applied'])
        for special in ('fbcache_enable','spectrum_enable'):
            opts=dict(anima_cfg_batch=True);opts[special]=True
            with torch.no_grad():self.assertIsNone(cfg_pair(model,opts,p,p,do_cfg=True,wrapped=False,reference=False,alignment={}))

    def test_sampler_modes_forward_count_and_finite_outputs(self):
        from core.models.anima import anima_pipeline_ops as ops
        from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
        from core.models.anima.anima_models import Anima
        for mode in ('txt2img','img2img','inpaint'):
            model=Anima(max_img_h=32,max_img_w=32,max_frames=1,in_channels=4,out_channels=4,model_channels=24,num_blocks=2,num_heads=2,mlp_ratio=1.,crossattn_emb_channels=12,use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False).eval();calls=[]
            original=model.forward
            def forward(*args,**kw):
                calls.append(kw['x'].shape[0]);return original(*args,**kw)
            model.forward=forward
            cond=dict(prompt_embeds=torch.randn(1,3,12),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
            uncond=dict(cond,prompt_embeds=torch.zeros(1,3,12))
            reference=None
            for batched in (False,True):
                calls.clear();options=dict(anima_cfg_batch=batched,anima_fuse_pointwise=True)
                kw=dict(transformer=model,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,uncond_embeds=uncond,
                    num_inference_steps=2,guidance_scale=3.,spectrum_params=options,
                    generator=torch.Generator().manual_seed(7),device='cpu',dtype=torch.float32)
                if mode=='txt2img':kw.update(height=64,width=64)
                else:kw.update(init_latents=torch.zeros(1,4,1,4,4),denoising_strength=1.)
                if mode=='inpaint':kw['mask_latents']=torch.ones(1,1,1,4,4)
                value=getattr(ops,'sample_'+mode)(**kw)
                self.assertTrue(torch.isfinite(value).all())
                if batched:
                    self.assertEqual(calls,[2,2]);torch.testing.assert_close(value,reference,atol=2e-5,rtol=2e-5)
                    self.assertEqual(options['anima_cfg_batch_actual']['calls'],2)
                else:self.assertEqual(calls,[1,1,1,1]);reference=value

    def test_allocator_retains_only_owned_bounded_hot_workspace(self):
        from core.keep_hot import trim_allocator,mark_resident
        manager=SimpleNamespace();mark_resident(manager,'transformer','key')
        options=dict(keep_models_hot=True,anima_reuse_allocator=True)
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.memory_reserved',return_value=1024**3), \
             patch('torch.cuda.memory_allocated',return_value=0),patch('torch.cuda.mem_get_info',return_value=(4*1024**3,24*1024**3)), \
             patch('torch.cuda.empty_cache') as trim:
            self.assertTrue(trim_allocator(manager,options,'key',reuse_allowed=True));trim.assert_not_called()
            self.assertFalse(trim_allocator(manager,options,'wrong',reuse_allowed=True))
            self.assertFalse(trim_allocator(manager,options,'key',reuse_allowed=False))
            with patch('torch.cuda.memory_reserved',return_value=3*1024**3):
                self.assertFalse(trim_allocator(manager,options,'key',reuse_allowed=True))
            with patch('torch.cuda.mem_get_info',return_value=(1024,24*1024**3)):
                self.assertFalse(trim_allocator(manager,options,'key',reuse_allowed=True))
            self.assertEqual(trim.call_count,4)

    def test_contract_transport_and_metadata_census(self):
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        from api.param_defaults import GENERATION_DEFAULTS,OUTPAINT_DEFAULTS
        import yaml
        schema=yaml.safe_load((root/'openapi.yaml').read_text(encoding='utf-8'))
        for name in ('anima_cfg_batch','anima_fuse_pointwise','anima_reuse_allocator'):
            self.assertFalse(GENERATION_DEFAULTS[name]);self.assertFalse(OUTPAINT_DEFAULTS[name])
            routes=(root/'backend/api/routes.py').read_text(encoding='utf-8')
            self.assertEqual(routes.count(name+': bool = Form('),4)
            self.assertEqual(routes.count('"'+name+'": '+name+','),4)
            api=(root/'frontend/src/utils/api.ts').read_text(encoding='utf-8')
            self.assertEqual(api.count('appendImageOptimizationFlags(formData, paramsWithImages)'),4)
            transport=(root/'frontend/src/utils/imageGenerationTransport.ts').read_text(encoding='utf-8')
            self.assertIn('"'+name+'"',transport)
            self.assertIn('form.append(key, String(params[key]))',transport)
            self.assertIn('        '+name+':',(root/'openapi.yaml').read_text(encoding='utf-8'))
            self.assertIn('"'+name+'"',(root/'backend/utils/image_utils.py').read_text(encoding='utf-8'))
        self.assertFalse(torch.cuda.is_initialized())

    def test_compiler_failure_is_bounded_and_eager(self):
        from core.inference.pointwise import fusion_scope,_dispatch
        record={}
        fake=SimpleNamespace(is_cuda=True)
        with torch.no_grad(),fusion_scope(record),patch('core.inference.pointwise._compiled',side_effect=RuntimeError('compiler missing')) as compiler, \
             patch('core.keep_hot._add_generation_warning') as warning:
            for _ in range(2):self.assertEqual(_dispatch('modulate',lambda x:7,fake),7)
            self.assertEqual(compiler.call_count,1);self.assertEqual(warning.call_count,1)
        self.assertIn('compiler missing',record['failed'])

    def test_real_28_block_multiscale_batch_and_weight_immutability(self):
        from anima_multiscale_overfit_test import model
        from examples.anima_multiscale_overfit_support import configure
        from core.models.anima.generation_optimization import predict_pair
        from core.inference.cfg_batch import pack_conditions
        for dtype in (torch.float32,torch.bfloat16):
            net=model();configure(net,'6f16c6f_cnn16',8)
            with torch.no_grad():
                net.rewiring_detail_gates.regions['middle'].coefficients.copy_(torch.tensor([.1,.03,-.02,.04]))
                for name,weight in net.rewiring_multiscale.named_parameters():
                    if name.endswith(('conv2.weight','feedback.weight')):torch.nn.init.normal_(weight,std=.01)
            net=net.to(dtype=dtype).eval()
            before={k:v.clone() for k,v in net.state_dict().items()}
            x=torch.randn(1,2,1,8,8,dtype=dtype);t=torch.tensor([.4],dtype=dtype)
            p=dict(prompt_embeds=torch.randn(1,3,12,dtype=dtype),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
            n=dict(p,prompt_embeds=torch.zeros_like(p['prompt_embeds']))
            opts=dict(anima_cfg_batch_actual=dict(calls=0))
            with torch.no_grad():
                mask=x.new_zeros(1,1,8,8)
                a,b=predict_pair(net,pack_conditions(p,n),x,t,mask,opts)
                c=net(x,t,p['prompt_embeds'],padding_mask=mask);d=net(x,t,n['prompt_embeds'],padding_mask=mask)
            self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
            torch.testing.assert_close(a,c,atol=.03 if dtype==torch.bfloat16 else 2e-5,rtol=.03 if dtype==torch.bfloat16 else 2e-5)
            torch.testing.assert_close(b,d,atol=.03 if dtype==torch.bfloat16 else 2e-5,rtol=.03 if dtype==torch.bfloat16 else 2e-5)
            self.assertTrue(all(torch.equal(v,net.state_dict()[k]) for k,v in before.items()))

    def test_model_change_drops_owned_allocator_workspace(self):
        from core.keep_hot import invalidate_if_model_changed,mark_resident
        manager=SimpleNamespace();mark_resident(manager,'transformer','old')
        manager._keep_hot['allocator_reuse']=True
        with patch('core.keep_hot.compute_model_key',return_value='new'),patch('torch.cuda.is_available',return_value=True), \
             patch('torch.cuda.empty_cache') as trim:
            offload=[];invalidate_if_model_changed(manager,{},lambda:offload.append(1))
            self.assertEqual(offload,[1]);trim.assert_called_once()
            self.assertFalse(manager._keep_hot['resident'])
            self.assertNotIn('allocator_reuse',manager._keep_hot)

    def test_device_errors_unwind_instead_of_retrying_eager(self):
        from core.inference.pointwise import fusion_scope,_dispatch
        for error in (torch.OutOfMemoryError('simulated OOM'),RuntimeError('CUDA error: illegal memory access')):
            with torch.no_grad(),fusion_scope({}),patch('core.inference.pointwise._compiled',side_effect=error), \
                 patch('core.keep_hot._add_generation_warning') as warning:
                with self.assertRaises(type(error)):_dispatch('modulate',lambda x:7,SimpleNamespace(is_cuda=True))
                warning.assert_not_called()

    def test_explicit_release_covers_scheduler_and_library_workspaces(self):
        from core.keep_hot import offload_scheduler_state,clear_blas_workspaces
        scheduler=SimpleNamespace(set_timesteps=lambda:None,sigmas=torch.ones(5),timesteps=torch.ones(4))
        self.assertEqual(offload_scheduler_state(scheduler),0)
        with patch.object(torch.Tensor,'is_cuda',property(lambda self:True)):
            self.assertEqual(offload_scheduler_state(scheduler),36)
        self.assertEqual(scheduler.sigmas.device.type,'cpu')
        self.assertEqual(offload_scheduler_state(SimpleNamespace(sigmas=torch.ones(5))),0)
        with patch('torch.cuda.is_available',return_value=True),patch.object(torch._C,'_cuda_clearCublasWorkspaces') as clear:
            self.assertTrue(clear_blas_workspaces());clear.assert_called_once()
        with patch.object(torch._C,'_cuda_clearCublasWorkspaces',None):
            self.assertFalse(clear_blas_workspaces())
