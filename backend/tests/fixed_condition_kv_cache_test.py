"""CPU numerical/lifecycle oracles; production weights and CUDA are untouched."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(2)

from core.inference.fixed_kv_cache import fixed_kv_scope, cached_condition, cross_kv_generation, _ACTIVE
from core.inference.attention_processors import UnifiedAttnProcessor
from core.models.anima.anima_models import Attention as AnimaAttention, Anima
from diffusers.models.attention_processor import Attention
from core.models.yue2.vendor.modeling_yue2 import YuE2Config, YuE2ForCausalLM
from core.models.yue2.vendor.nar import CachedNAR, song_chunks


class SharedCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.proj = torch.nn.Linear(8, 8).eval()
        self.source = torch.randn(1, 4, 8)

    def value(self, source=None):
        source = self.source if source is None else source
        return cached_condition(self.proj, (source,), (self.proj,), lambda: (self.proj(source),), tag="test")[0]

    def test_hits_invalidation_and_no_serialized_state(self):
        keys = set(self.proj.state_dict())
        with torch.no_grad(), fixed_kv_scope(4096) as cache:
            first = self.value()
            self.assertIs(first, self.value())
            self.source.add_(1)
            self.assertIsNot(first, self.value())
            self.proj.weight.add_(.01)
            changed = self.value()
            self.assertIs(changed, self.value())
            self.proj.strength = .7
            self.assertIsNot(changed, self.value())
            torch.testing.assert_close(self.value(), self.proj(self.source), atol=0, rtol=0)
        self.assertEqual(cache.metrics.retained_bytes, 0)
        self.assertEqual(cache.entries, {})
        self.assertEqual(set(self.proj.state_dict()), keys)

    def test_training_graph_is_not_detached_or_reused(self):
        with fixed_kv_scope(4096) as cache:
            first, second = self.value(), self.value()
            self.assertIsNot(first, second)
            (first.sum() + second.sum()).backward()
            self.assertIsNotNone(self.proj.weight.grad)
            self.assertEqual(cache.metrics.retained_bytes, 0)

    def test_budget_output_mutation_and_autocast(self):
        with torch.no_grad(), fixed_kv_scope(4096) as cache:
            first = self.value()
            first.add_(100)
            torch.testing.assert_close(self.value(), self.proj(self.source), atol=0, rtol=0)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.assertEqual(self.value().dtype, torch.bfloat16)
            self.assertEqual(self.value().dtype, torch.float32)
        with torch.no_grad(), fixed_kv_scope(1) as cache:
            self.value(); self.value()
            self.assertEqual(cache.metrics.retained_bytes, 0)
            self.assertEqual(cache.metrics.calls["bypass:budget"], 2)

    def test_inference_tensor_unknown_mutations_are_bypassed(self):
        with torch.inference_mode():
            source = torch.randn(1, 4, 8)
            with fixed_kv_scope(4096) as cache:
                self.value(source); source.add_(1); actual = self.value(source)
                torch.testing.assert_close(actual, self.proj(source))
                self.assertFalse(cache.entries)

    def test_nested_scopes_and_exception_release(self):
        source = self.source
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with torch.no_grad(), fixed_kv_scope(4096) as outer:
                first = self.value()
                with fixed_kv_scope(4096) as inner:
                    self.assertIsNot(first, self.value())
                self.assertIs(first, self.value())
                raise RuntimeError("cancelled")
        self.assertIsNone(_ACTIVE.get())
        self.assertEqual(outer.metrics.retained_bytes, 0)
        self.assertEqual(inner.metrics.retained_bytes, 0)
        self.source = None
        ref = weakref.ref(source)
        del source
        gc.collect()
        self.assertIsNone(ref())

    def test_decorator_off_compile_and_teardown_metadata(self):
        class Driver:
            current_model_info = {"type": "sdxl"}
            @cross_kv_generation
            def generate(self, params):
                params["scope_seen"] = _ACTIVE.get() is not None
                if params.get("fail"):
                    raise RuntimeError("cancelled")
        driver = Driver()
        params = {}
        driver.generate(params)
        self.assertFalse(params["scope_seen"])
        params = {"cross_attention_kv_cache": True, "use_torch_compile": True}
        driver.generate(params)
        self.assertFalse(params["scope_seen"])
        params = {"cross_attention_kv_cache": True, "fail": True}
        with self.assertRaises(RuntimeError): driver.generate(params)
        self.assertEqual(params["cross_attention_kv_cache_actual"]["retained_bytes"], 0)


class ArchitectureTests(unittest.TestCase):
    def test_sd_cross_norm_cfg_and_self_attention(self):
        torch.manual_seed(8)
        attn = Attention(query_dim=32, cross_attention_dim=24, heads=2, dim_head=16,
                         cross_attention_norm="layer_norm").eval()
        attn.set_processor(UnifiedAttnProcessor())
        context, negative = torch.randn(1, 5, 24), torch.randn(1, 5, 24)
        queries = [torch.randn(1, 7, 32) for _ in range(4)]
        with torch.no_grad():
            reference = [attn(q, encoder_hidden_states=c) for q,c in zip(queries, [context,negative,context,negative])]
            with fixed_kv_scope(2**20) as cache, patch.object(attn.to_k, "forward", wraps=attn.to_k.forward) as projected:
                actual = [attn(q, encoder_hidden_states=c) for q,c in zip(queries, [context,negative,context,negative])]
                self.assertEqual(projected.call_count, 2)
                self.assertEqual(cache.metrics.calls["hit:sd_cross"], 2)
            for a,b in zip(actual,reference): torch.testing.assert_close(a,b,rtol=0,atol=0)
            self_attn = Attention(query_dim=32, heads=2, dim_head=16).eval()
            self_attn.set_processor(UnifiedAttnProcessor())
            with fixed_kv_scope(2**20) as cache:
                self_attn(queries[0]); self_attn(queries[0]); self.assertFalse(cache.entries)

    def test_anima_normalized_kv_and_conditioner(self):
        torch.manual_seed(9)
        attn = AnimaAttention(32, 24, 2, 16).eval()
        context, x = torch.randn(1, 5, 24), torch.randn(1, 7, 32)
        with torch.no_grad():
            ref = attn.compute_qkv(x, context)
            with fixed_kv_scope(2**20) as cache, patch.object(attn.k_proj, "forward", wraps=attn.k_proj.forward) as projected:
                one = attn.compute_qkv(x, context)
                two = attn.compute_qkv(x+1, context)
                self.assertEqual(projected.call_count, 1)
                for a,b in zip(one,ref): torch.testing.assert_close(a,b,rtol=0,atol=0)
                self.assertFalse(torch.equal(one[0],two[0]))
        class Conditioner(torch.nn.Module):
            def __init__(self): super().__init__(); self.proj=torch.nn.Linear(24,24)
            def forward(self, source, ids, **kwargs): return self.proj(source)
        class Owner(torch.nn.Module):
            _preprocess_text_embeds = Anima._preprocess_text_embeds
            def __init__(self): super().__init__(); self.llm_adapter=Conditioner()
        owner=Owner().eval(); ids=torch.ones(1,5,dtype=torch.long); mask=ids.clone()
        with torch.no_grad(),fixed_kv_scope(2**20) as cache:
            one=owner._preprocess_text_embeds(context,ids,mask)
            self.assertIs(one,owner._preprocess_text_embeds(context,ids,mask))
            mask[0,0]=0
            self.assertTrue(torch.equal(owner._preprocess_text_embeds(context,ids,mask)[0,0],torch.zeros(24)))

    def test_yue2_existing_on_and_recompute_off_match(self):
        torch.manual_seed(81)
        model=YuE2ForCausalLM(YuE2Config(hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
            num_key_value_heads=2,head_dim=8,intermediate_size=48,vocab_size=184704,
            max_position_embeddings=32,max_latent_frames=32)).eval()
        for restricted in (0,2):
            chunk=song_chunks([1,2],[0,1,2],91)[0];chunk.nar_cond_end=restricted
            on=CachedNAR(model,chunk,cache_condition=True)
            off=CachedNAR(model,chunk,cache_condition=False)
            for raw in (.3,-1.,2.):
                torch.testing.assert_close(on.velocity(chunk.noise,raw),off.velocity(chunk.noise,raw),rtol=0,atol=0)
                self.assertFalse(off.cache)
            torch.testing.assert_close(on.solve(steps=2),off.solve(steps=2),rtol=0,atol=0)
            self.assertEqual(on.cache_metrics.calls["prefill"],1)
            self.assertEqual(off.cache_metrics.calls["prefill"],7)
            self.assertGreater(on.cache_metrics.peak_bytes,0)
            on.close();off.close()
            self.assertEqual(on.cache_metrics.retained_bytes,0)


class ContractTests(unittest.TestCase):
    def test_defaults_schema_and_all_image_form_transports(self):
        import inspect
        import yaml
        from api import routes
        from api.param_defaults import GENERATION_DEFAULTS as D, audio_defaults_for_arch
        from pydantic import ValidationError
        schema=yaml.safe_load((Path(__file__).resolve().parents[2]/"openapi.yaml").read_text(encoding="utf-8"))
        properties=schema["components"]["schemas"]["GenerationParams"]["properties"]
        request=routes.GenerationParams(prompt="test")
        for key in ("cross_attention_kv_cache","cross_attention_kv_cache_max_mb"):
            self.assertEqual(getattr(request,key),D[key])
            self.assertEqual(properties[key]["default"],D[key])
            for name in ("generate_txt2img","generate_img2img","generate_inpaint","generate_outpaint"):
                self.assertEqual(inspect.signature(getattr(routes,name)).parameters[key].default.default,D[key])
        self.assertFalse(D["cross_attention_kv_cache"])
        self.assertTrue(audio_defaults_for_arch("yue2")["yue2_nar_kv_cache"])
        with self.assertRaises(ValidationError): routes.GenerationParams(prompt="test",cross_attention_kv_cache_max_mb=0)
        with self.assertRaises(ValidationError): routes.GenerationParams(prompt="test",cross_attention_kv_cache_max_mb=2.5)
        self.assertIn("yue2_nar_kv_cache",routes.Txt2AudRequest.model_fields)

    def test_capabilities_and_yue2_default_off_override(self):
        from api.arch_capabilities import ARCH_UNSUPPORTED
        from yue2_api_contract_test import resolve
        self.assertNotIn("cross_attention_kv_cache",ARCH_UNSUPPORTED.get("anima",{}))
        self.assertIn("cross_attention_kv_cache",ARCH_UNSUPPORTED["moss_image"])
        self.assertTrue(resolve({"lyrics":"[Verse]\nhello"})["yue2_nar_kv_cache"])
        self.assertFalse(resolve({"lyrics":"[Verse]\nhello","yue2_nar_kv_cache":False})["yue2_nar_kv_cache"])
        with self.assertRaises(Exception): resolve({"lyrics":"[Verse]\nhello","yue2_nar_kv_cache":None})

    def test_yue2_residual_off_mode_and_producer_guard(self):
        from dit_rewiring_yue2_test import fixture
        from core.models.yue2.residual_unet import restore_topology
        model,graph,chunk=fixture(tokens=7)
        restore_topology(model,graph)
        on=CachedNAR(model,chunk,cache_condition=True)
        off=CachedNAR(model,chunk,cache_condition=False)
        torch.testing.assert_close(on.solve(steps=2),off.solve(steps=2),atol=0,rtol=0)
        with torch.no_grad(): model.model.layers[0].self_attn.k_proj.weight.add_(.01)
        with self.assertRaisesRegex(ValueError,"producer changed"): on.velocity(chunk.noise,.3)
        off.close();on.close()
        with self.assertRaisesRegex(RuntimeError,"closed"): on.velocity(chunk.noise,.3)

    def test_cache_eviction_and_adapter_activation(self):
        from core.adapters.composite import CompositeAdapterLayer
        # Scalar activation/scaling state is tracked even when no weight changes.
        owner=torch.nn.Linear(8,8).eval();owner._active={"a":False}
        sources=[torch.randn(1,4,8) for _ in range(3)]
        with torch.no_grad(),fixed_kv_scope(300) as cache:
            def value(source): return cached_condition(owner,(source,),(owner,),lambda:(owner(source),),tag="adapter")
            first=value(sources[0]);self.assertIs(first,value(sources[0]))
            owner._active["a"]=True
            self.assertIsNot(first,value(sources[0]))
            value(sources[1]);value(sources[2])
            self.assertGreater(cache.metrics.calls["eviction"],0)
            self.assertLessEqual(cache.metrics.retained_bytes,300)

    def test_yue2_recompute_failure_releases_partial_cache(self):
        from dit_rewiring_yue2_test import fixture
        model,_,chunk=fixture(tokens=3)
        engine=CachedNAR(model,chunk,cache_condition=False)
        original=engine._prefill
        def failure(): original();raise RuntimeError("interrupted")
        with patch.object(engine,"_prefill",side_effect=failure):
            with self.assertRaisesRegex(RuntimeError,"interrupted"): engine.velocity(chunk.noise,.3)
        self.assertEqual(engine.cache,[])
        self.assertEqual(engine.cache_metrics.retained_bytes,0)
        engine.close()


class ProductionPathTests(unittest.TestCase):
    def test_cfg_cat_and_native_unet_processors(self):
        from diffusers import UNet2DConditionModel
        from core.inference.fixed_kv_cache import fixed_condition_cat
        from core.inference.attention_processors import set_attention_processor, restore_processors
        model=UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,block_out_channels=(8,16),
            norm_num_groups=4,layers_per_block=1,cross_attention_dim=8,
            down_block_types=("CrossAttnDownBlock2D","DownBlock2D"),
            up_block_types=("UpBlock2D","CrossAttnUpBlock2D")).eval()
        cond,negative=torch.randn(1,3,8),torch.randn(1,3,8)
        x=torch.randn(2,4,8,8)
        original=model.attn_processors.copy()
        with torch.no_grad():
            reference=[model(x,t,torch.cat([negative,cond])).sample for t in (2,1)]
            saved=set_attention_processor(model,"normal")
            with fixed_kv_scope(2**20) as cache:
                contexts=[fixed_condition_cat([negative,cond]) for _ in range(2)]
                self.assertIs(contexts[0],contexts[1])
                actual=[model(x,t,c).sample for t,c in zip((2,1),contexts)]
                self.assertGreater(cache.metrics.calls["hit:sd_cross"],0)
            restore_processors(model,saved)
            for a,b in zip(actual,reference): torch.testing.assert_close(a,b,atol=0,rtol=0)
        self.assertEqual(model.attn_processors,original)
        with fixed_kv_scope(2**20):
            first=fixed_condition_cat([negative,cond]);cond.add_(1)
            self.assertIsNot(first,fixed_condition_cat([negative,cond]))
            differentiable=cond.clone().requires_grad_()
            fixed_condition_cat([differentiable,negative]).sum().backward()
            self.assertTrue(torch.equal(differentiable.grad,torch.ones_like(cond)))

    def test_sd_nag_negpip_and_cpu_production_dtypes(self):
        from core.inference.nag_processor import NAGAttnProcessor2_0
        from core.inference.negpip_processor import NegPipAttnProcessor2_0
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for mode in ("normal","nag","negpip"):
                with self.subTest(dtype=dtype,mode=mode):
                    attn=Attention(query_dim=32,cross_attention_dim=24,heads=2,dim_head=16,
                        cross_attention_norm="layer_norm").eval().to(dtype=dtype)
                    context=torch.randn(3 if mode=="nag" else 2,5,24,dtype=dtype)
                    x=torch.randn(2,7,32,dtype=dtype)
                    proc=NAGAttnProcessor2_0() if mode=="nag" else NegPipAttnProcessor2_0(torch.tensor([1.,-1.,.3,1.,1.])) if mode=="negpip" else UnifiedAttnProcessor()
                    attn.set_processor(proc)
                    with torch.no_grad():
                        reference=[attn(x+i,encoder_hidden_states=context) for i in (0,1)]
                        with fixed_kv_scope(2**20) as cache:
                            actual=[attn(x+i,encoder_hidden_states=context) for i in (0,1)]
                            self.assertEqual(cache.metrics.calls["hit:sd_cross"],1)
                        for a,b in zip(actual,reference):torch.testing.assert_close(a,b,atol=0,rtol=0)
                    if mode=="normal":
                        anima=AnimaAttention(32,24,2,16).eval().to(dtype=dtype)
                        with torch.no_grad():
                            reference=anima.compute_qkv(x,context)
                            with fixed_kv_scope(2**20):
                                anima.compute_qkv(x,context);actual=anima.compute_qkv(x,context)
                            for a,b in zip(actual,reference):torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_nested_generation_respects_owner_budget_and_disabled_child(self):
        class Driver:
            model_type="anima"
            @cross_kv_generation
            def generate(self,params,callback):return callback()
        first,second=Driver(),Driver()
        enabled={"cross_attention_kv_cache":True}
        observed=[]
        def nested():
            outer=_ACTIVE.get();observed.append(outer)
            self.assertIs(first.generate(dict(enabled),lambda:_ACTIVE.get()),outer)
            self.assertIsNot(first.generate({**enabled,"cross_attention_kv_cache_max_mb":1},lambda:_ACTIVE.get()),outer)
            self.assertIsNot(second.generate(dict(enabled),lambda:_ACTIVE.get()),outer)
            self.assertIsNone(first.generate({**enabled,"use_torch_compile":True},lambda:_ACTIVE.get()))
            self.assertIsNone(first.generate({},lambda:_ACTIVE.get()))
            self.assertIs(_ACTIVE.get(),outer)
        first.generate(enabled,nested)
        self.assertIsNone(_ACTIVE.get())
        self.assertIsNone(observed[0].scope_owner)

    def test_sd_all_sampling_entrypoints_keep_cfg_identity(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        sampler=ast.parse((root/"core/inference/custom_sampling.py").read_text(encoding="utf-8"))
        pipeline=ast.parse((root/"core/pipeline.py").read_text(encoding="utf-8"))
        for name in ("custom_sampling_loop","custom_img2img_sampling_loop","custom_inpaint_sampling_loop"):
            function=next(n for n in ast.walk(sampler) if isinstance(n,ast.FunctionDef) and n.name==name)
            calls=[n for n in ast.walk(function) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="prompt_embeds_input" for t in n.targets) and isinstance(n.value,ast.Call)]
            self.assertTrue(calls)
            self.assertTrue(all(isinstance(n.value.func,ast.Name) and n.value.func.id=="fixed_condition_cat" for n in calls))
        for name in ("_generate_txt2img_sd","_generate_img2img_sd","_generate_inpaint_sd"):
            function=next(n for n in ast.walk(pipeline) if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="cross_kv_active" for n in ast.walk(function)))

    def test_png_roundtrip_preserves_requested_and_actual_cache_receipt(self):
        import tempfile
        from PIL import Image
        from utils import image_utils
        actual={"requested":True,"applied":True,"calls":{"hit:sd_cross":2},"retained_bytes":0}
        values={"prompt":"tiny fixture","cross_attention_kv_cache":True,"cross_attention_kv_cache_max_mb":13,"cross_attention_kv_cache_actual":actual}
        with tempfile.TemporaryDirectory() as directory,patch.object(image_utils.settings,"outputs_dir",directory):
            name=image_utils.save_image_with_metadata(Image.new("RGB",(2,2)),values,output_filename="cache.png")
            with Image.open(Path(directory)/name) as picture:
                for key,value in values.items():
                    if key!="prompt":self.assertEqual(json.loads(picture.info[key]),value)


    def test_adapter_strength_window_weight_and_dynamic_hook_guards(self):
        from core.adapters.composite import CompositeAdapterLayer
        from core.adapters.layers import LoRALinearLayer
        layer=torch.nn.Linear(8,8).eval()
        branch=LoRALinearLayer(layer,2,2,"fixture")
        torch.nn.init.normal_(branch.lora_up.weight)
        owner=CompositeAdapterLayer(layer)
        owner.add_branch("fixture",branch);owner.eval()
        source=torch.randn(1,3,8)
        with torch.no_grad(),fixed_kv_scope(2**20) as cache:
            def value():return cached_condition(owner,(source,),(owner,),lambda:(owner(source),),tag="adapter")[0]
            first=value();self.assertIs(first,value())
            owner.set_strength("fixture",.3)
            second=value();self.assertIsNot(first,second)
            torch.testing.assert_close(second,owner(source),atol=0,rtol=0)
            owner.set_active("fixture",False)
            third=value();torch.testing.assert_close(third,layer(source),atol=0,rtol=0)
            self.assertIsNot(second,third)
            hook=owner.register_forward_hook(lambda module,args,out:out+torch.rand_like(out))
            try:
                self.assertIsNot(value(),value())
                self.assertGreater(cache.metrics.calls["bypass:untrackable_source_or_producer"],0)
            finally:hook.remove()

    def test_gpu_probe_guard_refuses_running_or_unknown_owner(self):
        import importlib.util
        from io import BytesIO
        spec=importlib.util.spec_from_file_location("probe",Path(__file__).resolve().parents[2]/"tools/probe_fixed_condition_kv.py")
        probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
        for values in ([{"is_running":True},{"status":"idle"}],[{}, {"status":"idle"}], [{"is_running":False},{"status":"running"}]):
            with patch.object(probe.urllib.request,"urlopen",side_effect=[BytesIO(json.dumps(v).encode()) for v in values]):
                with self.assertRaisesRegex(RuntimeError,"GPU probe refused"):probe.owner_idle("http://fixture/api/v1")


    def test_shared_storage_budget_and_last_reference_eviction(self):
        owner=torch.nn.Identity().eval()
        source=torch.randn(1,128,8)
        with torch.no_grad(),fixed_kv_scope(4128) as cache:
            def value(tag):return cached_condition(owner,(source,),(),lambda:(torch.zeros(4),),tag=tag)[0]
            a=value("a");b=value("b")
            self.assertIs(a,value("a"));self.assertIs(b,value("b"))
            self.assertEqual(cache.metrics.retained_bytes,4096+16+16)
            value("c")
            self.assertEqual(cache.metrics.calls["eviction"],1)
            self.assertEqual(cache.metrics.retained_bytes,4128)
            alias=cached_condition(owner,(source,),(),lambda:(source[:,:1],),tag="alias")[0]
            self.assertEqual(cache.metrics.retained_bytes,4128)
            self.assertEqual(sum(cache.storage_refs.values()),5)
        self.assertFalse(cache.storage_refs)
        self.assertEqual(cache.metrics.retained_bytes,0)


    def test_yue_owned_transport_rebinds_buffers_but_refuses_external_mutation(self):
        from dit_rewiring_yue2_test import fixture
        model,_,chunk=fixture(tokens=3)
        original=model.model.layers[0].self_attn.k_proj
        class BufferLinear(torch.nn.Module):
            def __init__(self,source):
                super().__init__();self.register_buffer("weight",source.weight.detach().clone())
            def forward(self,x):return torch.nn.functional.linear(x,self.weight)
            def _apply(self,fn,recurse=True):
                result=super()._apply(fn,recurse=recurse);self.weight=self.weight.clone();return result
        packed=BufferLinear(original).eval();model.model.layers[0].self_attn.k_proj=packed
        engine=CachedNAR(model,chunk,cache_condition=True)
        expected=engine.velocity(chunk.noise,.3)
        old_buffer=packed.weight
        engine.offload_ar()
        self.assertIsNot(old_buffer,packed.weight)
        torch.testing.assert_close(engine.velocity(chunk.noise,.3),expected,atol=0,rtol=0)
        packed.weight=packed.weight.clone()
        with self.assertRaisesRegex(ValueError,"producer changed"):engine.velocity(chunk.noise,.3)
        engine.close()


if __name__ == "__main__": unittest.main()
