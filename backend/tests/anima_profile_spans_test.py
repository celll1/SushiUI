"""CPU oracles for diagnostic ownership, arithmetic and cache interaction."""
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.anima_profile_spans import Patches, Spans, geometry, instrument_anima
from core.inference.fixed_kv_cache import fixed_kv_scope, cached_condition


class ProfilingTests(unittest.TestCase):
    def setUp(self):
        for owner, name, value in (
            (torch.cuda, 'get_device_capability', lambda *a, **k: (8, 9)),
            (torch.cuda, '_lazy_init', lambda *a, **k: None),
            (torch._C, '_cuda_init', lambda *a, **k: None),
            (torch.cuda, 'is_available', lambda: False),
        ):
            guard = patch.object(owner, name, value)
            guard.start()
            self.addCleanup(guard.stop)

    def test_companions_are_validated_instead_of_using_a_training_checkpoint(self):
        from tools.probe_anima_run185_profile import companion_options
        from core.models.anima import anima_loader
        with patch.object(anima_loader, 'discover_anima_components', return_value={'text_encoder': 'qwen.safetensors', 'vae': 'vae.safetensors'}), \
             patch.object(anima_loader, 'inspect_anima_component_candidate', return_value={'compatible': True}) as inspect:
            options = companion_options(Path('base.safetensors'))
            self.assertEqual(options, {'text_encoder_path': 'qwen.safetensors', 'vae_path': 'vae.safetensors'})
            self.assertEqual(inspect.call_count, 2)
        with patch.object(anima_loader, 'discover_anima_components', return_value={'text_encoder': 'training.safetensors'}), \
             patch.object(anima_loader, 'inspect_anima_component_candidate', return_value={'compatible': False}):
            with self.assertRaisesRegex(ValueError, 'Validated native companion'):
                companion_options(Path('base.safetensors'))
    def test_real_hybrid_cnn_skip_and_gate_inventory_is_transparent(self):
        from core.rewiring.hybrid_modules import LocalCorrection, CompressedSkip
        from core.rewiring.multiscale import DetailStage
        from core.rewiring.detail_gate import DetailGate
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.llm_adapter = torch.nn.Identity()
                self.pos_embedder = torch.nn.Identity()
                self.final_layer = torch.nn.Identity()
                self.blocks = torch.nn.ModuleList()
                self._residual_unet_spec = {'regions': []}
                self.rewiring_modules = torch.nn.Module()
                for name, stride in (('down', 2), ('up', 1), ('local', 1)):
                    self.rewiring_modules.add_module(name, torch.nn.ModuleDict({'r': LocalCorrection(8, 2, 3, stride=stride, normalize=True)}))
                self.rewiring_modules.features = torch.nn.ModuleDict()
                self.rewiring_modules.skips = torch.nn.ModuleDict({'r': CompressedSkip(8, 2)})
                self.rewiring_multiscale = torch.nn.Module()
                self.rewiring_multiscale.regions = torch.nn.ModuleDict({'r': DetailStage({'start_block': 0, 'end_block': 1}, 8, 2)})
                self.rewiring_detail_gates = torch.nn.Module()
                self.rewiring_detail_gates.regions = torch.nn.ModuleDict({'r': DetailGate()})
            def _preprocess_text_embeds(self, value):
                return self.llm_adapter(value)
            def forward(self, value):
                value = self.pos_embedder(self._preprocess_text_embeds(value))
                hybrid = self.rewiring_modules
                value = value + hybrid.local['r'](value)
                low = torch.nn.functional.avg_pool2d(value, 2) + hybrid.down['r'](value)
                value = value + hybrid.up['r'](torch.nn.functional.interpolate(low, size=(4, 4)))
                value = value + hybrid.skips['r'].restore_grid(hybrid.skips['r'].capture_grid(value))
                saved = value.flatten(2).transpose(1, 2)
                coarse = low.flatten(2).transpose(1, 2)
                stage = self.rewiring_multiscale.regions['r']
                fine = stage.encode(saved, coarse, 4, 4)
                coarse = stage.down(0, coarse, fine)
                updated = stage.step(0, fine, coarse, torch.zeros(value.shape[0], 8))
                value = value + stage.decode(fine, updated).transpose(1, 2).reshape_as(value)
                value = value + self.rewiring_detail_gates.regions['r'](value, low, (2, 2))
                return self.final_layer(value)
        model = Model().eval()
        value = torch.randn(1, 8, 4, 4)
        with torch.no_grad():
            before = model(value)
            spans = Spans(torch)
            with instrument_anima(model, spans):
                torch.testing.assert_close(model(value), before, atol=0, rtol=0)
        report = spans.summary()
        for name in ('cnn.encode', 'cnn.down', 'cnn.step', 'cnn.decode', 'hybrid.detail_gate', 'hybrid.skip_capture', 'hybrid.skip_restore'):
            self.assertEqual(report[name]['calls'], 1)
        self.assertNotIn('forward', model.rewiring_multiscale.regions['r'].steps['0'].__dict__)

    def test_fresh_process_imports_the_exact_generation_dependencies(self):
        script = '''
import sys
sys.path[:0] = ['.', 'backend']
import torch
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.cuda.is_available = lambda: False
from tools.probe_anima_run185_profile import generation_dependencies
generation_dependencies()
assert not torch.cuda.is_initialized()
'''
        result = subprocess.run([sys.executable, '-X', 'utf8', '-c', script],
                                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
                                encoding='utf-8', timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
    def test_complete_native_inventory_is_transparent_and_restored(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Linear(3, 3)
                self.cross_attn = torch.nn.Linear(3, 3)
                self.mlp = torch.nn.Linear(3, 3)
            def forward(self, value):
                return self.mlp(self.cross_attn(self.self_attn(value)))
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.llm_adapter = torch.nn.Linear(3, 3)
                self.pos_embedder = torch.nn.Identity()
                self.final_layer = torch.nn.Linear(3, 3)
                self.blocks = torch.nn.ModuleList([Block()])
                self._residual_unet_spec = None
            def _preprocess_text_embeds(self, value):
                return self.llm_adapter(value)
            def forward(self, value):
                value = self.pos_embedder(self._preprocess_text_embeds(value))
                return self.final_layer(self.blocks[0](value))
        model = Model().eval()
        value = torch.randn(1, 2, 3)
        before = model(value)
        spans = Spans(torch)
        original_cat = torch.cat
        with instrument_anima(model, spans):
            torch.testing.assert_close(model(value), before, atol=0, rtol=0)
        self.assertIs(torch.cat, original_cat)
        self.assertNotIn('forward', model.__dict__)
        self.assertEqual(spans.summary()['fine.block']['calls'], 1)

    def test_nested_exclusive_is_not_double_counted(self):
        spans = Spans(torch)
        with spans.span('root'):
            with spans.span('child'):
                torch.arange(20).square()
        result = spans.summary()
        self.assertAlmostEqual(result['root']['cpu_inclusive_ms'],
                               result['root']['cpu_exclusive_ms'] + result['child']['cpu_inclusive_ms'])

    def test_class_and_instance_methods_restore_after_failure(self):
        class Child:
            def run(self, value):
                return value + 1
        child = Child()
        original = Child.run
        spans = Spans(torch)
        with self.assertRaisesRegex(ValueError, 'sentinel'):
            with Patches(spans) as patches:
                patches.wrap(Child, 'run', 'class', root=True)
                patches.wrap(child, 'run', 'instance', root=True)
                self.assertEqual(child.run(1), 2)
                raise ValueError('sentinel')
        self.assertIs(Child.run, original)
        self.assertNotIn('run', child.__dict__)
        self.assertFalse(spans.stack)

    def test_preexisting_override_and_global_function_restore(self):
        owner = SimpleNamespace(run=lambda value: value * 2)
        original = owner.run
        spans = Spans(torch)
        with Patches(spans) as patches:
            patches.wrap(owner, 'run', 'call', root=True)
            self.assertEqual(owner.run(3), 6)
        self.assertIs(owner.run, original)

    def test_inactive_child_does_not_capture_unrelated_work(self):
        spans = Spans(torch)
        layer = torch.nn.Linear(3, 2)
        with Patches(spans) as patches:
            patches.wrap(layer, 'forward', 'layer')
            layer(torch.zeros(1, 3))
        self.assertEqual(spans.summary(), {})

    def test_wrapped_producer_retains_exact_kv_reuse(self):
        spans = Spans(torch)
        layer = torch.nn.Linear(3, 2).eval()
        source = torch.randn(1, 4, 3)
        calls = []
        def compute():
            calls.append(1)
            return (layer(source),)
        with torch.no_grad(), Patches(spans) as patches:
            patches.wrap(layer, 'forward', 'projection', root=True)
            with fixed_kv_scope(10000) as cache:
                first = cached_condition(layer, (source,), (layer,), compute, tag='test')[0]
                second = cached_condition(layer, (source,), (layer,), compute, tag='test')[0]
                torch.testing.assert_close(first, second, rtol=0, atol=0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(cache.metrics.retained_bytes, 0)

    def test_geometry_reads_no_tensor_values(self):
        value = torch.empty(2, 3, device='meta')
        self.assertEqual(geometry((None, value))['shape'], [2, 3])


if __name__ == '__main__':
    unittest.main()
