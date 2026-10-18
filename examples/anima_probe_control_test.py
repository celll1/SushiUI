"""CPU checks for audit checkpoint publication, restoration and cooperative stops."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from examples.anima_probe_control import pause_requested,save_snapshot,configure_gain,legacy_bound,project_gain


class ProbeControlTest(unittest.TestCase):
    def test_reciprocal_head_rescale_preserves_function(self):
        import sys
        from types import SimpleNamespace
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
        model=SimpleNamespace(vae_latent_bridge=SimpleNamespace(
            declaration={'old_channels':16,'passthrough':'full'},
            output=SimpleNamespace(projection=torch.nn.Conv2d(80,64,3,padding=1))),
            final_layer=SimpleNamespace(linear=torch.nn.Linear(8,320,bias=False)))
        x=torch.randn(1,2,2,8)
        def forward():
            y=model.final_layer.linear(x).reshape(1,2,2,2,2,80).permute(0,5,1,3,2,4).reshape(1,80,4,4)
            return model.vae_latent_bridge.output.projection(y)
        before=forward().detach()
        result=configure_gain(model,.125,compensate=True,cap=10)
        self.assertTrue(torch.allclose(before,forward(),atol=1e-7,rtol=1e-6))
        self.assertAlmostEqual(result['before_upper_bound']/8,result['after_upper_bound'],places=6)
        self.assertTrue(project_gain(model,.1))
        self.assertLessEqual(legacy_bound(model.vae_latent_bridge.output.projection.weight[:,:16]),.100001)

    def test_snapshot_restores_next_adam_update(self):
        with tempfile.TemporaryDirectory() as folder:
            model=torch.nn.Linear(3,2);optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
            def step(m,o):
                o.zero_grad();m(torch.ones(1,3)).square().mean().backward();o.step()
            step(model,optimizer)
            generator=torch.Generator().manual_seed(37)
            manifest=save_snapshot(folder,model,optimizer,update=1,source_sha256='a'*64,
                                   extra={'generator':generator.get_state()})
            state=torch.load(manifest['training_state'],weights_only=True)
            restored=torch.nn.Linear(3,2);restored.load_state_dict(load_file(manifest['weights']))
            other=torch.optim.AdamW(restored.parameters(),lr=.01);other.load_state_dict(state['optimizer'])
            step(model,optimizer);step(restored,other)
            for a,b in zip(model.parameters(),restored.parameters()):self.assertTrue(torch.equal(a,b))
            duplicate=torch.Generator();duplicate.set_state(state['extra']['generator'])
            self.assertTrue(torch.equal(torch.randn(8,generator=generator),torch.randn(8,generator=duplicate)))

    def test_partial_write_keeps_previous_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            model=torch.nn.Linear(2,1);optimizer=torch.optim.AdamW(model.parameters())
            first=save_snapshot(folder,model,optimizer,update=1,source_sha256='a'*64,extra={})
            with patch('torch.save',side_effect=OSError('simulated interrupted state write')):
                with self.assertRaises(OSError):save_snapshot(folder,model,optimizer,update=2,source_sha256='a'*64,extra={})
            self.assertEqual(json.loads((Path(folder)/'latest.json').read_text()),first)

    def test_pause_at_update_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(pause_requested(folder,1))
            self.assertFalse(pause_requested(folder,1,2))
            self.assertTrue(pause_requested(folder,2,2))
            (Path(folder)/'pause.request.json').write_text('{}')
            self.assertTrue(pause_requested(folder,1))


if __name__=='__main__':unittest.main()
