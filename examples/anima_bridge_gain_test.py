"""Check bridge frequency conventions against actual spatial convolutions."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F
from examples.anima_bridge_gain_probe import response


class FrequencyTest(unittest.TestCase):
    def test_cross_correlation_frequency_and_zero_padding_interior(self):
        generator=torch.Generator().manual_seed(37)
        weight=torch.randn(7,3,3,3,generator=generator,dtype=torch.float64)
        vector=torch.randn(3,generator=generator,dtype=torch.float64).to(torch.complex128)
        y,x=torch.meshgrid(torch.arange(8),torch.arange(8),indexing='ij')
        wave=torch.exp(2j*torch.pi*(y.double()*.25+x.double()*.125))
        inputs=vector[:,None,None]*wave
        actual=torch.complex(F.conv2d(inputs.real[None],weight,padding=1),
                             F.conv2d(inputs.imag[None],weight,padding=1))[0]
        expected=(response(weight,[(.25,.125)])[0]@vector)[:,None,None]*wave
        self.assertTrue(torch.allclose(actual[:,1:-1,1:-1],expected[:,1:-1,1:-1],atol=1e-12,rtol=1e-12))

    def test_actual_residual_uses_white_not_input_bridge(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
        from core.models.components.gaussian_alignment import GaussianNoiseAlignment
        alignment=GaussianNoiseAlignment({'old_channels':2,'new_channels':4})
        generator=torch.Generator().manual_seed(37)
        alignment.white.copy_(torch.randn(2,4,1,1,generator=generator)*.2)
        alignment.outgoing.copy_(torch.randn(4,2,3,3,generator=generator)*.2)
        alignment.incoming.fill_(13.);alignment._ready=True
        y,x=torch.meshgrid(torch.arange(8),torch.arange(8),indexing='ij')
        wave=torch.exp(2j*torch.pi*(y.float()*.25+x.float()*.125))
        vector=torch.randn(4,generator=generator)
        noise=vector[:,None,None]*wave
        actual=torch.complex(alignment.residual(noise.real[None]),alignment.residual(noise.imag[None]))[0]
        matrix=torch.eye(4,dtype=torch.complex128)-response(alignment.outgoing,[(.25,.125)])[0]@alignment.white[:,:,0,0].to(torch.complex128)
        expected=(matrix@vector.to(torch.complex128))[:,None,None]*wave
        self.assertTrue(torch.allclose(actual[:,1:-1,1:-1].to(torch.complex128),expected[:,1:-1,1:-1],atol=2e-6,rtol=2e-6))


if __name__=='__main__':unittest.main()
