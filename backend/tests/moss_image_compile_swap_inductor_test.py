"""Opt-in physical CPU Inductor through eager host-gradient residency."""
import os
import pytest
import torch


@pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires installed CPU C++ toolchain')
def test_actual_cpu_inductor_host_gradient_streaming(monkeypatch):
    from moss_image_compile_swap_test import test_host_gradient_aot_math_matches_eager_resident
    test_host_gradient_aot_math_matches_eager_resident(monkeypatch,'native',torch.float32,physical=True)
