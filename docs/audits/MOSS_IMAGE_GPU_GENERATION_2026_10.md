# MOSS official-weight GPU generation, 2026-10-17

Both pinned Base/SFT INT8 ConvRot DiTs, the shared packed Qwen3.5 encoder and
native FLUX.2 VAE produced1024x1024 RGB through the production ModelLoader and
MossImageMixin. Each runs50 native Euler steps, CFG3, shift5, negative skip22,
seed14, empty negative and no positive SLG. The prompt is:

> A red fox sleeping in fresh snow, golden hour, natural wildlife photography.

| Variant | Generation seconds | Peak allocated GiB | Peak reserved GiB | Progress |
|---|---:|---:|---:|---|
| BASE | 266.297 | 9.241 | 10.771 | 50/50 |
| SFT | 281.281 | 9.241 | 10.771 | 50/50 |

The device is NVIDIA RTX6000 Ada, torch2.10.0+cu130. Durations include Qwen
encoding and VAE decode, exclude component load; PyTorch peaks exclude external
process allocations. Other spot GPU activity is possible, so these are bounded
acceptance measurements, not comparative performance benchmarks. The Qwen fast
causal-convolution/GDN extensions are absent; installed correct PyTorch reference
fallbacks were used. No dependency upgrade was made.

Both images were opened and visually inspected: a recognizable sleeping red fox,
snow and warm light, with no obvious NaN/blank output or tiled corruption.
Base uses a close crop; SFT shows more of the fox. This is one prompt/seed per
variant, not a broad quality or quantization-equivalence claim. No complete
floating DiT was retained for a baseline comparison.

Evidence: Base receipt（非公開証跡）,
SFT receipt（非公開証跡）. Original PNGs remain under
`local/verification/moss_{base,sft}_gpu_1024_50/image_00.png`; SHA256 and dimensions
are in each receipt. Reproduce using `tools/probe_moss_image_gpu.py` with the
checkpoint, fresh output, size1024, steps50, seed14 and quoted prompt.

The standalone probe checks the owner's generation/training status before and
after, and at every denoising step. Both stayed idle with no training run.
It never starts, restarts, switches or stops the owner's server. This verifies
the production backend mixin and local artifact loading on GPU; live REST/UI
operation is not implied. CPU tests separately exercise the full production
manager and the schema contracts. Training, extra shared features and owner
frontend build/type-check remain pending.
