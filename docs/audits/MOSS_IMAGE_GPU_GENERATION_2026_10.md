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


## Immutable generation block swap acceptance

Generation now uses the shared frozen module conductor for the native joint
layers, installed after LoRA/structural adaptation and removed before adapter
rollback. All four image operations support the existing enable/count, pinned
memory and ring controls. CUDA is required for a positive count; the count must
be below native depth (0..41 for the official 42-block model), and zero is a
no-op. Effective options, transfer statistics and CPU/pinned master bytes are
recorded in `moss_image_actual.block_swap`. Frontend bounds follow the loaded
model depth; stale training-style H2D-only state is cleared.

The tiny CUDA receipt（非公開証跡） records
41 tests (37 actual CUDA cases plus four CPU contracts), 39 conductor lifecycles,
and exact GPU image parity with resident execution. Coverage includes txt2img,
img2img, inpaint and outpaint; native/gated/parent grids; packed ConvRot; two
LoRA targets, nonzero Control, CFG/SLG; pinned/ring1/2; saved aligned codecs;
LoRA-created structural gates; cancellation and injected forward failure with
subsequent successful reuse. Weights, component residency and hooks restore.
The CPU transfer shim has a measured <=1-LSB image tolerance; it is not the GPU
parity oracle. Reproduce with `tools/probe_moss_image_generation_swap_gpu.py`.

That coverage also found an independent parent-grid context bug when native
joint-token count equals rotary head width. MOSS now explicitly marks rotary
axis1 as the token axis; shared score-mask inference remains unchanged. Two
actual MOSS parent-grid output oracles and an explicit transport/score-mask test
cover the ambiguity.

The official SFT receipt（非公開証跡）
uses the same prompt, seed14, 1024px and 50-step recipe as the resident SFT row
above, with 32 trailing blocks, ring2 and unpinned host storage. PNG SHA256 is
`2265ab5cd4c90bdf7ebced2ddaf623efd530950b766db88db6ad38502d7c3cd6`,
identical to the resident receipt. CPU masters total 3,628,365,312 bytes;
denoising-step allocated memory is approximately 1.81 GB. Whole-run peak remains
9,922,159,104 bytes (9.241 GiB), because the text encoder dominates. No whole-run
peak reduction is claimed. Generation took 279.141s versus the earlier 281.281s
resident run; this single pair is not a performance comparison. Official Base
streaming and a broader prompt/option quality matrix remain unaccepted.

Verification also passed 621 Python tests and six subtests (17 skips), a subsequent 60-test focused CPU pass, 16 Node
behavior tests and nine TS/TSX syntax transpiles. Changed Python files compile
and the real API/training modules import with CUDA initialization stubbed.
Frontend types, API controls, depth changes, cancellation/error paths and adapter
cleanup were statically reviewed. Owner build/type-check and live REST/UI
acceptance remain pending. No server was started or restarted.


Follow-up: [2026-10-17 flow sampling acceptance](MOSS_IMAGE_SAMPLING_2026_10.md) supersedes the earlier Euler-only sampling boundary.
