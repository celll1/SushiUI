# SDXL-like modules on native-codec parent U-Nets

## Plan and acceptance

Add an opt-in learned hybrid topology to the existing v2/native-codec parent
U-Net. Keep the selected block intervals, pooling, nearest residual restoration,
parent positions, native VAE C/H/W and native block widths. The initial reference
is the same swapped parent U-Net before adding hybrid modules.

1. Extend the existing hybrid declaration and runtime to retain Anima token lift
   and shared parent grids. Reuse the existing down/up, local convolution and
   compressed-skip modules; initialize only their final projections to zero.
2. Expose an explicit topology-preserving conversion through the existing API
   and editor. Keep hybrid modules opt-in; retain old artifact behavior and strict
   structural-weight loading. A fresh conversion adds modules without fitting or
   replaying a fine teacher.
3. Cover training, checkpointing, optimizer ownership, artifact restoration and
   partition geometry. Keep convolution halos in the actual hidden-grid units.
4. Test FP32/BF16 initial predictions, gradients and checkpoint restoration with
   small Anima/Qwen/Ming models. Reuse the real Anima step-102624 / Qwen2.1 VAE
   comparison to check multiple noise levels and portrait/landscape generation.

Changing the pooling schedule or adding deeper compression is a separate
approximation. Zero learned branches preserve an existing path; they do not
make a changed nonlinear attention topology equivalent. Additional convolution
and skip work is expected, while the current coarse block schedule remains in
effect from the first forward. Long-training quality is outside initial parity.

Existing hybrid ports cover Anima, Qwen-Image 2.1 and Ming-Image 0.1. This change
shares parent transport within those ports; it does not claim a new hybrid port
for every architecture. Owner frontend build/type-check remains separate from
agent static review and API verification.

## Verification record

Implemented using hybrid schema v2, independently of the VAE alignment version.
The existing `/models/rewiring/hybrid/build` API accepts the explicit
`use_default_modules: true` action with empty module lists. It builds the default
learned modules around the exact supplied base topology. The editor exposes
**Add SDXL-like modules (keep topology)**, while inherited/resumed checkpoints
keep their own saved weights. Parent topologies still require Full FT.

The shared runtime constructs hybrid execution after lifting hidden tokens, so
prefix transport, grouped frames and encoder skip replay use the actual fine
grid. Anima retains its verified optimized lift and parent-average RoPE. Native
teacher fitting rejects parent topologies instead of removing their baseline.
Partition convolution halos are converted to native codec tokens before adding
codec context. Automatic halo expansion can change partition attention context;
initial tiled parity is tested with matched input tiles, not different planners.

Real-weight acceptance on RTX 6000 Ada uses the saved run184 step-102624
Anima/Qwen2.1-VAE checkpoint read-only, including its existing trained latent
refiner. Diffusion remains `64x56x92` at 1472x896. Both arms use D2048 with
2 fine blocks at N5152, 24 coarse blocks at N1288 and 2 fine blocks at N5152.

| Measurement | Result |
|---|---|
| FP32-input/no-autocast and BF16-input/autocast, four sigma values | 8 predictions identical; MSE/max-absolute difference 0 |
| Portrait and landscape, Euler40, CFG3.5, identical TE/noise | Final latents identical; decoded image bytes identical |
| Added parameters, rank64 standard option | 4,392,960 across 57 parameter tensors |
| Two synthetic 512px SGD updates, added parameters only | Finite loss; all 57 tensors receive nonzero gradients by update 2 |
| Generation before/after, portrait | 10.52s / 11.24s |
| Generation before/after, landscape | 10.61s / 11.05s |

The model body is loaded in BF16 in both real prediction modes; this is not an
all-FP32-weight GPU benchmark. Small native-model tests separately cover FP32
and BF16 weights, checkpointing, GPU/CPU/recomputed skips, all added parameter
gradients and strict restoration. Timings are one bounded comparison per prompt,
not a throughput benchmark. No quality improvement after long training is claimed.

A later [controlled throughput/VRAM comparison](../audits/ANIMA_VAE_SWAP_STRUCTURE_PERFORMANCE_20261017.md)
measures native, ND-preserving swap, parent U-Net and SDXL-like configurations
with matched weight precision, Full FT updates and CFG inference steps.

Reproduce with `examples/vae_swap_parent_hybrid_parity.py --checkpoint <swap>
--companion-model <native Anima> --output <audit directory> --execute`.
Without `--execute` the script prints its arguments and does not load the GPU.
Local tensors, PNGs and the detailed report are under
`outputs/audits/parent_hybrid_20261017/`; `comparison.png` labels the architecture,
VAE and before/after layout. No run configuration or original checkpoint changed.

The tracked measurement summary（非公開証跡）
omits local source paths and image/tensor payloads.

## CPU, API and static acceptance

Related coverage spans 56 files, run in segments. The prefix before the new
parent-hybrid file passed 538 cases and skipped 16; the completed remaining
14 files passed 212 and skipped 12. The additional parameterized Anima Full FT
writer/optimizer round-trip passed both residual and hybrid variants. Counting
the added hybrid variant once gives **751 passed, 28 skipped, 107 subtests
passed**. Earlier failed checks were corrected test setup: matching SplitLinear
layouts after Anima restore, FP32 tolerance after Qwen restore, and a tile within
the small model's declared RoPE range. Qwen restored state tensors are exact;
its output is checked within the existing FP32 tolerance. Initial hybrid
addition predictions themselves are checked with zero tolerance.

The actual Anima Full FT adapter owns all parent/hybrid parameters, writes and
reloads the checkpoint, restores optimizer state, and matches the next update.
Anima partitioned initial predictions match with identical finite input tiles;
the test rejects a full-canvas fallback masquerading as a split. Ming covers
Design/Layer profiles and references; Qwen covers condition prefixes and strict
structural restoration. GPU/CPU/recomputed skip storage and checkpointing pass.

All 17 changed Python files compile; 14 changed backend modules really import
with CUDA uninitialized. OpenAPI 3.0.3 parses. After the official backend restart,
live inspect/build/validate requests return 200 and retain the production N
schedule. Conflicting default/explicit modules and parent native-teacher fitting
return 422; the schema exposes the opt-in flag as false. No run is active.

Frontend static review covers the shared API types/defaults, explicit conversion,
model/mode/spec request invalidation, unmount handling, persistent conversion
errors, inherited topology and optimizer-layout constraints. Parent topologies
hide native-teacher fitting and explain the Full FT restriction. Frontend
build/type-check and interactive acceptance remain owner-run.
