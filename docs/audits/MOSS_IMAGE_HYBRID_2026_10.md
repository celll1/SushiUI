# MOSS learned hybrid U-Net acceptance, 2026-10-17

Main commits through `2b8ed01d`, including `25f697dc`'s parent SDXL-like modules,
were merged in `2a13bfa3`. Conflict resolution retains MOSS's explicit RoPE token
axis, dynamic block prefix/grid geometry and deferred parent installation. The
shared merge passed 663 CPU tests plus six subtests (17 skips) before the MOSS
port. Main's Anima measurements are reference evidence, not MOSS measurements.

## Implemented boundary

MOSS now installs and executes the shared fixed-width `hybrid_unet_ssdit`
modules: down/up corrections, local depthwise convolutions, optional full-rank
feature fusion and compressed skips. The existing hybrid builder's explicit
`use_default_modules` action retains the supplied residual/parent topology.
Native-codec parent IO, image-first rotary order and per-prompt text prefixes
remain owned by MOSS. New final projections start at zero, preserving the
preceding U-Net prediction rather than promising equivalence after a topology
change. Adding modules preserves existing parameter identities and exposure RNG.

Full training owns selected hybrid parameters alongside the DiT, with independent
caption-bridge ownership/rate. Ordinary LoRA uses the common full structural
payload in addition to low-rank branches; equipped parent IO stays frozen.
Inference composes the shared structural transaction with MOSS's preservation
gates and restores the original module objects/topology after unload. Structural
LoRA requires strength1, U-Net application and no step modulation; zero strength
is refused rather than dropping trained spatial weights. Parent LoRA requires an
equipped checkpoint with unchanged topology. Native and parent Control inherit
the equipped hybrid body frozen and bind its topology into their artifacts.

Global gradient checkpointing covers learned corrections; the configured joint
checkpoint prefix still selects native blocks. GPU/CPU/recomputed compressed
skips work in full-frame training. Output-preserving teacher replay retains its
existing recompute restrictions. MOSS hybrid ReLoRA stays refused. The follow-up
below enables mutable joint-block streaming with GPU/CPU saved skips. Generation
Block Swap is supported with hybrid corrections resident.

Strict Full loading requires all structural weights, validates topology/width,
and restores optional initialization provenance. Full exports/resume and LoRA
exports/resume retain structural state. The inspector now returns a separate
opt-in hybrid preset and meta-module parameter census. Editor help distinguishes
MOSS equipped parent LoRA/Control from the other ports' Full-only parent rule.
The native-teacher fitting service remains limited to its existing architectures;
MOSS uses zero-output additions here, not an unimplemented calibration service.

## Evidence

The training CUDA receipt（非公開証跡） contains 29 actual
RTX 6000 Ada cases:

- 24 FP32/BF16 native/parent cases, checkpoint off/on and GPU/CPU/recomputed skips.
  The parent baseline has nonzero fine-input and phase weights. Adding modules
  keeps output bitwise identical. Three AdamW updates give every added parameter
  a finite nonzero gradient and optimizer state.
- Floating and ConvRot-materialized parent Full: real trainer update, save,
  strict reload and optimizer continuation.
- Equipped parent LoRA: real paired update, preview, structural adapter reload,
  unload restoration, exact-base validation and continuation.
- Native/parent Control: real paired updates, previews, strict artifact handling,
  frozen-body checks and continuation.

Twenty CUDA runtime captures retain device RNG state. Peak allocated was
138,701,312 bytes; this is a tiny-component test, not an official-weight VRAM
estimate or performance benchmark. The owner's generation/training status stayed
idle. Reproduce with `tools/probe_moss_image_hybrid_gpu.py --output <fresh dir>`.

The generation receipt（非公開証跡）
passes 57 cases (53 actual CUDA plus four CPU contracts), 55 conductor lifecycles.
It includes all four image operations with nonzero hybrid weights, ordinary LoRA,
Control, CFG/SLG, pinned/ring1/2, native/gated/parent/hybrid/parent-hybrid/ConvRot,
saved codecs, rollback and reuse. GPU streamed/resident images are byte-identical;
weights, component residency and hooks restore. Corrections remain resident.
Reproduce with `tools/probe_moss_image_generation_swap_gpu.py`.

The complete CPU regression passed 712 tests plus six subtests (17 skips). A
subsequent 33-test focused pass covers the strengthened nonzero-parent oracle,
public ASGI builder, Full/LoRA/Control, strict missing-weight rejection and
explicit ReLoRA/Block-Swap refusals. Sixteen Node behavior tests and ten TS/TSX
syntax transpiles pass. Changed Python compiles and real API/trainer imports
pass with CUDA initialization stubbed. No server was started or restarted.

Frontend types/defaults, the explicit conversion action, parent-mode help,
error/pending handling and structural restoration were statically reviewed.
Owner build/type-check and live branch REST/UI acceptance remain pending.
Official-weight hybrid training/generation quality and performance, teacher
fitting, partition execution and hybrid ReLoRA remain outside this acceptance.
Mutable streaming acceptance is bounded by the follow-up below. Tiny integration evidence does not establish convergence.


## Mutable hybrid block swap follow-up

MOSS now admits native/parent learned hybrid grids through the existing mutable
joint-block conductor. Only joint blocks stream; learned convolutions, fusion,
compressed-skip modules and parent IO remain resident. Pure correction checkpoints
do not replay swapped blocks. The global checkpoint switch is required and the
configured resident prefix still applies; swapped tails always checkpoint.
Full, ordinary LoRA and equipped Control support GPU/CPU saved skips.

CUDA, a fused-backward optimizer and GAS1 are required. Compressed-skip encoder
replay and gated teacher replay reuse block weights in one backward graph and
remain refused. The same topology validator runs in header preflight and before
conductor allocation, including inherited checkpoints with no explicit request
spec. EMA, H2D-only mode and optimizer groups remain refused. Hybrid ReLoRA is
also rejected from source headers before component loading: its complete
structural payload is not an ordinary low-rank branch. A loader trap test covers
both native and parent hybrid source checkpoints; native/residual-parent ReLoRA
continues to pass its existing CUDA merge/resume cases.

The CUDA receipt（非公開証跡） records a
successful 129-case probe (112 actual CUDA plus 17 contracts/legacy cases):

- 21 actual MOSS resident-versus-streamed fused-SGD update oracles, including
  nonzero hybrid corrections and nonzero parent fine/phase weights, GPU/CPU
  saved skips and resident checkpoint limits0/2/all. All model state, including
  resident corrections, matches within the FP32 test tolerance; CPU master
  pointers survive refill/preview moves and the engine flushes without active
  slots.
- 27 actual shared-trainer cases. Ten new hybrid cases span Full/LoRA/Control on
  native and parent grids, Adafactor/AdamW8bit/AdamW8bit-ringbuffer/Lion8bit-ringbuffer,
  GPU/CPU skip storage, pinned/ring1/2 recipes, updates, previews and strict
  checkpoint continuation. Resumed versus uninterrupted two-update state is
  compared for the entire trained scope. These trainers use FP32; a full
  low-precision hybrid-training matrix is not inferred.
- 64 independent partial-block CUDA optimizer oracles in FP32/BF16 retain the
  preceding shared ring-buffer kernel regression. Contracts/legacy cases include
  HTTP/YAML plumbing and early replay/ReLoRA rejection.

Peak allocated was65,923,072 bytes on RTX6000 Ada; duration66.828s. These tiny
components do not establish official-weight throughput, end-to-end memory
savings, quality or convergence. The owner's generation/training status stayed
idle. Reproduce using `tools/probe_moss_image_block_swap_gpu.py --output <fresh>`.

CPU regression passed725 tests and six subtests (27 CUDA skips), followed by a
64-test focused pass including both new inherited-hybrid ReLoRA loader traps.
Changed Python compiles and real API/trainer imports pass with CUDA initialization
stubbed. Sixteen Node behavior tests and ten TS/TSX syntax transpiles pass.
API capability advice, OpenAPI, editor help, training reference and the 404-default
option census are updated. Frontend types, defaults, inherited-mode errors and
existing async/cancel paths were statically reviewed; owner build/type-check
and live branch REST/UI acceptance remain pending. No server was restarted.


The final contract review also corrected pre-existing OpenAPI restrictions that
excluded MOSS from the hybrid architecture enum and excluded shared parent/token-
lift hybrids accepted by main's runtime. The public MOSS builder response is now
checked against the schema's architecture/method allowlists; the Anima token-lift
hybrid branch is retained. Three targeted builder/Full-artifact tests passed after
this schema correction. Frontend types already use the shared architecture string.
