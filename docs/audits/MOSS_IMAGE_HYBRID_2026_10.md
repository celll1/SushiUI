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
existing recompute restrictions. MOSS hybrid training Block Swap and ReLoRA stay
refused. Generation Block Swap is supported with hybrid corrections resident.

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
fitting, partition execution, hybrid ReLoRA and mutable block swap remain outside
this acceptance. Tiny integration evidence does not establish convergence.
