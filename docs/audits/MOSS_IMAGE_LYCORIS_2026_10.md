# MOSS additive adapter acceptance — 2026-10-17

This is the `074a405d` additive milestone. Subsequent [floating-base DoRA
acceptance](MOSS_IMAGE_DORA_2026_10.md) supersedes its earlier DoRA refusal; the
LoHa/LoKr measurements below retain their original scope.

MOSS now trains and generates LoRA, LoHa and LoKr through the architecture-neutral
adapter subsystem. The authoritative generation/training pair tables are in
`backend/core/adapters/capability.py`. The checkpoint identity list now includes
all registered architectures; OpenAPI and frontend adapter architecture types
match it. This identity correction does not enable additional families elsewhere.

## Implementation and constraints

| Surface | Implemented / verified | Boundary |
| --- | --- | --- |
| Algebra | Shared construction, optimizer parameter groups, canonical export, actual MOSS session loader, stacking and removal | No architecture-local algebra implementation |
| Targets | Native joint-block projections and caption bridge; independent ownership/LR | Qwen encoder training remains disconnected |
| Weight formats | Floating and frozen ConvRot; frozen base unchanged | Decomposed families remain refused |
| LoKr options | Balanced or factor=4 geometry; decompose_both on/off; actual rank-two factorization | Scalar training remains refused by the shared resume contract |
| Continuation | Ordinary and MNT2/GAS4, pending gradients, optimizer/LR, noise and sample ordering; native and parent IO | Arbitrary optimizer/recipe changes retain existing refusal |
| Structures | Gated preservation payload and learned native hybrid module export/reload/resume; equipped parent/hybrid inheritance | Structural strengths/ownership rules remain unchanged |
| Generation transfer | Four operations, CFG/SLG, Control, native/packed/gated/parent-hybrid grids; resident/streamed comparison and failure cleanup | CUDA immutable conductor, below native depth |
| Training transfer | Mutable LoHa/LoKr factors on native/packed/parent-hybrid grids, saved previews and optimizer continuation | Existing checkpointing, fused-backward optimizer, GAS1 and structural replay restrictions |
| API/UI | Real POST/GET/PUT + YAML preserve algorithms/options; served transfer flag keeps valid MOSS choices when swap is enabled | Full/ReLoRA/Control do not accept an extended algorithm |
| Metadata | Catalog family, architecture and block detection; saved additive factor dtype retained | Owner live branch/UI build acceptance pending |

Generation install order and mutable training support are separate facts.
`BARE_PARAMETER_TRAINING_SWAP_ARCHS` gates the latter. Both YAML/direct trainer
checks and the served `training_block_swap_bare_parameters` field read that set;
UI choices read the field. Missing capability data fails closed. Other training
transfer engines retain their refusal. The pair tables still decide which family
is trainable before any transfer check can allow it.

The static UI review also found `vae_swap_token_policy` missing from the shared
restore/pass-through key list. It now survives editing and presets, including
preserve-N/D recipes. No public default changed. Shared adapter tests contained
stale registry snapshots and an assumption that every architecture trains LoRA;
they now retain Chimera's closed boundary and YuE2's ordinary-only boundary while
checking the current registry and explicit MOSS row.

## Precision regression found with official weights

An official SFT LoHa probe exposed a prediction relative-L2 error of
0.163669 after save/reload: inference rounded FP32 factors to the BF16 base dtype.
MOSS now keeps the saved LoHa/LoKr factor precision (promoting mixed floating
factor dtypes, excluding alpha). Ordinary LoRA retains its prior dtype behavior.
CPU tests check FP32 and BF16 files over BF16 floating/ConvRot bases; CUDA tests
check FP16/BF16 updates and FP32 factor preservation. These assertions would fail
with the old reader, even when a tiny output difference falls below rounding.

The repaired official packed SFT probes update all 263 targets twice at rank4,
LR0.01 with synthetic five-token conditioning and a 32px packed grid. Both files
reload with **zero prediction difference**, finite gradients and an identical
frozen-base SHA256. The elevated LR stresses the algebra; this is not a suggested
training recipe or evidence of dataset convergence, Qwen training, optimizer
resume on official weights, live REST or image quality.

## GPU evidence

| Scope | Result | Receipt |
| --- | --- | --- |
| Tiny algebra, four operations, transfers, cleanup, mutable shared training and low-precision update/reload | 50 passed | initial matrix（非公開証跡） |
| Final centralized mutable transfer preflight, preview/resume | 6 passed | final mutable matrix（非公開証跡） |
| Factor-preserving FP16/BF16 updates/reload after precision repair | 8 passed | final precision matrix（非公開証跡） |
| Official packed SFT LoHa, 263 targets, two synthetic updates | zero reload difference; peak 9,269,497,344 bytes | LoHa（非公開証跡） |
| Official packed SFT LoKr, 263 targets, two synthetic updates | zero reload difference; peak 6,360,870,400 bytes | LoKr（非公開証跡） |

The six/eight final cases repeat subsets of the 50-case matrix after the relevant
repairs. Owner generation/training were checked idle before/after each probe.
No server was started or restarted. CPU compilation and real imports stub CUDA
initialization; GPU cases run separately without those stubs.

Frontend helper/restoration/result tests: **16 passed**. Eleven TS/TSX files
syntax-transpiled; semantic typecheck/build remains owner-run. The implementation
table and per-option census retain the outstanding mechanisms and quality gates.


## CPU and frontend verification

- MOSS/shared U-Net/adapter/API regression: **1,331 passed, 59 skipped, 6 subtests passed**, 276.53 seconds. Compilation and real imports assert CUDA was not initialized.
- Latest adapter-focused matrix: **381 passed, 14 skipped**; catalog plus mixed LoRA/LoHa/LoKr stacking/step strengths/unload: **4 passed** (two catalog cases overlap the focused matrix).
- LoKr option type validation was tightened after the full matrix: factors must be positive integers or -1 and decompose_both must be boolean. This prevents silent fractional truncation or string-to-boolean changes before loading weights; the final targeted option suite passed **81 cases, 7 skipped**, including the affected shared builder and MOSS LoKr paths.
- Frontend **16 passed**, including saved recipe restoration and served transfer choices. Missing/old capability data does not offer extended swap combinations. Eleven syntax transpiles passed; owner semantic build/typecheck is still pending.
- CPU/UI receipt（非公開証跡）. The per-option census remains 404 top-level defaults / 444 rows; three adapter-axis/options rows are now conditional additive-adapter paths.
