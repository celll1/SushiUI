# MOSS external SigLIP2 training

This extends the [frozen-reference integration](MOSS_IMAGE_EXTERNAL_REFERENCE_2026_10.md).
The existing public VE fields now select and train a local portable or inherited
SigLIP2 component. No new API default is introduced.

| Surface | Implemented | Acceptance boundary |
|---|---|---|
| Source | Local portable safetensors or embedded primary artifact; local-only processor restoration | CPU fixtures; no downloads |
| Update owner | Full floating SigLIP2 backbone/header, FP32 owner, independent shared VE LR with nullable fallback and exact zero | LoRA/Full/FP32 ReLoRA/Control; selected FP32/BF16 and ConvRot cases |
| Encoding | Mutable VE uses live encoding; frozen VE retains live/cache/swap/prefetch | Mutable cached features are refused |
| Routing | Detach Qwen language rows only for retained external references; null/unpaired language remains trainable | Four-method CPU losses and null backward |
| Scope | VE-only LoRA/Full/ReLoRA plus joint DiT/Qwen/Control | Selected CPU scopes; no global method/optimizer cross-product claim |
| Continuation | Real named nn.Module alias feeds optimizer, pending gradients and EMA; VE primary payload restores before optimizer creation | Four-method MNT2/GAS3/EMA and seed-deletion/relocation cases |
| ReLoRA | VE is not a low-rank branch and never merges/reinitializes; shared optimizer reset policy remains explicit | Selected FP32 merges and pending continuation |
| Generation/preview | Primary artifact owns updated VE/processor/state; preview hashes live weights and restores RNG/device | Resumed four-method generation and mutable preview on CPU |
| Public interface | HTTP create/edit/params, YAML and Control worker forwarding; UI source/path/update/LR/routing with mode switching | CPU API/config and frontend static verification; browser pending |

The immutable training lineage hashes source, processor and target width while
primary payload metadata separately hashes current VE weights. A versioned
mutable reference recipe distinguishes this contract from frozen assets. Runtime
binds the update/routing policy, while primary loading verifies actual stored
weights. It does not reread a deleted raw initializer when a selected checkpoint
owns the VE. Native Qwen visual updates are exclusive to native references.

SigLIP2's attention key bias adds the same query-dependent softmax offset to every
key and is an analytic null direction. CPU continuation exposed cancellation
residue in its near-zero autograd gradient, amplified by Adam. The leaf gradient
is set to analytic zero; the parameter remains optimizer-owned and the forward
is unchanged. An independent real-model bias-perturbation oracle verifies output
invariance. No comparison tolerance is relaxed. CPU storage alignment matches the
existing Qwen policy. A real nn.Module alias supplies stable names without
changing the shared optimizer/EMA name scanner. Main checkpoints own VE state;
MOSS does not emit the legacy separate VE sibling as a continuation dependency.

Remaining acceptance includes official weights on GPU, quality/performance/VRAM,
interactive browser operation, broader EMA/precision/optimizer/topology/partition
and reference dataset cross-products, and other shared-unexhausted MOSS options.
The option census has 409 defaults / 449 rows; the four previously disconnected
VE fields now have conditional implementations. This does not complete the full
MOSS goal or prove all cross-products.

## Resume source boundary

API model validation checks option values first, then resolves checkpoint-owned
assets against the actual run directory before DB mutation or output creation.
YAML generation receives the resolved source transiently; it is not serialized.
The worker independently resolves it before dataset discovery. Full loading pins
its actual checkpoint candidate during component setup. Original initializer
paths are excluded from MOSS continuation identity; VE lineage and runtime policy
remain bound. Both deleted and cleared raw seed paths, and a frozen derivative
of a trained VE, have selected CPU continuation acceptance. Mutable owner identity,
FP32 precision and trainability drift refuse before consumption.

## Main U-Net follow-up

During this work main advanced to `f3cba52e9022fd1e0ec01795126042e623298ad3`.
Commit `3268b084b` adds topology-aware DiT checkpoint placement, execution-aware
activation prediction and a public checkpoint policy. Its code and changed paths
were read without changing main. Porting the shared policy/workload contract to
MOSS is the next separate implementation milestone; it is not included in this
VE acceptance or in this branch's current409-default census.

## Generation-only payload handling

A separate real CPU probe found that a VE-only LoRA primary was rejected by the
TE-only structural classifier after its VE namespace was split. Verified owned
VE-only artifacts now count as non-DiT payloads, retain their processor/recipe and
load for generation without a spurious missing-target warning. Full/LoRA/ReLoRA
VE-only training outputs are exercised through actual generation. Zero-strength
LoRA/Control reference recipes no longer constrain the provider selected for the
active generation; their pixel output matches the base. Missing external-provider
lineage reports a validation error rather than a KeyError.

## CPU and frontend acceptance

The broad guarded suite completed **455 passed**, with 50 third-party warnings
and no failures/errors/skips. Final review then removed unnecessary same-device
VE optimizer-state migration; the affected mutable/frozen reference suites were
rerun on the final source: **103 passed**, 13 warnings. These overlap the broad
suite and are not counted twice. Changed Python compiled and the actual API,
trainer and pipeline import stack loaded with CUDA initialization triggers
stubbed; `torch.cuda.is_initialized()` remained false before and after testing.
No GPU compute was run.

Frontend source review covered selector persistence, architecture changes,
reference/update exclusivity, encoding-mode gating, VE-only scope and public
submission. Contract checks passed **275 cases**; isolated type-check and Next
production build both exited **0**. Browser acceptance is pending. OpenAPI YAML
parsed and the 409-default/449-row census was checked. The exact reports and
current source SHA-256 values are in the
CPU receipt（非公開証跡）. This receipt states
the one-line delta between the broad and focused suites; source hashes describe
the final collection, not a retroactive snapshot of the earlier run.

Follow-up: main's token-grid checkpoint policy and execution-memory calibration
are ported in [MOSS execution memory](MOSS_IMAGE_EXECUTION_MEMORY_2026_10.md).
The 409/449 census above remains the historical VE-only milestone.

U-Net composition, VE-only structural carriers, inherited Parent-hybrid
continuation and the public worker scope are extended in
[MOSS external structure](MOSS_IMAGE_EXTERNAL_STRUCTURE_2026_10.md).
