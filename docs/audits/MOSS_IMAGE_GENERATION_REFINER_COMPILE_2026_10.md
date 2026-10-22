# MOSS generation compile for local-refiner blocks (2026-10-21)

## Behavior

The existing `use_torch_compile` request now includes equipped local-refiner
`LocalBlock` convolution/residual math in addition to native caption/joint
blocks. There is no new parameter/default or dependency. The shared pure-math
block selection remains exact-type scoped; structural orchestration, refiner
assembly, current-time/input conditioning, adapters/Control scheduling and
residency hooks remain eager.

An equipped request reports `scope = caption-joint-and-local-refiner-blocks` in
`moss_image_actual.torch_compile`, with each `latent_detail_refiner.blocks.N`
entry carrying actual status/call counts and effective compile options.
Unequipped, disabled and passthrough requests retain existing behavior. The
model is not wrapped as a whole and checkpoint keys/weights are unchanged.

Setup/forward failures fall back for the affected block only. Existing custom
forward ownership is restored exactly at close, including cancellation and
error cleanup. CUDA graphs and weight freezing remain disabled for every block,
including the refiner; this preserves dynamic adapters and streamed storage.
OpenAPI describes the expanded generation scope. The existing training compile
recipe/target set is unchanged, preserving its checkpoint/runtime contract;
this change does not claim compiled refiner training.

## Evidence

The first 15 cases passed with real CPU AOT over nonzero refiners, native/gated/
Parent-hybrid structures, FP32/BF16, ragged text batches and multiple spatial
sizes. They enforce the existing 1e-6 forward tolerance, immutable weights,
refiner call counts, and exact restoration of all forwards. Targeted refiner-only
setup/forward failure tests preserve other compiled blocks and restore both
class and instance-owned forwards. Disabled/zero-denoising passthrough executes
no compiler; all four image HTTP routes save effective per-block PNG/DB receipts.

A separate opt-in physical CPU Inductor test passed using the already installed
MSVC x64 toolchain: **16 unique graphs / 78 generated kernels**. It first runs a
refiner convolution block directly and requires generated kernels before any
native DiT forward, then compares two full-model predictions with eager using
the established 2e-6 tolerance. All refiner blocks execute without fallback;
weights and forwards restore exactly. CUDA availability/count are false/zero,
CUDA device-property queries refuse, and CUDA remains uninitialized. This is
real CPU code generation, distinct from AOT-eager and from pending physical
CUDA/Inductor memory, speed and quality acceptance. All compiler caches and
compiler temporary outputs are isolated under a pre-registered probe root.

The final regression passed **242 cases / 2 opt-in skips**. The skips are the
new physical refiner Inductor case (passed separately above) and the existing
physical native-only case; the latter was not rerun in this change. Thus 243
distinct successful CPU cases are recorded. Regression includes existing
generation compilation, refiner LoRA/LoHa/LoKr/DoRA plus Control, global payloads,
NAG, cache/window paths, CPU transfer substitution, cancellation and refiner/
callback failures. No numerical tolerance was relaxed and no baseline fixture
repair was required.

Every changed Python file was compiled and the real trainer/API stack imported
under CUDA-init stubs with CUDA asserted absent. **63 frontend contracts passed**;
type-check (zero diagnostics) and isolated production build with normal lint/type
gates both exited 0. UI source review covered existing schema-backed defaults,
request serialization and operation paths in all four image panels. No frontend
source or dependency changed. Browser operation and official-weight GPU
acceptance remain pending.

## Resource policy

Registered synthetic tensor/build/compiler outputs are measured throughout.
Configuration, source (including generated C++/Python), logs, XML and compiler/
frontend reports are retained before owner-authorized payload cleanup. No
production server is started/restarted and no dependency is installed/upgraded.
Shared caches, official models and owner training checkpoints are outside cleanup.


## Owned cleanup receipt

All four registered roots were terminal before fresh path/reparse/link/file-
identity/hash/process checks. Source/configuration/logs, generated C++/Python,
XML and frontend/compiler reports were retained. Embedded headers were archived
for 461 synthetic safetensors files; no optimizer checkpoint files were present.
Owner-authorized cleanup removed 722 synthetic/build/compiler binary payloads
(total **682,514,968 logical bytes**). All **1,097 protected paths** remained and
**1,096 regular-file hashes** matched; retained root content measures 8,651,013
logical bytes. Shared ledger/CSV were refreshed. These are logical file-size
receipts, not parallel drive free-space claims. Private evidence is retained at
`<PRIVATE_PATH>`.


## Read-only main follow-up

Main advanced to `2e811ec57` during this change. `b526374b2` adds shared
independent-source output calibration with explicit physical output contracts,
storage-alias refusal and FP32-arithmetic BF16 updates; `2e811ec57` transports
multiscale timestep/checkpoint context through Parent recursion and permits
2D Parent compact regions. Both were reviewed read-only and pinned in the
private archive. They are not included in this generation-compile commit.
MOSS has joint-caption and transactional-calibration extensions that require a
scoped port and separate numerical/continuation acceptance; those are concrete
remaining CPU implementation work, alongside the GPU/browser gates above.
