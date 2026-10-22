# MOSS generation runtime ConvRot acceptance

Date: 2026-10-21. Branch: `codex/moss-image`.

## Shipped behavior

Existing `unet_quantization=int8` and `text_encoder_quantization=int8` now
independently convert native floating DiT and Qwen language Linears in place
on CPU. The eligibility inventories, deterministic FP32 rotation, 256-wide
groups, INT8 codes, FP32 row scales and marker format match MOSS offline
conversion. The shared verified layer converter checks finite source/payload/
reconstruction and relative error before each layer is published. Protected
Linears, embeddings, norms, visual weights and biases retain their values.
The source files are unchanged; a full dense rollback copy is not retained.

Both requested components undergo structure/ownership/adapter preflight before
either converts. Existing checkpoint-owned ConvRot/FP8 layouts are left alone
with `quantization_superseded`; this protects saved base/execution contracts.
Live adapter wrappers, leaf hooks, missing or incompatible native targets
refuse conversion before mutation. Incoming LoRA/Control installation follows
the conversion and retains its existing contract validation. Equipped U-Net
grid dimensions are also checked before persistent conversion; adapters can
still require further validation when they install additional topology.

Each actual module owns its runtime record. Layer failure emits
`quantization_partial` or, before any converted layer, `quantization_fallback`.
Valid converted prefixes remain usable. An INT8 retry continues remaining
layers, preserving already installed modules. Cancellation preserves its
published prefix and propagates; no rollback is claimed. Selecting None or a
foreign precision after conversion emits `runtime_quantization_persistent`.
A forced model reload restores the floating source; an ordinary same-model
load may be a no-op. Qwen overrides acquire independent records and restoring
the original encoder restores its own record. Passthrough image requests do
not convert. Queue residency uses the actual latched runtime format, so a
later None selection does not invalidate already converted components merely
because the requested flag changed.

`moss_image_actual.runtime_quantization` records requested values, effective
status, actual ConvRot/decoded-ConvRot/FP8 Linear counts, converted counts,
per-layer shapes/errors/storage savings, partial
failure details and the actual module record. Receipts are copied, not live
aliases. API PNG/DB output retains these receipts and effective warnings.

The public `runtime_int8_archs()` inventory combines mixed INT8/e4m3 and native
ConvRot architectures. MOSS is deliberately absent from the mixed converter's
`RUNTIME_INT8_ARCHS` and generic selectable `QUANTIZED_LINEAR_ARCHS`; its fixed
ConvRot kernel/saved decoded contract is a separate execution axis. Capability
values allow only INT8 for these MOSS runtime controls. Other precision modes
remain checkpoint-owned. OpenAPI documents this boundary and its examples
match the served list; the description audit now checks the public inventory.
No API default or new request parameter was introduced.

All four image panels expose the capability-gated TE INT8 control and native
ConvRot help. Missing capability data hides the extra control without mutating
stored values; unsupported restored TE choices stay visible as disabled
options. None sends null. Existing controls on other architectures retain their
options. The helper explains that None cannot undo conversion.

## Acceptance boundaries

CPU tests use real small MOSS DiT, recurrent/full-attention Qwen3.5 and native
VAE modules. FP32/FP16/BF16 code/scale parity, protected state and RNG,
checkpoint-owned refusal, cross-component preflight, partial/retry/cancel,
metadata snapshot ownership, Qwen override restoration and persistent residency
keys are checked. Actual four-operation generation, in-process ASGI HTTP/PNG/DB status/warnings
and native/equipped gated U-Net with incoming LoRA/Control are covered. Block
swap composition uses actual CPU math and a simulated transfer surface; it is
not physical CUDA acceptance.

Official Base/SFT deployment and original checkpoints were not rewritten.
CPU RAM still has to hold the floating components and per-layer FP32 work;
this feature is not a disk-streaming loader. GPU memory/speed/quality, browser
interaction and further architecture/adapter/precision products remain pending.
No GPU, server restart or dependency installation was used. Main's committed
HEAD remains `97108ad9e`; its in-progress fresh-clean Anima/shared-swap edits
remain untouched and require review when stable.

## Final verification results

The final source run passes all 181 CPU cases, including 35 new runtime cases.
Actual API/trainer imports and changed-file py_compile pass, with CUDA
uninitialized before and after tests. The suite includes public OpenAPI list
parity. Invalid fixture assumptions encountered during development (pytest's
reserved request name, a one-layer skip index, JSON DB values already decoded,
a mistaken U-Net import, and a non-divisible grid) are retained in diagnostic
logs. The grid case also led to earlier validation before persistent conversion.
No numerical tolerance or compiler gate was relaxed.

The complete shared quantized-capability audit has 31 successful cases and 109
successful subtests, with 10 failures involving existing Ming registration,
loader/export anchors, target discovery and missing runtime-hook test cases.
All 10 failing IDs reproduce using original HEAD quantization/capability source
and match the final audit exactly. They remain visible and are not a green
whole-repository result; this MOSS feature does not change Ming registrations.

Frontend contracts pass all 59 cases with exit code 0; the isolated type-check
reports zero diagnostics and production build exits 0. The final panel
indentation cleanup emits identical runtime JavaScript to the verified copy
for all four panels, with comparison hashes retained. UI source review covers
API fields/defaults, capability loading, stale values, null transport, one-way
state and warning semantics. Browser and GPU results remain pending separately.

At the final read-only inspection, main also contained uncommitted
`core/rewiring/native_initialization.py` and
`docs/decisions/NATIVE_UNET_OUTPUT_INITIALIZATION.md`. The new shared primitive
adds protected native specs, coarse-only fitting, separate held-out prediction
checks and mandatory caller-owned trajectory/generation acceptance before
retiring replay. Native preset defaults now opt into gated teacher preservation;
initial replay adds computation. This is distinct from parent duplication and
from Anima's fresh R-free clean readout fitting. No stable main commit was
available yet. MOSS's existing gated replay is exercised here; adopting the new
shared fitter/default changes and proving official MOSS retirement remains a
separate follow-up. Main snapshots/hashes were retained locally without edits.

## Probe lifecycle

Owner-authorized cleanup removed 2,037 synthetic weight/state/build files,
totaling 3,817,597,726 logical bytes, after a fresh dry-run and matching
owner/path/link/hash/process checks. All 3,912 protected paths remain, with
3,911 regular-file hashes verified. Eleven roots retain 11,787,191 bytes of
configuration, source, inputs and logs/reports. All 1,889 copied weight headers
are valid; embedded configuration/provenance is preserved without tensor
payloads. The ignored shared ledger/CSV and local manifests record cleaned
states and final measurements. Production weights, shared dependencies,
worktrees and main's parallel edits were preserved.
