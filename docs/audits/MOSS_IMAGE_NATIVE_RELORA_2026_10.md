# MOSS configured native ReLoRA

> Historical acceptance snapshot. The new gate/hybrid DiT-ownership restriction
> below is superseded by the [frozen-structure follow-up](MOSS_IMAGE_NATIVE_FROZEN_STRUCTURE_2026_10.md).

2026-10-20, `codex/moss-image`, after `9d71b0225`.

## Shipped behavior

FP32 ReLoRA can configure residual, gated and hybrid native-grid U-Net structure
on an ordinary native MOSS base. The default 42-layer gated preset is supported,
as are explicit native-grid specifications and gated hybrid combinations.
New gate/hybrid payloads require `train_unet=true`; Parent and already-equipped
sources retain exact inheritance without topology edits. Precision, ordinary
LoRA algebra, packed-target materialization and structural generation-strength
contracts are unchanged.

`resolve_relora_topology` validates effective requested/preset geometry from
headers before weights load. Existing complete structural payloads keep their
weights and optimizer slots through Linear merge/reset cycles. No new tensor or
metadata format was needed. API requests and YAML workers use the same method
support predicate, and shared feature validation resolves the worker's actual
method flag consistently with the request field.

A native-base adapter resumed through `inherit` restores its declared topology
and canonical configure recipe before train-time preflight. The exact merged
base companion, artifact/base hashes, payload/ownership, optimizer and runtime
recipes still validate normally. This does not migrate optimizer history from
a different source or accept an edited topology.

New native gate/hybrid payload initialization is excluded from the frozen-source
fingerprint: those complete weights are restored from the checkpoint, and their
initial RNG must not invalidate default automatic-seed continuation. The topology,
payload and original frozen weights retain their existing bindings. Equipped
sources keep the old fingerprint branch. Automatic-seed hybrid/gated-hybrid
continuation is bit-exact for model and optimizer state; a separate hash check
accepts different owned initialization and detects changed frozen weights.

The form now exposes the existing structure editor for MOSS ReLoRA. Validated
MOSS LoRA/ReLoRA hybrid drafts can save; the former Full-only save gate blocked
already-supported MOSS LoRA. Model path and draft identity must still match the
validation result. Other architectures retain the old UI boundary; structure
transitions and codec-token policy changes remain Full-only. Existing submit,
edit and preset transport is used, and no defaults or request fields changed.
The OpenAPI mode/hybrid descriptions and native ReLoRA example were updated
before implementation. The example is also validated against a real tiny
42-layer package in the default-preset CPU test.

## New CPU matrix

| Cases | Scope | Count |
|---|---|---:|
| Fixed inherited Qwen | Residual/gated/hybrid/gated-hybrid, CPU checkpoint storage, selected partition/merge-refresh stream/AOT-eager; three packed/materialized seeds | 10 |
| Owned structure | Gated/hybrid/gated-hybrid, DiT-only/joint scopes, floating/packed sources; structural parameter and moment invariance across merges, learned payloads and pending continuation | 8 |
| Automatic topology resume | Native residual/gated/hybrid headers restore through inherit with model-state comparison and a further optimizer update | 3 |
| Invalid policy | Equipped-source edits, new Parent, missing structural ownership, TE-only topology ownership, wrong base, inherited edits, precision/AMP, immutable H2D-only and missing preset | 12 |
| Public transport and learning | Actual ASGI create/params/edit/YAML preparation, live joint Qwen, MNT2/GAS3 merge and native-base generation | 2 |
| Default preset / OpenAPI | Actual 42-layer fixture, implicit gated preset, learned merges, saved-adapter generation and public example validation | 1 |
| Method-field parity | Gated/hybrid accept request and worker method fields; other architectures/methods keep their boundary | 4 |
| Default seed / source identity | Hybrid/gated-hybrid automatic-seed exact continuation; owned initialization is excluded while frozen weight changes remain bound | 3 |

Fixed-Qwen execution cases compare with eager resident execution under the same
partition recipe, then continue pending MNT2/GAS3/EMA state after deleting the
initializer. Packed fixed-Qwen seeds are compatible materialized joint ReLoRA
artifacts. An ordinary packed LoRA seed represents a different base function;
its direct transition to materialized ReLoRA remains refused. Initial fixture
requests crossing that boundary were corrected without relaxing validation.

Structural payloads remain outside Linear factor histories and resets. Existing
source-bound full-payload/cumulative generation and cleanup are used. Stream
cases use logical CPU transfer substitutions, and compiled cases execute real
AOT-eager graphs; neither proves physical GPU behavior or CUDA compiler effects.

The public cases explicitly request and check the two-step merge cadence, zero
restart warmup and encoding modes used by the trainer probe. A six-microstep
CPU probe exercises a merge under GAS3; the temporary DB creation/edit budget
is checked separately. This does not claim execution of a live queued server job.

## Verification

Final CPU regression: **229 passed, 0 failed, 0 skipped**, including 43 new cases.
Frontend contracts: **203 passed**; standalone type-check and isolated production
build both exited 0. Source hashes, command lines, earlier failures and their fixes,
JUnit/log paths and separate frontend results are recorded in
data（非公開証跡）. Changed backend files receive
py_compile and real API/trainer imports with CUDA initialization guarded. CUDA
remains uninitialized. Shared Anima/adapter topology and existing MOSS
Parent/structural ReLoRA/Control/LoRA paths are included in regression checks.

UI review covers the editor visibility, model/draft validation gate, save/create
error paths, Full-only transitions, submit/edit/preset transport and stale draft
handling. Frontend policy/static tests, type-check and isolated production build
are reported separately. No live browser or server lifecycle action occurred.
Main remains `31d89e2e4` (Anima Parent continuation documentation); no newer
shared production U-Net port was identified.

## Remaining acceptance

Physical CUDA transfers, memory/speed, official-weight quality and live browser
acceptance remain pending. ReLoRA still requires FP32 base/training/factors and
mixed_precision=false; LoHa/LoKr/DoRA dense merges and BF16 ReLoRA are unchanged.
Unlisted optimizer, global-summary, codec, refiner, grouped and depth cross-products
are not established by this matrix. New gated/hybrid caption/Qwen-only payload
ownership remains refused; equipped caption/Qwen-only inheritance remains
supported. Parent configuration and equipped-source topology edits require the
existing Full workflow. Deployed model files and GPU state were unchanged.
