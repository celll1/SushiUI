# MOSS native layer-count conversion

Date: 2026-10-19. MOSS baseline: `5d2ee3e94`. Shared subsystem imported from
main `c2433b28`; the tracked `tools/probe_inventory.py` dependency and its tests
were also imported from main. The main checkout was not modified.

> Follow-up: Full optimizer-boundary source-state migration is now implemented with bounded CPU acceptance. The refusal described below records the original baseline; see [state migration audit](MOSS_IMAGE_NATIVE_DEPTH_RESUME_2026_10.md).

## Delivered surface

The shared native-depth API/UI now advertises six ports, including MOSS:

- `GET /api/v1/schema/depth-conversion`
- `POST /api/v1/models/depth/preview`
- `POST|GET /api/v1/models/depth/convert`
- `DELETE /api/v1/models/depth/convert/{job_id}`

`DEPTH_CONVERSION_DEFAULTS` in the existing default SSOT supplies every conversion
request default and the UI recipe. OpenAPI includes the request/response fields,
source boundaries and MOSS continuation limit. No training default was added;
the finite training implementation table remains 408 top-level defaults / 448 rows.
The training U-Net editor displays the shared panel once the served schema lists
MOSS. Types, JSON submit, preview, observed-job cancellation, busy/error handling,
model switching and selecting the candidate as a new base were source-reviewed.

MOSS uses `layers`, `num_layers`, block state argument `x`, and identity residual
outputs `proj.o` / `proj.ffn_down`. Added blocks copy compatible native upstream
weights and zero these two output projections. Surviving blocks retain order and
values. Joint indices are reassigned for attention/style consumers. Source model
Parameters, buffers, modes, RNG and loaded component ownership are restored after
jobs; converted candidates are never automatically installed or promoted.

Removals use the common contiguous-stage plan, native hidden interval fitting and
end-to-end prediction distillation. Fit/holdout prompts are disjoint; student
rollouts use fit prompts only. Held-out prompt and early/middle/late output errors
must satisfy the requested limit before publication. Calibration disables MOSS
skip guidance so it executes the complete native block graph, including shallow
candidates. Forward capture supports primitive immutable skip sets and refuses
unsafe set contents. Jobs use the loaded manager device, including CPU, with
CUDA queries/cache operations guarded on the CUDA branch.

## Artifact and training contracts

Native source directories, single-file Full checkpoints and sharded Full
checkpoints are supported. Exact checkpoint precision is reloaded before editing.
Packed/adapted native projections and active block offload refuse. Non-transformer
payloads are retained, and a new `.components.json` stores absolute TE/VAE/tokenizer
locators. Publication uses the shared atomic separate `.depth` directory, refuses
overwrite and cleans transaction scratch on failure/cancellation.

Normal loading validates the MOSS edit plan against source/target configs and
native block/topology mappings. Prior depth records form a bounded chain.
Legacy clean initialization receipts retain their original configs; a validated
depth chain establishes how that source geometry reaches the current graph.
Compatible local refiners retain all weights, rebind their final feature tap to
the target topology and archive the previous manifest in the depth receipt.
Optimizer initialization receipts are retired from the active candidate and
retained as source evidence. Full checkpoints and generated provenance retain
the depth conversion record; PNG provenance reports its compact count/edit/error
summary, marked conversion initialization with image-quality acceptance not established. Prior topology/transition/optimizer initialization metadata is archived without reactivating its old geometry. Oversized depth records refuse before publication. Compatible Parent fine inputs and calibrated codec coefficients remain
unchanged. Identity insertion is not a new image-quality result.

New runs from the candidate support Full, LoRA, FP32 ReLoRA and native Control,
including ordinary exact pending-gradient checkpoint continuation. This is
separate from migrating the *source run* across the depth edit. MOSS source-run
optimizer/EMA/runtime migration is still pending and explicitly refuses before
worker startup. Generic named-state sidecars for the other five ports retain the
shared behavior. No source-run scheduler/RNG/EMA continuation claim is made for MOSS.

## CPU verification

The repo venv runner compiles changed Python and imports production API/trainer
modules with CUDA initialization triggers stubbed. It asserts CUDA remains
uninitialized before and after tests. Production classes run with small synthetic
weights/codecs; no official MOSS weights or GPU were exercised in this extension.

Coverage includes:

- Exact identity insertion output at FP32/BF16 for flat, residual, gated and
  hybrid bodies; inserted output projection gradients; retained native weights
  and reassigned block IDs.
- Native local/global removal fitting with separate held-out native predictions.
- Directory, single-file and sharded source restoration, real CPU generation,
  new Full updates/save/reload and source SHA preservation.
- Repeated clean/Parent/hybrid depth edits, unchanged codec coefficients,
  compatible refiner restoration and generation provenance.
- A real public ASGI job through CPU generation, fixed teacher capture, validation,
  atomic publication, component/source/RNG restoration and normal load.
- Observed-job cancellation during real CPU generation, verified thread exit,
  lifecycle gate release, no published candidate and exact source restoration.
- New Full/LoRA/ReLoRA/Control pending MNT/GAS continuation, reload/unload and
  generation; actual width256 INT8 ConvRot export retains floating bridge weights
  and generates through the normal pipeline.
- Invalid depth history, unsafe capture sets and source-run continuation refuse;
  common depth ports, inventory locking and existing MOSS/quantized checks are
  regression-tested.

Initial checks exposed an incorrect sharding fixture patch target, the shared
inventory dependency missing from this branch, sampling skip indices tied to
pretrained depth, and unsupported immutable skip-set capture. These were corrected
before final acceptance. A job test also refreshed status after verifying thread
exit, eliminating a stale queued snapshot. No failed result counts as acceptance.

Frontend interaction contracts include a fixed pending-state reset on model
switch, late preview/schema rejection, schema-owned settings, real request bodies,
observed cancellation and invalid JSON. The existing shared/MOSS contracts also
run. Type-check and production build use an isolated copy and installed dependencies;
serving output is untouched. Browser operation is not claimed. All 39 changed Python files compile and production API/trainer imports finish without CUDA initialization. Final reports cover **198 passing CPU cases**, including 28 new MOSS depth cases and 170 compatibility cases. Frontend contracts pass **44/44**; isolated TypeScript checking and production build each exit0. Detailed counts,
report/source hashes and build reports are recorded in
data/moss_native_depth_cpu_2026-10.json（非公開証跡）.

## Remaining work

MOSS source-run optimizer/EMA/runtime remapping across native count edits remains
pending. Also pending are official-weight GPU quality/speed/memory, removal quality
and achievable pruning depth, learned vision/reference training, native-no-bridge
clean conversion, velocity-refiner transfer and remaining option cross-products.
The active goal is not complete. GPU checks remain deferred at the owner's request.
