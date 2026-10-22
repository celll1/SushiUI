# MOSS retained-refiner Full topology transitions

Explicit Full structure transitions now retain an equipped local refiner when
codec identity, physical grid, feature width and refiner tensor shapes stay
fixed. The refiner consumes restored joint-image features before final norm;
its feature-tap declaration changes with the resolved target topology. This is
an explicit change of the learned function, with no quality-preservation claim.

The converter validates the source manifest and actual FP32 branch tensors
before mutation. It retains the module and all Parameter objects. The transition
receipt binds source/target refiner manifests, and the source runtime view uses
the original spec when proving checkpoint recipe equality. The current target
manifest/spec must still agree with the receipt. Shared named optimizer and EMA
migration retain compatible refiner state alongside the native DiT state.

Resume requires the saved source refiner training state and an optimizer boundary
without pending occurrence gradients. Unrelated runtime recipe changes remain
refused. Simultaneous refiner width changes stay separate; the converter refuses
before replacing modules. Existing explicit refiner removal still uses its
normal path. Changed external hidden-grid/alignment declarations continue to
require explicit removal, because their codec contract must be rebound separately.

The tests cover actual tiny-model Full training, restored named moments and EMA,
generation reload and later ordinary continuation. Direct nonzero-refiner cases
check Parameter/tensor identity and independently evaluate the current base
prediction plus captured restored features through the retained branch. Negative
cases exercise missing/changed source manifests, pending gradients, width changes
and a changed target manifest/spec. CPU proof does not establish official-model
quality, physical CUDA/offload behavior or browser operation.

No public controls/defaults or frontend files change. No server is started or
restarted. Frontend type-check/build and browser acceptance were not repeated.

Refiner rebindings append a same-width preserve event to the existing manifest
lineage, retaining earlier resize history. The transition receipt also keeps the
complete source manifest. Frozen structural optimizer records are validated
against captured source shapes before removed/resized/fresh owners are retired;
compatible parked records retain their history for later mode activation.

## CPU results and lifecycle

The final exact-source shared suite passed **61 cases** in 85.42 seconds,
including **27 new cases**. It covers joint/refiner_only/base_only actual Full
runs, generic refiner resume, Anima refiner numerics and ten existing MOSS
partition lifecycle cases. Earlier combined structure/partition runs passed
150 cases and exposed two frozen-history failures; the final matrix replays
those failures successfully. Earlier fixture corrections and collection failure
remain in the machine receipt（非公開証跡）.

Backend py_compile and actual API/trainer/Control imports pass with CUDA triggers
stubbed; CUDA remains uninitialized. Defaults use param_defaults.py, including
omitted refiner requests. Header-only resolution preserves weights, manifest and
RNG. The regenerated training census covers 410 top-level defaults /450 rows.
Main was read at d195795f5; the new commits record Anima overfit experiments,
without another shared runtime change to port. Main was not modified.

All probe jobs exited before inventory refresh. The shared ignored ledger and
local/moss-retained-refiner-20261021/cleanup-proposal.json record 3,624 synthetic
payload candidates /6,212,379,692 logical bytes and 5,300 protected configuration,
source, input and log files. This is a dry-run proposal; no deletion occurred.

## External hidden-grid follow-up

Physical-codec-preserving external hidden-grid changes now retain the branch
through explicit declaration rebinding; see the [follow-up audit](MOSS_IMAGE_REFINER_HIDDEN_GRID_2026_10.md).
Physical codec replacement and simultaneous refiner width migration remain separate.

## Combined width follow-up

Explicit simultaneous Full topology/refiner-width migration is now implemented;
see [the follow-up audit](MOSS_IMAGE_REFINER_COMBINED_RESIZE_2026_10.md). The
physical codec contract and optimizer-boundary continuation checks remain strict.
