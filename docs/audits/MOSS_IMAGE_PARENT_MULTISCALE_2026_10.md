# MOSS 2D Parent compact fine-state acceptance

Main `2e811ec57a354d85657f5ea946b7a8abb4343090` was inspected read-only.
Its shared 2D Parent multiscale change is ported on `codex/moss-image`;
its Anima fresh-swap probe and image measurements are not MOSS acceptance.

## Contract

A saved two-dimensional Parent lattice can now contain disjoint compact
fine-state regions in residual or hybrid topology. Parent recursion forwards
the native image timestep embedding and activation-checkpoint flag into the
fine ResNet. MOSS retains its image-first rotary axis, dynamic image geometry,
caption token boundaries and existing rational-grid prefix-copy policy.
Captions remain in the coarse joint stream and never enter spatial fine tensors.
No defaults or request fields change; OpenAPI documents the expanded combination.

Zero-initialized compact corrections preserve the existing learned Parent
prediction exactly. New coarsening is still approximate and requires fitting.
Nested or phase-overlapped compact regions, teacher replay, temporal Parent
grids and compressed-skip replay remain refused. Full trains fine tensors;
equipped LoRA/ReLoRA/Control inherit frozen fine tensors. This change does not
claim fresh compact adapter initialization or image-quality acceptance.

## CPU evidence

Final regression: **254 passed**. Added exact continuation and partition/REPA
all-gradient oracle cases: **12 passed** (266 unique passing cases total).
See the CPU receipt（非公開証跡）.

`backend/tests/moss_image_parent_multiscale_test.py` exercises residual/hybrid
Parent, 3:2 and 2:1 physical grids, FP32/BF16, ragged caption masks, exact initial
outputs, condition identity, checkpoint dispatch, gradients, multiple updates,
and learned-weight native save/reload. Integration cases exercise real Full,
LoRA, ReLoRA and Control training, public preview/conversion/fitting/publication,
ConvRot FP32/BF16 reload, convolution halo resolution, actual CPU AOT output and
parameter gradients, exact four-method checkpoint continuation with frozen/live
Qwen, independent partition/REPA output and all-gradient oracles, and streaming
generation with LoRA/Control/NAG/regional
attention and masked/outpaint reference operations.

The first shared identity fixture used repeated, unlearned Parent fine inputs;
its detail residual was exactly zero and first-step feedback had zero gradient.
The fixture now initializes learned Parent fine-input weights before taking the
baseline. The first MOSS grid assertion incorrectly multiplied caption copies
again after region pooling; it now checks the existing per-token policy. AOT's
first fixture used raw deepcopy, retaining hooks bound to the source. The final
fixture uses production `clone_native`, which rebinds Parent hooks. These are
fixture corrections; output/gradient tolerances and product initialization are
unchanged. Failed logs and JUnit reports remain archived.

Backend checks include py_compile and real API/trainer imports with CUDA
initialization triggers stubbed. Each runner asserts CUDA stays uninitialized.
UI source review covers shared topology types, JSON editor transport,
schema/default loading, stale-result guards, cancellation and error paths.
The editor has no Parent compact rejection; no UI source edit was necessary.
Frontend contract tests: 63 passed. Type-check: passed with zero diagnostics.
Isolated production build: passed, exit 0, using installed dependencies on D:.
Browser interaction was not run. Official-weight GPU quality/memory/speed and
unlisted combinations remain pending. Servers were not started or restarted.

## Probe lifecycle

All probe roots belong to `codex-moss-parent-multiscale-20261021`. The integration
registration initially used an unsupported state name; it was corrected to
`running` immediately after launch. Subsequent launches check registration
success before running. Shared ledger and cleanup evidence remain ignored.
Configuration, source, input assets, logs, JUnit reports, embedded checkpoint
metadata and optimizer metadata are retained in the probe roots and
`<PRIVATE_PATH>`.
Only owner-authorized synthetic tensor and isolated build payloads are selected;
fresh path/link/hash/stat and process checks precede individual-file deletion.

Cleanup completed: **1,698 files / 4,849,396,935 logical bytes** removed across
seven registered roots. All 2,593 protected paths remain; 2,592 regular-file
hashes match. Remaining payload is 16,619,023 bytes. Safetensor metadata from
1,144 files and optimizer metadata from 406 files were read successfully before
deletion. The shared ledger is refreshed and all seven roots are `cleaned`.
Official model storage and production artifacts were not deletion candidates.
