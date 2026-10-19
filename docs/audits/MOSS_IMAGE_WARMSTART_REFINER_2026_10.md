# MOSS warmstart with a fresh local refiner

2026-10-20, `codex/moss-image`, after `97c2f5d86`. CPU/static work only;
no deployed weight changes, GPU use or server lifecycle operations.

## Delivered ownership behavior

A converted MOSS Full model without a refiner can now select its existing
shared optimizer seed together with an explicit first `latent_refiner=attach`.
The architecture must have created a new branch, its output must remain zero,
no branch gradient/update may exist, and the seed must have no refiner contract
or refiner moment entries. Only that refiner field may differ: codec/prediction,
topology and all selected unchanged initial weight hashes remain strict.
Loaded/trained refiners cannot claim this exception; existing compatible
refiner contracts retain the prior behavior.

| Mode | Initial optimizer state |
| --- | --- |
| joint | Matching active DiT/caption/Qwen owners retain validated moments/ages; the new refiner and IO owners start fresh. |
| refiner_only | New refiner owners start fresh; compatible declared inactive DiT/caption owners are parked on CPU with their original moments/ages. Unselected Qwen owners stay outside the recipe. |
| Later joint switch | At an ordinary optimizer boundary, the common local-refiner restore path activates parked moments and preserves per-parameter ages. |

Parked entries use the existing version1 inactive-owner schema. Every hash,
shape, algorithm and moment option is validated before any live optimizer load.
CPU tensor copies make parked moments independent of the seed mapping. Failed
optimizer loads restore already-touched optimizers and leave inactive state
unchanged. Existing IO/global projection exclusions still reset; inactive IO
reservations without a source moment remain empty. No parameter, RNG, scheduler,
EMA or data position is imported by the initializer.

Initialization receipts optionally record `new_refiner` and `parked_records`;
old receipts remain readable. Counts describe initialization, not the current
mode after later switches. The existing new-run path and seed SHA binding are
unchanged. Ordinary resume uses its own saved active/parked states and does not
require the original seed file. A fresh zero branch cannot use base_only before
it is trained; its existing lifecycle guard remains in force.

## CPU acceptance scope

Tests construct actual clean seeds from native FLUX.2, legacy spatial,
target-channel and plain velocity Full sources, for AdamW and Transformers
Adafactor. Separate plain-output seeds also cover fresh attach. Initial
FP32/BF16 owners verify exact appropriately cast active moments, exact parked
CPU moments, fresh output/IO states, unchanged weights/RNG and scheduler.
Low-precision training is not claimed.

Real FP32 joint/refiner_only training covers EMA, MNT2/GAS3 pending continuation
after seed removal, saved initialization provenance, and refiner_only-to-joint
activation with exact source moment inspection before the next update. Loaded
refiners, changed inactive weights/codec, nonzero output, gradients or missing
new-branch identity refuse without partial application. A simulated optimizer
load failure checks active and parked rollback. Public create/edit/YAML and
existing plain/clean warmstart/local-refiner resume tests provide transport and
compatibility evidence. Final CPU regression: **276 passed**, including **124 new
cases** and 152 compatibility cases, exit 0, with no skips
(`tmp/moss_warmstart_refiner_regression.xml`). Changed Python files compile and
real API/trainer imports pass with CUDA uninitialized. Existing anyio,
Pydantic, optimizer-step scheduler and Anima-autocast warnings are unsuppressed.

Frontend contracts: **117 passed**, exit 0 (`tmp/moss_warmstart_refiner_ui.log`).
Type-check and isolated production build both exit 0:
`outputs/frontend-verification/moss-warmstart-refiner/check-nZQg4Y/report.json`
on the owner verification volume. Machine-readable evidence（非公開証跡）
records acceptance scopes. The census remains 408 top-level defaults / 448 rows;
no request/default was added.

Frontend source review covers the existing Full-only seed input, refiner request
and mode controls, saved/edit requests and the updated ownership explanation.
No request/default was added. Type-check and production build use installed
dependencies and isolated outputs; no serving `.next` changes or browser
interaction are claimed.

## Boundaries

Source codec/topology changes, inherited refiner replacement/resizing, source
velocity-refiner transfer, Schedule-Free/other algorithms and Block Swap
warmstart remain outside this contract. CPU parked state consumes host memory
proportional to retained moments. Official-weight memory/performance, GPU,
low-precision updates, additional Qwen/REPA/structural combinations and quality
remain unaccepted. Reusing moments for a new objective is optional initialization,
not exact continuation of the source run or evidence of improved convergence.


## Main review

Main `b8ad56633` adds the Anima velocity Parent rollback experiment and its audit
and example, with no shared production-code delta after the already reviewed
`c5f7976f9`. It selects an earlier velocity function; it does not invert a clean
head regression. No GPU example was executed here and no Anima quality outcome
is treated as MOSS acceptance. MOSS keeps velocity defaults and explicit clean
conversion selection.
