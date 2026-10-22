# MOSS parameter tracking: owned leaves, cadence and CPU precision

Date: 2026-10-19. Branch: `codex/moss-image`.

## Implementation table

| Surface | Behavior | CPU evidence / boundary |
|---|---|---|
| `param_tracking` | MOSS inventories actual trainable optimizer-owned leaves, including external Control and REPA projector | All-method native and packed parent-hybrid continuation; actual Control Outpaint + pixel REPA; Full/Control grouped optimizer execution |
| Component grouping | DiT/caption adapters, learned structural/refiner leaves, Control and REPA use existing `unet` metric fields; Qwen maps to `te1` | Exact parameter-ID inventory covers all optimizers, ignores frozen leaves and deduplicates same-bucket aliases; cross-bucket ownership conflicts refuse |
| `param_tracking_interval` | Positive integer; MOSS measures by successful optimizer updates, retaining global forward-step timestamps | MNT4/GAS3 interval2 emits at global steps6/12 (update counts2/4), including a pending-gradient checkpoint at step4; skipped-update helper makes no observation |
| API / YAML / worker | Schema-backed defaults and explicit MOSS Control serialization/dispatch | Real API create/edit/YAML and CPU worker for Full/LoRA/ReLoRA/Control; previously Control omitted the fields at both YAML and worker boundaries |
| Snapshot precision | Existing FP16 CPU snapshots with MOSS-only chunked FP64 norm/delta reductions | Independent FP64 metrics at relative tolerance 1e-11; large uniform/strided inputs and nonmutation proof; numeric blocks never exceed 65,536 elements |
| Baseline / continuation | Each session snapshots its own starting weights, including resume; tracking may be enabled on resume | Actual all-method toggle preserves replayed noise/time, model weights and optimizer state; metric baseline is deliberately not a checkpoint sidecar |
| ReLoRA | Track current trainable factors, not a materialized effective merged-base distance | Actual ReLoRA pending continuation and factor resets retain their existing order; interpretation is explicit in UI |
| UI | Schema-owned state and restore defaults, optimizer-update label, component/precision/baseline guidance | Existing MOSS edit/preset/request and configuration-preservation Node contracts; controlled inputs during schema loading; owner build/typecheck/browser pending |

The former module-root inventory excluded native Control (a separate module)
and REPA projector. The new MOSS inventory uses lightweight `ParameterList`
views of the optimizer's existing Parameter objects; it does not copy or
reparent the model's modules, add optimizer groups or change model state dicts.
Full/LoRA/ReLoRA/Control retain their normal training and generation artifacts.
Frozen packed ConvRot bases are not represented as changing trainable weights.
No new metric columns or REST request fields were added.

MOSS interval semantics now match the tracker's documented optimizer-update
meaning. Measurements are skipped when an update did not apply. TensorBoard and
the existing DB fields retain their forward-step timestamps. Other architecture
inventory and cadence behavior are unchanged. The successful-update counter is
the existing shared training counter; grouped/fused execution follows that
counter's established semantics rather than inventing a second update count.

## Numerical issue and memory boundary

A separate CPU reproduction with 1,048,576 FP16 entries equal to .001 produced
FP32 norm 1.02389395236969 versus FP64 norm 1.0244140625: relative error about
0.000508. The initial actual Control+REPA check also exposed this error in
update norms. The accepted implementation changes MOSS arithmetic instead of
loosening its independent numerical acceptance tolerance.

Storage remains FP16 CPU snapshots, so tiny physical weight updates can still
round away. Each reduction converts at most 65,536 values to one FP64 block
(512 KiB), subtracts and squares in place, then sums chunk totals with
`math.fsum`. The input snapshots remain unchanged, including FP64 helper
inputs. Noncontiguous snapshots can require a per-parameter FP16 flatten copy;
this is not a claim that total tracking memory is limited to one block. The
existing reference and previous snapshots remain the dominant host allocation.
No real CUDA transfer, host peak-RAM or throughput improvement is claimed.

Session baselines restart after resume. Consequently cumulative-drift values
from different training sessions are not one continuous global-baseline series.
ReLoRA factor resets and merges also mean these diagnostics are not a measure
of the complete generated model's functional distance or training quality.

## Verification

The focused suite passed 32 cases, including exact optimizer inventory,
independent norm/delta calculations, successful-update cadence, forward-step
writer timestamps, all-method native/packed parent-hybrid pending continuation,
enabling tracking on resume, actual Control REPA, grouped Full/Control and
public create/edit/YAML-to-real-worker dispatch. Tiny fixtures are FP32 with
FP16 diagnostic snapshots; grouped transfer slots and teacher inputs are CPU
fixtures. Runtime and optimizer comparisons use existing exact-noise and
1e-6 weight/moment continuation checks.

The broader regression run and accepted log/source hashes are recorded in
the CPU receipt（非公開証跡）. An existing
periodic-divisor guard initially failed because its exact-name inventory had
not followed four already-present structural/MNT divisors. Comparing HEAD and
the current AST proved those direct-name divisors unchanged. After checking
positive MNT normalization and validated spatial geometry, the test's exact
set was synchronized; no production modulo guard was removed or weakened.

Static frontend review follows optional API types, schema defaults, edit and
preset restoration, request pass-through, default-loading states, submission,
error and cancellation paths. The existing `unet`/`te1` metric fields and
frontend aliases are retained; TensorBoard emission is inspected in actual CPU
training, while live persistent-DB/browser delivery remains outside this
fixture's scope. Node contracts and TSX syntax do not replace owner semantic
build/typecheck. No server was started or restarted, and CUDA remains
uninitialized.

The census remains 406 top-level defaults / 446 rows, with two conditional
parameter-tracking rows, 41 shared rows whose complete cross-products remain
unexhausted and eight pending/refused controls. Main remains `b6d643fe`.
Official-weight GPU, other precisions/options, physical streaming and learned
quality remain unaccepted. The full MOSS integration goal remains active.

## Final CPU acceptance

The final combined run passed 190 distinct CPU cases with no skips, including
all 32 focused tracking cases, snapshot memory, periodic/no-training guards,
Control pixel REPA, public geometry/worker dispatch and optimizer numerical
continuation. The process returned exit code 0. The earlier focused run and
failed diagnostic attempts are not added to this distinct-case count.

Nine changed/new Python files pass explicit `-m py_compile` and real imports;
the final static log confirms API/OpenAPI/SSOT defaults and CUDA uninitialized.
Seventy-six Node MOSS/edit/preset/configuration contracts and both changed TSX
syntax checks pass. Owner semantic build/typecheck/browser, live metric DB
roundtrip and official-weight GPU acceptance remain pending.
