# MOSS native-depth source-state migration

Date: 2026-10-19. Baseline: `7168a35a3`. Branch: `codex/moss-image`.
All verification in this extension is CPU-only with small synthetic production
models and real trainer/API code. Official weights and GPU quality are separate.

> Follow-up: main analytical compensation and the MOSS affine/gate port are now integrated; see [analytical folding acceptance](MOSS_IMAGE_DEPTH_LINEAR_2026_10.md). The main-integration item below records this document's baseline.

> Follow-up: named Full Schedule-Free training-y carry is now implemented; see [SF migration acceptance](MOSS_IMAGE_DEPTH_SCHEDULE_FREE_2026_10.md). Its refusal below is historical.

## Implemented boundary

Full source-run continuation now crosses native layer insertion/removal. Supply
`resume_optimizer` and `resume_state` for the exact selected Full checkpoint;
include `resume_ema` when that source has a shadow. Directory generation sources
still convert without sidecars; source-run migration needs a complete step
checkpoint. Single-file/sharded Full discovery retains the existing loader.
Only completed optimizer boundaries without pending gradients are accepted.
The output name must contain the original `_step_<global_step>`; use the result
as the Full base with ordinary checkpoint continuation and the target topology.
For `carried_step_000002.safetensors`, the continuation run name is `carried`;
its output directory must contain that checkpoint and its same-stem sidecars.
The candidate folder can be used directly, or move the complete checkpoint set
together. Selecting a base model alone does not set the continuation run/output.

| State | Migration behavior | Acceptance |
|---|---|---|
| Surviving native parameters | Rename moments/parameter ages by source identity | Exact CPU AdamW state comparison and independent FP64 next-update formula |
| Added blocks | Copy donor group ownership; empty moments for fresh owners | Actual Full updates, EMA initialization and subsequent checkpoint continuation |
| Fitted surviving blocks | Reset moments/clip history/EMA by default; explicit `resume_reset_fitted=false` retains them | Removal calibration followed by real AdamW updates for both policies |
| Removed parameters | Drop optimizer/EMA/clip owners | Real removal and resume |
| Scheduler and run position | Retain source state JSON, global step and optimizer/scheduler axes | Source step2 to step6, GAS2/MNT2 and scheduler step3 checks |
| RNG and cached latents | Retain runtime payload; validate CPU RNG using isolated generators | Exact torch/NumPy/Python payload comparison and bit-exact interrupted continuation |
| EMA | Rename/drop owners; initialize new/reset shadows from converted weights; preserve update counter | Retained/fresh shadow checks, every2 cadence and saved-step comparison |
| Qwen and refiner | Retain non-layer owners; rebind final refiner feature manifest | Joint language/refiner/hybrid Full continuation |
| Adaptive gradient clip | Rename retained scale/count history; new/fitted owners have no history | Joint Qwen/refiner case with active clip policy and normal continuation |
| Grouped optimizers | Retain component roles and policy; allow native count-driven repartition | AdamW and Adafactor moments plus bit-exact continuation using CPU-emulated mutable transfer slots |
| Clean Parent hybrid | Preserve codec/input corrections and clean prediction contract | Actual scale2 Parent/refiner source run, layer addition and bit-exact continuation |
| Public API/UI | Reuse existing sidecar parameters and schema defaults | Real ASGI CPU worker, artifact adoption and Full update; UI submit/error contracts |

Runtime recipes rebind saved partition/topology and final-refiner declarations.
Policy outside the native edit must match; optimizer algorithm and owner sets
are checked before state loading. Initial conversion runtime records bind the
source recipe, target owners, optimizer-update axis and EMA decay to a receipt.
The receipt carries a plan digest, source-sidecar SHA256 values and target step
identity. Normal subsequent checkpoints retain the receipt in their runtime
recipe without applying migration again. The existing `rewarmup_on_optimizer_reset` policy still applies to new/reset
moments; numerical update tests explicitly disable rewarmup to isolate the
source schedule. CPU storage is aligned for depth
artifacts to avoid mmap-alignment-dependent rounding during resumed GEMMs.

Source state parsing rejects malformed/duplicate/unowned optimizer IDs and
names, incompatible runtime envelopes, bad RNG/EMA values, wrong source steps,
pending gradients and incomplete sidecar sets. Stat identities are rechecked
between request validation and writer creation; publication checks both stat and
SHA256. Sidecars publish in the existing atomic candidate directory. First
migration adoption refuses absent/corrupt EMA or a changed EMA decay instead of
falling back to a fresh shadow. These checks establish artifact consistency,
not proof that independently edited source files came from one training process.

## Verification

The repo-venv runner compiles every changed Python file and imports production
API/trainer modules with only CUDA initialization triggers stubbed; CUDA remains
uninitialized before and after tests. The final report and source hashes are in
data/moss_native_depth_resume_cpu_2026-10.json（非公開証跡）.

Final CPU regression: **187 passed, zero failures/errors/skips**. All **13** changed
Python files compile, and guarded production imports finish successfully.
An explicit empty-moment source fixture also exercises the complete-reset
adoption path and initializes per-parameter age1 on the next update.

The CPU tests use production native models, fitted removals, actual Full training,
real optimizer loading and public ASGI conversion workers. Independent AdamW
checks use FP64 arithmetic on the saved moments and the actual incoming gradient.
Normal interrupted/uninterrupted transformer state, and owned Qwen when present,
are compared bit-for-bit. Grouped transfer tests emulate movement on CPU and do
not exercise CUDA DMA, kernels or GPU memory behavior.

Frontend source review covers schema defaults/types, unchanged sidecar JSON
transport, model switches, observed cancellation, pending state and error recovery.
Contracts pass 70/70. Isolated TypeScript checking and production build each exit0;
no browser operation or serving-output modification is claimed.

## Remaining scope

Schedule-Free source-state migration explicitly refuses; its wrapper/averaging
ownership needs a separate migration design. LoRA/ReLoRA/Control still support
new runs from depth candidates and their normal continuation; source-run factor
or Control state migration is not implemented here. Other precision, optimizer,
crop/exposure/streaming, checkpoint-shard and optional-feature cross-products
need separate numerical acceptance. Preserve source EMA interval settings when
continuing: the legacy shadow stores decay and counter, not update_every.

Main advanced to `17c83bee7` during this work with analytical gated layer-removal
folding. It has been read, not imported by this commit. MOSS has an affine
`proj.ffn_down` followed by `gate_f`, so a MOSS gate/feature port appears feasible;
it needs its own integration and independent regression/holdout acceptance.

Official-weight GPU quality/speed/memory, learned vision/reference training,
remaining codec conversion boundaries and other option cross-products remain
open. The active integration goal is not complete. No GPU was queried or used.
