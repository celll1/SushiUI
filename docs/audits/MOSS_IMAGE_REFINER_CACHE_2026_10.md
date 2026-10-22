# MOSS local refiner and inference reuse (2026-10-21)

Follow-up: compatible generation-time adapters and Control, including source-bound
global summaries, are now covered by the [conditioning audit](MOSS_IMAGE_REFINER_CONDITIONING_2026_10.md). Training ownership restrictions remain separate.

## Behavior and scope

Equipped local-refiner models now support the existing Spectrum and FBCache
generation controls. No new parameter or default is introduced. OpenAPI describes
the execution difference; saved per-image sampling acceleration receipts include
`local_refiner_policy`:

| Mode | Effective refiner policy |
|---|---|
| Spectrum output | `whole_refined_prediction_forecast`: anchors execute the full equipped model; forecasts already include the refiner and do not run it a second time |
| Spectrum block | `fresh_from_reused_joint_features`: current input, current base head and current timestep reach the refiner after the block-prefix forecast |
| FBCache | `fresh_from_reused_joint_features`: cached complete joint residual is added to the current joint input; the current output head and refiner execute normally |
| Disabled / zero threshold / too short | `fresh`: equipped predictions execute without reuse; a no-denoising receipt still means no predictions ran |
| No equipped refiner | null; existing unrefined cache behavior is retained |

Reused features and whole predictions are approximate, even when the refiner
executes freshly. This change does not establish image fidelity, speed or memory
savings on official MOSS weights. Cache windows, branch/stage/paired-NAG keys,
actual native-time coordinates, exact-operation bypass and invalidation behavior
retain their existing implementation. Refiner features are exported after joint
execution and fine-grid restoration, so joint reuse still supplies a complete
spatial tensor to the refiner.

## Guardrails

Enabled reuse requires model.eval(), refiner.eval() and no-grad generation.
The existing local-refiner training validator still refuses reuse options;
training/gradient execution is not silently converted into cached inference.
Offload, Control, installed adapters, packed-base and compiler constraints retain
their separate refiner contracts. Supporting inference reuse does not authorize
those additional combinations. No optimizer or export schema is changed.

Native equipped checkpoints now join structural/clean/Qwen checkpoints in the
existing CPU storage-alignment pass at load. Unaligned safetensors parameter
storage changed CPU reduction order and accumulated cache-trajectory differences
(up to 1.12e-4 in the measured tiny output-forecast fixture). Cloning only
unaligned/noncontiguous CPU parameter storage preserves tensor values and closes
that parity gap; assertions check both exact parameter equality and 64-byte
alignment. All three cached trajectories now match bit-for-bit in the dedicated
save/reload tests, without changed tolerances. This does not claim physical CUDA
bitwise determinism.

The old sampler test that rejected every equipped refiner now explicitly tests
the retained training-refiner refusal. Its before-prediction assertion remains.
Other numerical and checkpoint validation tolerances are unchanged.

The broadened regression also exposed three existing fixture failures, reproduced
with HEAD cache/refiner modules before repairs: Control REPA now identifies its
resized canvas separately; runtime-recipe stubs need a transformer; and resumed
swapped Parent models must inherit the saved topology instead of resubmitting
the original source-channel declaration. Fixtures now express those contracts,
including an explicit saved-topology equality assertion. No production validation
was weakened. The new save/reload test also retains the fixture's embedded VAE
when rewriting its nonzero refiner weights. Baseline and failed-run logs remain
retained with the successful-run evidence.

## Verification

The first 60 CPU tests passed with real nonzero MOSS refiners. They cover all
three cache modes, FP32/BF16, native/residual/gated/Parent/hybrid/Parent-hybrid
models, ragged caption batches, exact current input/clock/restored-feature
oracles, current-input FBCache residual math, whole-output double-application
prevention, cancellation/failure hook cleanup, immutable model weights and
actual txt2img/img2img/inpaint/outpaint HTTP with PNG/DB receipts.

The final suite passed **358 CPU cases**, with **24 CUDA cases skipped**. It
adds nonzero saved-artifact reload parity, CFG/SLG/paired NAG, masked source
preservation and Euler/Heun compositions, then runs existing cache/refiner/REPA
regressions. Selected native AdamW and streamed hybrid-recompute/live-Qwen
Adafactor packed-refiner continuation/reload cases also passed; this is not full
packed cross-product acceptance. CUDA init was stubbed for real API/trainer
imports and asserted absent; all changed Python files were compiled.

**63 frontend contracts passed**, and standalone type-check exited 0 with no
diagnostics. Static UI review confirmed all four generation panels consume the
existing capability-driven cache options; training-only refiner advisories
retain the separate training-reuse refusal. No UI source, dependency or default
changed. The isolated production build and its normal lint/type gates also exited 0.
No server was started or restarted; browser and GPU acceptance remain pending.
Probe roots were pre-registered in the shared ignored inventory, with
configuration/source/logs retained before authorized synthetic payload cleanup.


## Owned probe cleanup

All seven jobs/roots were terminal before cleanup. Configuration, source,
input/image assets, logs, XML results and frontend reports were retained.
Embedded headers were archived for 1,506 synthetic safetensors packages;
non-tensor optimizer metadata and scalar counters were archived from 129 files
with weights_only=True, with no unreadable records.

After fresh path/reparse/link/file-identity/hash and process checks, owner-
authorized cleanup removed 1,783 synthetic/build payloads totaling
**6,227,656,873 logical bytes**. All **2,908 protected paths** survived and
**2,907 regular-file hashes** matched; retained content in these roots measures
15,760,775 logical bytes. This is a file-size receipt, not a claim about drive
free-space changes amid parallel agents. The shared ledger and companion CSV
were refreshed. The ignored archive is
`<PRIVATE_PATH>`.
