# MOSS MNT sampling and continuation

Date: 2026-10-19. Branch: `codex/moss-image`.

## Change and implementation table

MOSS already consumed shared MNT noise and timestep-stratification machinery.
Its exact runtime recipe did not bind the effective MNT settings. A restored
random state cannot preserve the future training sequence after those settings
change. The recipe now records normalized arguments actually passed to `train`,
rather than assuming constructor/YAML values equal those arguments.

| Option / surface | Implementation | CPU evidence / boundary |
|---|---|---|
| `multi_noise_timesteps` | Effective count binds `moss-mnt-sampling-v1` when greater than one | MNT4/GAS3; checkpoint at step4 retains pending gradients; 16 forwards / five optimizer updates |
| `multi_noise_mode` | Existing independent/shared/trajectory/antithetic generator; normalized mode binds continuation | All four methods and both stratification flags; exact replayed noise and timesteps |
| `trajectory_blend_alpha` | Existing unit-variance anchor blend; only active trajectory alpha binds | Alpha .4, plus LoRA endpoints 0 and 1; inactive alpha omitted |
| `stratified_timesteps` | Shared per-window quantile strata, strict boolean preflight; flag binds continuation | Uniform independent stratum-bin oracle, true/false actual training; shared Beta fallback retained |
| Packed equipped U-Net | Same contract without changing topology, codec or base ownership | All four methods, parent-hybrid ConvRot source, live packed Qwen; Full/ReLoRA explicitly materialize owned weights, LoRA/Control retain packed bases |
| Strict continuation | Changed count/mode/alpha/stratification or missing MNT contract refuses before another forward | LoRA actual restore negatives preserve checkpoint hashes; ordinary positive cases compare model/Control/Qwen and optimizer state within 1e-6, noise/time exactly |
| MNT1 | No new recipe member; the noise mode/alpha/stratification are ineffective | Unit/default compatibility; ordinary shared-trainer regressions |
| Public API / YAML / worker | Existing fields and SSOT defaults; no new parameter | All four methods reach real CPU worker through temporary SQLite and API create/edit/YAML; MNT2/shared/non-stratified policy observed at effective `configure` call |
| UI / OpenAPI | Schema-backed checkbox, disabled until defaults arrive; MOSS resume guidance | TSX syntax and existing Node contract checks; static types, restore/update/submit/error/cancel paths reviewed; owner build/typecheck/browser acceptance pending |
| `fp8_base_dtype` | Explicit refusal, now with specific replay reason | Both supported FP8 spellings refuse in preflight; feasibility assessment below |

New MNT checkpoints require unchanged effective sampling settings for strict
continuation. Older MOSS checkpoints with MNT greater than one lack this proof
and require a fresh training run; they are not silently relabelled as exact.
This does not prevent loading generation artifacts or starting a fresh run from
existing weights. The extra contract applies only to MOSS. Shared sampling math
and other architecture recipes are unchanged.

## Runtime FP8 assessment

Historical assessment: the later [FP8 base audit](MOSS_IMAGE_FP8_BASE_2026_10.md)
supersedes the LoRA/LoHa/LoKr refusal below with CPU-verified reversible replay.
Other method and execution combinations remain explicit implementation boundaries.

Runtime FP8 on floating or explicitly materialized weights is technically
possible, but a training-only cast does not implement the requested feature
end to end. It remains unimplemented and counted among the eight refused or
pending controls.

- The deployed DiT and Qwen sources use `ConvRotInt8Linear`. The legacy
  `_anima_quantize_fp8` loop in `core/vram_optimization.py` patches only
  `nn.Linear`; `_already_weight_only_quantized` detects `Int8Linear` and
  `Fp8Linear`, rather than ConvRot. Reusing that routine would retain ConvRot
  modules while changing other linears and would not provide a defined complete
  FP8 conversion.
- A decoded INT8 source can be rounded into FP8, but this introduces another
  quantization step and changes the base function against which adapters learn.
  It does not restore original floating weights. No quality or memory gain is
  established by that conversion.
- MOSS already binds decoded/native ConvRot base functions in
  `convrot_training.py` and uses reversible adapter-session base execution at
  generation. FP8 needs corresponding target/dtype/provenance declarations,
  reversible window-aware generation execution, strict continuation and
  ownership guards for Full/ReLoRA/DoRA, structural payloads and refiners.
  Those requirements have not been implemented or accepted.

The existing native floating / validated INT8 ConvRot paths remain usable.
Enabling runtime FP8 yields an explicit pre-load error instead of ignoring the
requested base-function change. This is an implementation boundary, not an
assertion that FP8 is mathematically impossible for MOSS.

## Verification and remaining work

The focused CPU suite passed 56 cases with no skips. Tests cover actual shared
Full/LoRA/ReLoRA/Control training, live Qwen, all noise modes, both stratification
settings, trajectory endpoints, packed parent-hybrid sources, pending-gradient
continuation, public API-to-worker transport and five restore negatives.
The initial packed LoRA fixture incorrectly requested Full/ReLoRA-only INT8
materialization; the fixture was corrected without relaxing production guards.

The CPU receipt（非公開証跡） records final source
hashes, accepted log hashes and regression results. Python compilation, real
imports and API/OpenAPI defaults are checked with CUDA initialization stubbed
and asserted false. No GPU context or server process is started.

Static frontend review follows `TrainingRunCreateRequest` fields through the
schema defaults, checkbox state, editing, `updateParam`, existing submission,
error and cancellation paths. The unknown-valued startup defaults are narrowed
to the existing boolean API type; schema loading disables the control. No new
async operation, cancellation path or request field was introduced. TSX syntax
is separate from owner-run semantic build/typecheck.

The census remains 406 top-level defaults and 446 rows: four conditional MNT
rows, 48 shared rows whose full cross-products are unexhausted, and eight
pending/refused controls. Tiny CPU tests do not establish official-weight GPU
quality, variance reduction, VRAM or throughput, nor all precision/codec/options
combinations. Main was inspected at `b6d643fe`; changes since the previous
`36a4bf25` inspection add no files under shared rewiring/component/training-UI
paths. The full MOSS integration goal remains active.

## Final CPU acceptance

The focused suite passed 56 cases and the independent regression run passed
216, with no skips: 272 distinct CPU cases. Regression covers shared MNT noise,
stratified marginal distributions and fallback, timestep morphing, actual MOSS
Full/LoRA/Control checkpoints, ReLoRA pending and post-merge continuation, and
Full topology transitions with optimizer/EMA/Qwen/REPA state. Both processes
returned exit code 0 after their final summaries. The earlier focused baseline
and failed packed-fixture attempt are not added to this distinct-case count.

Six changed/new Python files passed explicit `-m py_compile` and real imports;
API/OpenAPI defaults match the SSOT, with CUDA uninitialized. Ten Node contract
cases and TSX syntax checks passed; owner semantic build/typecheck/browser
acceptance and GPU acceptance remain pending.
