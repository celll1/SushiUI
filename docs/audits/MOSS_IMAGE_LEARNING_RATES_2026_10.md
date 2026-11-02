# MOSS learning-rate and Control depth acceptance

The remaining LR UI default/draft/preview work is covered by [the UI follow-up](MOSS_IMAGE_LR_UI_2026_10.md); this milestone's historical receipt remains unchanged.

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `b1b6dcca`.

MOSS Control's trainable residual blocks were absent from the optimizer depth map: it exposed only frozen DiT layers, so Control parameters all received the outside-stack multiplier 1.0. Each native Control block now shares its matching joint block's physical depth. The shared condition encoder and other outside-stack parameters keep their component base rate. Existing Full/LoRA/ReLoRA depth mapping is unchanged.

## Implementation table

| Option / surface | Implemented behavior | Acceptance boundary |
|---|---|---|
| `learning_rate` and component rates | Existing base fallback and independent DiT/caption/Qwen/Control rates | Actual all-method fallback and explicit-zero update boundaries; a zero denoiser/Control rate preserves its tensors while Qwen updates |
| `lr_layer_decay` | `base * factor ** (n-1-depth)` on native joint layers and matching Control residuals | Independent per-parameter ownership/rates and actual AdamW deltas for residual/gated/parent-hybrid at factors .5/.8; outside encoder unscaled |
| Scheduler / warmup / floor | Existing nine public schedule names and optimizer-update axis retained | Actual Full/LoRA/Control update-time rates match independent arithmetic for all nine names, MNT2/GAS3, total12 and warmup3 global steps |
| Decay and cycle controls | Existing start ratio/step, length, shape, absolute cycle and peak decay | Four scheduler advances exercise explicit floor .2, WSD linear decay, plateau start, REX and restarting cosine; shared schedule regression covers further cases |
| `lr_group_schedules` | Existing component-preserving selection after depth splitting | Packed U-Net/global-summary/live-Qwen pending continuation; mutable grouped Control retains depth/component boundaries under CPU transfer stubs |
| ReLoRA | Merge-driven restart curve remains authoritative; public scheduler/group replacement is explicitly ignored | Actual configured constant/cosine/WSD runs all follow independent restart multipliers, including floor-start re-warmup |
| Exact Control continuation | Active factor and paired-depth semantics recorded as `control_layer_lr` / `moss-control-layer-lr-v1` | Legacy missing marker and changed factor refuse before optimizer updates; factor1 and non-Control recipes add no marker |
| API / UI | Existing fields/defaults retained; OpenAPI and MOSS help explain Control ownership and legacy boundary | Create/edit/YAML and presets verified; depth field and blur fallback read schema defaults, with a pre-default-load guard; owner semantic build/type-check pending |

The original HEAD method was compiled in memory for a negative control. For block0 of four, base .01 and factor .5, it yielded .01 because no Control parameter had a depth; the corrected map yields .00125. Model topology, generation math, parameter names and adapter artifact keys do not change. Only active Control optimizer grouping/rates and its exact-continuation recipe change.

Earlier active Control states with unmapped depth semantics require a fresh run or weight-only warm start. This is an explicit rejection rather than silently assigning old optimizer moments to the new depth groups. Active factor changes also refuse exact continuation. Disabled factor1 retains the previous recipe and grouping; non-Control recipes remain unchanged.

## CPU evidence

**427 Python cases passed**, plus **59 Node contracts**. All used the repository venv with CUDA initialization stubbed/refused and asserted untouched.

**68 MOSS cases:**

- 6 independent Control depth/AdamW cases: residual/gated/parent-hybrid × factors .5/.8, every parameter covered once, component identity retained, update delta from unit gradients compared at absolute tolerance 1e-7.
- 1 foreign/mismatched Control rejection case and 4 method/default-recipe cases.
- 27 actual update-rate cases: Full/LoRA/Control × constant, constant_with_warmup, linear, cosine, cosine_with_restarts, polynomial, plateau_cosine_floor, WSD and REX. Record actual optimizer-step rates and initial rates; compare every owned parameter with a separate arithmetic oracle at relative tolerance 1e-12/absolute 1e-16. Warmup3/GAS3 is one scheduler advance, and total12 is four advances. Component rates are explicitly distinct.
- 3 actual ReLoRA cases: requested constant/cosine/WSD plus a per-group override; all retain the merge schedule. With the recorded total/warmup/merge/floor settings the four update multipliers are 0, 1, .2, 1. The .2 is intentional: restarted warmup begins at the floor.
- 8 all-method actual packed gated/parent-hybrid U-Net, global-summary and live-Qwen pending continuations. MNT2/GAS3, step2 checkpoint, finalstep6; transformer/Qwen/Control tensors and optimizer slots compare at atol/rtol 1e-6. Actual LR/group identities agree exactly across resume.
- 2 legacy-marker/changed-factor Control refusal cases, before optimizer updates.
- 8 public create/edit/YAML cases across methods and factors .5/1. The ratio-bearing plateau component is active so its ratio is actually serialized; Control follows its existing no-caption-adapter API contract.
- 1 grouped mutable-streaming Control continuation with component schedules and layer decay, using CPU transfer slots.
- 8 actual all-method base-rate fallback/explicit-zero cases. DiT/caption/Control remain unchanged at zero while the separately rated live Qwen owner changes.

**359 shared regressions** cover schedule algebra and purity, ReLoRA/timeline/restarts, per-component/depth resolution, component-rate resume alignment and MOSS optimizer groups/policy. Test fixtures were refreshed for current sampler state fields, Chimera's existing depth refusal, plain-JSON nested request transport and the YAML `learning_rate` → `lr` alias. Schedule and optimizer production implementations were not modified. Exploratory failed fixture/oracle runs are excluded from accepted counts; the initial ReLoRA oracle incorrectly assumed a zero rather than floor-start re-warmup and was corrected to the existing contract.

Explicit `-m py_compile` and real imports pass. **81 SSOT/API/OpenAPI defaults** agree, including the 12 LR fields, with unchanged SSOT values. **72 official packed-SFT method/schedule/depth configurations** pass schema/header preflight without loading official weights. The prior 128 checkpoint configurations also remain in the static harness.

Node/static UI review covers depth defaults before/after loading, explicit1 priority, presets for all methods, NumberInput's numeric contract, matching-block explanation and legacy-state boundary, plus unchanged cancellation/error/operation paths and TSX syntax. No owner semantic build/type-check was run. Other LR controls' older literal UI fallbacks remain a separate SSOT cleanup task; only depth-field fallback is changed here.

The census is **406 defaults / 446 rows**. Twelve LR fields now have conditional numerical/integration acceptance, leaving **67 shared-unexhausted** and **8 pending/refused** rows. [The full option table](../reference/validation/moss_training_options_2026-10.md) retains the bounded scope.

No GPU was used. Real CUDA/BF16 update rounding, official-weight quality/convergence, hardware streaming, remaining optimizer/depth/runtime-command combinations and owner UI acceptance remain pending. Main was reviewed at `d575c48d`; its uncommitted work is Anima probes/docs, with no new shared rewiring change.

Machine receipt: moss_learning_rates_cpu_2026-10.json（非公開証跡）.
