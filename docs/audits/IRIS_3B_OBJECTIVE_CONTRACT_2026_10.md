# Iris native objective detection and request contract, October 2026

Evidence: `data/iris_objective_detection_2026-10.json` and
`backend/tests/iris_3b_objective_contract_test.py`.

## Finding and correction

The shared ModelLoader prediction detector had no Iris branch and fell through
to DDPM/epsilon inference. Executing the previous0c3ed8bf detector and the new
one against the actual official FP32 file, ConvRot file and saved step3 BF16
full model reproduces DDPM/epsilon before and flow/velocity after in all three.
These are header/config reads with CUDA uninitialized, not a fresh GPU forward.
The Iris numerical training hook already used its native RGB velocity loss;
this finding does not prove that earlier actual updates used a DDPM loss.
TrainRunner nevertheless resolved shared auto settings and reported/assigned
the wrong objective labels, so this is a real wiring mismatch.

The new detector inspects native Iris configuration first. Supported Iris
packages require flow.prediction=v and three RGB channels; results identify
iris_native_config as their source. Directory, native single-file and sharded
checkpoint forms are tested. Generic legacy ModelSpec labels do not override
the native flow declaration. An unsupported native x-prediction config raises
rather than entering the generic error fallback. This integration's fixed
velocity boundary does not assert that Iris can never be extended to other
objectives.

## Request and direct trainer behavior

Iris noise_process accepts auto/flow and prediction_target accepts auto/velocity.
The existing TrainingRunCreateRequest validator checks them after architecture
detection, independently of rewiring selection. Iris component hooks apply the
same check before actual model/TE loading and publish resolved flow/velocity
attributes. Wrong objectives refuse even with strict_validation=false because
the current hook cannot implement the requested alternative. The ordinary strict
flag retains its shared mismatch behavior elsewhere; it does not switch Iris
loss math or relax this capability boundary.

Five incompatible pairs, both strict values and both API methods are refused.
Direct full constructor tests install a forbidden component-loader sentinel and
prove early refusal before that loader executes. Valid auto/native pairs survive
both LoRA/full API-to-YAML-to-edit roundtrips. A raw Iris full-config generator
without noise_process now chooses the central auto default instead of the legacy
add_noise override. Tiny full training with native objective and both strict
values performs real updates, saves a model and redetects velocity.

Compilation and production imports pass with CUDA uninitialized. The final
related suite has107 passing cases, including existing flow math/backward/sample,
full/resume, config-refactor and v-pred sample-scheduler regression. The old sample
fixture now supplies the attention_backend required by the production sample
hook; no fallback is added to hide absent trainer configuration. These checks
are CPU and request-model contracts, not live owner-server REST/UI/GPU acceptance.

## Schema and frontend review

OpenAPI is updated first and its default/description fields are compared to the
runtime request schema. The three API defaults now read central TRAINING_DEFAULTS
without duplicate literals. Frontend aliases also read startup defaults; selects
remain disabled until their values are known. Iris disables new DDPM/epsilon/x0
selection and explains why strict=false cannot make them supported. Restored
values are retained, including visibly labeled unknown strings, so the user can
select Auto/native explicitly. Other architectures keep their existing options.
Existing optional API types, persisted params/payload and restoration paths are
reviewed; owner build/typecheck/browser verification is still pending.

Remaining scope: whole public REST scheduling/cancellation, all training options,
text encoder training, reference/control conditioning, extended ReLoRA and
actual-weight acceptance of advanced memory/training combinations. Earlier
bounded official GPU flow/LoRA/full evidence remains distinct from this CPU and
header-only change.
