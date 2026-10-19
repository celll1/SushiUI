# MOSS analytical native layer-removal folding

Date: 2026-10-19. Baseline: `356bb2467`. Dedicated branch: `codex/moss-image`.
Shared implementation imported from main `17c83bee7`; main was not modified.
The shared-guide conflict was resolved by retaining both the MOSS state-migration
contract and the main analytical-folding documentation.

> Follow-up: [Schedule-Free state carry](MOSS_IMAGE_DEPTH_SCHEDULE_FREE_2026_10.md) now includes analytical-removal sources; the SF-migration remaining item below records this baseline.

## Delivered behavior

The public depth API/UI accepts `compensation: neighbor | linear_fold | none`.
`neighbor` remains the schema-owned default and preserves the existing optimizer
fitting route. Analytical folding and uncompensated deletion ignore local/global
update counts and learning rate. All routes retain held-out prompt/trajectory
acceptance. A failing candidate is not published or installed.

MOSS's native joint block ends with
`x + proj.ffn_down(situ(ffn_hidden, ffn_gate)) * gate_f`.
The output projection is affine and has no subsequent normalization. Its native
gate is `modulation[:, 5, None, :]`, which is shared across that sample's tokens.
The common gated ridge solver can therefore fold its estimated transformation
into that existing Linear. The nonlinear situ activation is upstream and remains
unchanged. Zero/signed gates are handled without division.

| Surface | Implemented and accepted scope |
|---|---|
| Native FP32/BF16 terminal algebra | Independent hook/output-transform versus folded-weight forward comparison; batched signed and zero gates |
| Native state ownership | Existing Parameter identities and state keys retained; only declared `proj.ffn_down.weight` tensors change; no inference-side module/hook added |
| Stage safety | Contiguous removal plus adjacent surviving block in the same stage; compatible following fold optional; hybrid refiner/skip endpoints and inserted intervals retain shared refusals |
| Topology and masking | Flat/residual/gated/hybrid native models, masked multi-sample/text-length forwards, teacher immutability and hook cleanup |
| Numerical controls | PCA rank, relative ridge, spectral cap and deterministic token limit; CPU solver/cache budget and early cancellation |
| Public API | Actual CPU teacher/student trajectories, solve and publication; observed cancellation during the solve releases the gate and publishes nothing |
| Full source-run continuation | Only folded parameter moments/EMA reset by default; explicit retention also tested; retained moments exact, independent FP64 next AdamW update and bit-exact normal continuation |
| Codec and refiner | Actual clean scale2 Parent flat/hybrid artifacts with attached refiner reload and generate; clean/Parent history and refiner weights survive |
| Inherited methods | Folded Parent/hybrid candidates train LoRA/LoHa/LoKr/floating DoRA, FP32 ReLoRA and Control, including pending MNT/GAS continuation and generation |
| Packed export | Actual width256 CPU INT8 ConvRot export restores the Parent input port and generates |
| Generation metadata | Compact depth provenance includes compensation mode and folded projection count; full fold records remain in checkpoint metadata |
| Schema/UI | Six new controls originate in DEPTH_CONVERSION_DEFAULTS; OpenAPI fields/example, TypeScript types and JSON transport are synchronized |

For retained terminal output `z` and target interval gap `delta`, calibration
fits `gate_f * (z Q C)` against `delta` with energy-weighted FP64 normal equations.
The existing weight is rewritten as `W + C.T @ Q.T @ W`. MOSS's native projection
has no bias; no new bias is created. Following folds consume the already corrected
student, while targets come from the original teacher. Held-out rows are never
solver inputs. These are approximate output repairs, not preservation proofs.

The fitted-name list feeds the existing MOSS Full-state conversion receipt.
Consequently only the folded tensors reset; other weights from those same blocks
retain their source optimizer moments. Both `resume_reset_fitted` policies are
verified through real optimizer adoption. Shared rewarmup policy is unchanged;
update-oracle cases explicitly disable it to isolate the saved LR timeline.
New LoRA/ReLoRA/Control runs from candidates retain normal continuation; this does
not add source-run factor/Control-state migration across the removal.

## Verification evidence

Production API/trainer imports and changed Python compilation run through the
repo venv with CUDA initialization triggers stubbed; CUDA is asserted uninitialized
before and after tests. Tests use small synthetic production models on CPU.
The shared opt-in CUDA tests are explicitly deselected, including for MOSS.
Main's official Anima GPU probes are historical context and do not accept MOSS.

Final CPU verification: **249 distinct passing cases** (242 regression plus7
inherited-method/export cases), zero failures/errors/skips. Eight opt-in GPU
cases are explicitly deselected. Source hashes, report counts and frontend build results are recorded in
data/moss_depth_linear_cpu_2026-10.json（非公開証跡）.
Frontend source review covers schema defaults/types, JSON submission of every
control, model switches, busy state, error recovery and observed-job cancellation.
Frontend contracts pass71/71; isolated type checking and production build each
exit0. Browser interaction is not claimed. No server was started or restarted.

## Remaining scope

Official-weight MOSS image quality, removal depth, calibration generalization,
GPU runtime/memory and large-width solver cost remain unaccepted. The CPU toy
cases explicitly use relative RMS1 for plumbing acceptance; strict zero-tolerance
refusal is tested separately. This does not change production's0.05 default.
FP16 storage must be materialized to FP32/BF16 for the analytical solver; direct
FP16 fitting refuses. API precision conversion retains the existing behavior.

Packed/adapted source projections remain unsupported for direct depth editing;
use a floating Full source. Candidate INT8 export is independently verified.
Schedule-Free source-state migration, learned vision/reference training and other
codec/option cross-products remain open. The overall integration goal remains
active, and GPU use remains deferred at the owner's request.
