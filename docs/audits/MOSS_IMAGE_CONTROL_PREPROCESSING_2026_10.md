# MOSS CPU Control preprocessing

Updated 2026-10-17 on `codex/moss-image`.

## Implementation table

| Existing option | Implementation | Verification boundary |
|---|---|---|
| `condition_preprocessors` | Registered shared controlnet-aux names; nullable/empty retains prepared-pair-only behavior. For unpaired items choose deterministically from the list using resolved run seed, canonical item path and zero-based epoch. | Actual CPU Canny pixels match an independently called detector; other detector weights and quality are not accepted by registry wiring. |
| `condition_cache_mode=on_the_fly` | Generate each condition when its training item is loaded. Paired `reference_images[0]` always takes precedence. | RGB float32 `[1,3,H,W]` in `[0,1]`, identical resize target to the guarded target encoding. |
| `condition_cache_mode=pre_generate` | Fill run-local `.moss-conditions` before that epoch's updates, after resume batch slicing. Deduplicate by path and target dimensions; subsequent item loads reuse PNGs. | Cache key binds source SHA256, dimensions, selected processor, installed package version, call arguments and deterministic seed. PNG recipe and decoded-pixel digest are checked; invalid files fail. |
| `conditioning_mode` | Existing `preprocessor` mode supports paired and generated RGB. | Four-channel self-supervised outpaint remains unimplemented. |
| Sample condition | Explicit sample path, existing paired dataset fallback, then a generated condition from the first dataset item at preview size/current epoch. | Actual Control preview exercised; generated conditions are training-only files, not inference adapter tensors. |

No public parameter or API default is added. Defaults remain in
`backend/api/param_defaults.py`. REST create/edit/GET, YAML network config and
runner constructor transport retain both existing fields. The frontend capability
contract no longer forces empty preprocessors or on-the-fly mode for MOSS. The
existing controls, preset/edit/submit paths and cancellation remain in use.

## Execution contract

The shared generator already existed but had no training-loop consumer. The new
MOSS provider calls it on the CPU; detector objects supporting `.to` are explicitly
moved to CPU. Python, NumPy and CPU Torch random states are isolated and restored
even on failure. Generation runs under `no_grad`; selection does not consume the
training noise or data-order random stream. No CUDA generator is forked or seeded.

Prepared references never invoke a detector. Unpaired items without a configured
detector preserve the existing missing-condition skip contract. Invalid configured
names/cache modes fail during public/direct preflight before model loading.
Configured detector, source-image, pair-image and cache errors propagate and fail
the run instead of silently training on another condition. Learned detectors can
require a weight download; this pass does not download learned detector weights.

PNG cache writes use a unique temporary sibling and atomic replacement. Failure
cleans the temporary file. Cache verification checks RGB mode, size, recipe and
pixel digest. Pre-generation checks `.stop_training` between items; an in-progress
CPU detector call finishes before cancellation is observed. It reports the existing
training progress transport with phase `condition_cache`; backend phase_detail and
frontend monitor label/progress eligibility are updated. This phase does not
advance the optimizer-step counter.

Caches retain epoch-specific results in the run directory; storage grows with
unique item/size/epoch combinations. Source bytes are hashed again before lookup.
The recipe binds installed detector package version and call arguments, **not**
the full materialized learned-detector weights. Manually replacing learned weights
under the same version is outside exact cache/resume acceptance; use a fresh run
and remove its cache. Canny requires no learned weights. CPU reproducibility for
other detectors, dependency versions and platforms remains unaccepted.

## Continuation

Control checkpoints carry the ordered processor list, package version and call
arguments in `moss_condition_recipe`. Continuation refuses a changed recipe.
Switching on-the-fly/pre-generate is allowed because generated pixels share the
same seed/recipe; the cache is an optimization, not stochastic runtime state.
Legacy pair-only checkpoints remain resumable with no automatic preprocessors;
legacy checkpoints cannot acquire automatic preprocessing silently.

The resolved run seed comes from the existing runtime continuation contract;
no independent fallback seed or API default is introduced. The new MOSS-only
branches preserve the existing SD Control/outpaint loader. Existing target guards
remain: resize bucketing, no crop augmentation and no disk latent cache; inherited
native/parent/hybrid topology and codec geometry stay frozen during Control runs.

## Acceptance

The related regression suite passes **182 tests**, with **10 CUDA tests skipped**,
in 68.40 seconds. Two later focused checks pass for optimizer-step-preserving
progress and equivalent cache-mode continuation. Frontend helper tests pass
**13 tests**, including syntax transpilation for the config and monitor. These
counts overlap other suites and are not additive. The
CPU receipt（非公開証跡） records the scope
and log fingerprints. Changed Python files compile, real API/trainer/provider
imports pass with CUDA-init triggers stubbed, and CUDA remains uninitialized.

Tests cover
actual Canny pixels, deterministic selection, on-the-fly/cache equivalence, RNG
isolation on success/failure, paired priority, bad paths, cache corruption and
invalidation, atomic failure cleanup, pre-generation deduplication/cancellation,
public create/edit/GET/YAML, actual Control updates and strict resume. Native and
parent grids, ordinary and MNT2/GAS4 continuation and generated-condition previews
are included. CUDA remains uninitialized in the CPU harness.

Static frontend review covers types, capability restrictions, controls,
preset/edit/submit transport, the new phase label, cancellation and propagated
errors. Node helper tests and TSX syntax transpilation are allowed checks;
owner-run build/type-check and interactive branch UI acceptance remain pending.

GPU student verification is deferred at the owner's request while the GPU remains
occupied. No GPU polling or server restart is required for further implementation.
Official-weight automatic-condition training, detector quality, convergence and
all registered detector/weight/dtype combinations are not implied by CPU Canny
and tiny Control tests.

Main was inspected through `ace12c49`: its latest change records Anima codec-flow
calibration experiments and adds probes, without a new shared U-Net runtime port.
No main checkout files were changed.
