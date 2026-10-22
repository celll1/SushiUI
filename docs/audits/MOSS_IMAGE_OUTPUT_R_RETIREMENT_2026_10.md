# MOSS exact-zero output-R retirement

The common saved format from main `7ca04af237b9c765ca39a45f9311be54020ffe0f` is now supported by MOSS target-channel IO. This is an offline artifact edit for an already exactly-zero, frozen output correction, not an annealing algorithm or plain bridge-free IO conversion. No production weights were modified.

## Saved and runtime contract

`TargetChannelIO.remove_output_noise()` requires calibrated Gaussian target-channel IO, exactly-zero output R, no pending R gradient and frozen R. It removes the Parameter, declares `output_noise_disabled=true` and recomputes declaration identity. Reload constructs no R Parameter. False, numeric/string true, missing Gaussian policy and non-target layouts are refused. Missing/orphan payloads still fail strict model load. Existing artifacts without the flag retain their prior layout.

MOSS's `retire_output_noise(model)` additionally requires an offline eval model with no pending model gradients, live offload conductor or installed adapters. Channel-outer 2x2 packing, input-noise estimation, prior and spatial input/output halos remain. It preserves all remaining parameter objects and values, consumes no RNG and invalidates cached codec identity.

An equipped local refiner keeps its math and parameter identities. Its codec-bound spec is rebound to the new declaration. Existing resize history is preserved, followed by a same-width `preserve` event linking the old/new specs; malformed refiner contracts are refused before editing the bridge. Save the resulting model with updated alignment/refiner metadata and component locators, then reload before starting a fresh training run. An existing trainer/pipeline bundle or optimizer history is not migrated in place.

## Implementation and acceptance

| Surface | CPU evidence | Remaining limit |
|---|---|---|
| Numerical preservation | FP32/BF16 native, residual and parent-hybrid predictions, input and every remaining parameter gradient exactly equal; t=0/1000 | Tiny fixtures; official-weight GPU/quality not measured |
| Artifact load/generation | Single-file floating codec-bound parent-hybrid/global-summary artifacts, with/without a refiner; strict malformed payload refusals | Does not imply nonzero-R removal quality |
| Training | Fresh Full, LoRA, FP32 ReLoRA and native Control; real updates, optimizer/pending-gradient continuation and generation through existing helper contracts | No continuation of the pre-edit optimizer history |
| Refiner/EMA | Existing resize history, joint Full training, EMA cadence/shadows, continuation and single/sharded checkpoint reload | Other update-mode cross-products pending |
| INT8 ConvRot export | Real eligible 256-wide targets, separate export, source bytes unchanged, reload and actual CPU generation, with/without refiner | CUDA performance and official-weight quantization quality pending |
| Public API | ASGI Full create/edit/YAML preflight using saved artifacts, with/without refiner | No new retirement endpoint or UI action |
| Shared Anima reader | Saved retired-R artifact restores through actual Anima loader with exact prediction | Main's separate anneal/plain-IO quality trials remain unaccepted |

`tmp/moss_output_r_final.xml` records **138 passed**, zero failures/errors/skips (37 new cases plus 101 shared declaration/target-channel regressions). The runner imports the production API/trainer stack with CUDA initialization stubs and asserts CUDA remains uninitialized. Fixture-only setup failures during development were corrected before this accepted run. Explicit byte-compilation/import and OpenAPI/default checks are recorded separately in the receipt（非公開証跡）.

Frontend source review: the existing model path and VAE-swap controls consume artifact declarations on the backend. No frontend/default/parameter change is required. API create/edit/YAML tests exercise the existing error path; this offline helper has no request/cancellation lifecycle. Isolated type-check/build status and browser status are separate fields in the receipt.

Main's `ANIMA_OUTPUT_R_ANNEAL_20261019.md` reports failed detail-preservation acceptance for its tested nonzero anneal/readout trials; none is promoted here. Plain bridge-free migration, calibration, live owner-state migration and official-weight GPU acceptance remain separate work.
