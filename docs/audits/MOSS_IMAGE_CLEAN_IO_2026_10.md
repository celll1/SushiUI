# MOSS explicit clean-head conversion and training

Date: 2026-10-19. Baseline: `bf7194c7`. Native pretrained MOSS models remain
velocity models. This opt-in port implements the clean-head direction reviewed
on main without changing default generation or training behavior.

## Public operation and source boundary

`POST /api/v1/training/runs/{id}/native-io` accepts
`output_prediction: velocity|sample`; SSOT default is `velocity`. The existing
monitor form, served defaults, CLI worker, cancellation and run-busy protection
share the choice. OpenAPI contains both the field and a clean-conversion example.
For example, with a repository venv:

```powershell
venv/Scripts/python.exe tools/convert_moss_image_native_io.py <checkpoint> <new-output-dir> --output-prediction sample --calibration-manifest <plan.json> --ridge 0.01
```

The initial implementation required a calibrated `target_channels_v1` velocity checkpoint,
no attached velocity refiner, an independent train/validation manifest, explicit
ridge, fresh optimizer state and offline FP32 CPU execution. It retains input
halos/bias/noise prior, global summaries and saved residual/hybrid/Parent topology.
Source files remain untouched. CPU case/teacher packets use owned scratch storage
and the existing cleanup/cancellation contract. No automatic model replacement
or change to the deployed Base/SFT model is performed.

A learned velocity refiner cannot be relabelled as an x0 refiner. Detach it before
conversion, then attach/train a fresh clean refiner. Native-no-bridge and plain-codec sources are now covered by the
[native/plain follow-up](MOSS_IMAGE_CLEAN_IO_NATIVE_2026_10.md). Legacy spatial flat/residual/gated/hybrid sources are now supported by the follow-up in [MOSS_IMAGE_CLEAN_IO_LEGACY_2026_10.md](MOSS_IMAGE_CLEAN_IO_LEGACY_2026_10.md); legacy Parent is supported by the later [full spatial fine-input port](MOSS_IMAGE_CLEAN_IO_PARENT_SPATIAL_2026_10.md). Optional shared
optimizer initialization is now covered by the [clean warmstart follow-up](MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md); the default remains fresh. These are explicit source
boundaries, not claims that those extensions are impossible.

## Equations and artifact contract

The source teacher supplies physical flow velocity `v`. Calibration derives its
clean estimate `x_t - sigma*v`, never a runtime ground-truth input, and regresses
a native channel-outer readout on `[h, sigma*h]`. Parent fitting linearizes its
phase readout before fitting each coefficient block. Validation cases do not
enter the normal equations. Fitted clean MSE measures source-teacher initialization
agreement; it does not measure image quality.

The result keeps target-channel input/global corrections and declares
`output_prediction: sample_v1`. Output R is absent, spatial output halos/bias
start at zero, and a trainable `output_time` matrix stores the second readout:

```
q = W*h + sigma*T*h + learned clean output halos - clean output bias
v_generation = (x_t - q)/sigma
L_prediction = mean((q - x_clean)^2)
```

The generation wrapper converts only after any clean refiner. Training requests
q explicitly, including through partition checkpoints and folded internal calls;
there is no sigma denominator in the training objective. Sigma0 is valid for
clean training and invalid for physical-velocity evaluation. Zero-sigma diagnostic
rollouts return their initial state and finish progress without calling the
undefined velocity. Snapshot diagnostic velocities at sigma0 are explicitly
marked undefined/reported as zero, while clean predictions and targets remain
available under their own keys.

Fresh local refiners declare `PredictionPort(kind=x0)` and refine q. The native
IO learning-rate factor owns both W and T; input/noise correction parameters
retain bridge-factor ownership. Strict run recipes bind direct-clean training,
and Control codec contracts bind the output clock so a same-codec velocity
Control cannot silently load into a clean model. `prediction_target=auto` follows
the saved head; explicit velocity/sample mismatches refuse before loading.
Without guidance loss, prediction and reconstruction MSE coincide on clean heads,
so their interpolation weight does not alter the main loss. Crop decode and
regularization still act as distinct auxiliary objectives.

`moss_clean_io_migration` records calibration source, geometry, manifest identity,
row counts and held-out clean metrics. Normal loading validates the receipt
against the declared head. Full checkpoints, INT8 ConvRot exports and PNG
provenance retain it as initialization evidence, not a new quality result after
training. PNG codec layout additionally declares the clean loss clock and
physical sampler clock. Plain velocity conversion refuses to discard a saved
clean/time head.

## Verified matrix

| Surface | CPU evidence |
| --- | --- |
| Readout and loss | Independent channel/phase equations; q-to-velocity relation; direct clean losses and all gradients at sigma0, 1e-7 and 1; reconstruction mix 0/.3/1; ordinary/Gaussian input IO |
| Calibration | Independent ridge coefficients; resident/disk parity; train/validation isolation; cancellation rollback and hook removal; Parent phase matrix oracle at codec scales2/16 |
| Source/body preservation | Saved Parent/hybrid topology and all non-readout/non-output-bridge weights retained |
| Full continuation | Real saved package generation/PNG metadata, MNT2/GAS2 pending-gradient continuation, restored complete model state |
| Inherited methods | LoRA, LoHa, LoKr, floating DoRA, FP32 ReLoRA and native Control; MNT2/GAS4 continuation including post-merge ReLoRA, optimizer state, reload/unload and generation |
| Refiner | Fresh joint/refiner_only and inherited base_only x0 ports; checkpoint restoration and generation |
| Composition | Parent/hybrid + corrected global summary + x0 refiner + owned Qwen + EMA + partition checkpointing, pending Full continuation |
| Precision | Real CPU FP32/FP16/BF16 forward and strict time-head restoration; training updates in these new tests are FP32 |
| Samplers | All 12 authoritative MOSS sampler IDs, physical-velocity generation with CFG |
| Export | Width256 source with actual INT8 ConvRot linear modules; exact floating time-head retention; normal CPU generation |
| Auxiliary/debug | Direct-q crop decode loss/gradient; detached clean snapshots; sigma0 rollout/progress/RNG/mode restoration; malformed receipt and target/Control-clock refusal |
| API/UI | Real ASGI and CPU subprocess worker; source bytes/scratch cleanup; default/OpenAPI parity; served-default draft and mode validation; existing busy/cancel/error/retry/run-switch paths |

Final acceptance reports cover **159 passing CPU cases**, including 65 new clean
cases and 94 existing compatibility cases. **Eight existing CUDA diagnostic
cases are deferred** under the CPU-only guard. All changed Python files compile
and production API/trainer/model modules import without CUDA initialization.
Shared Anima target-channel tests and native MOSS velocity tests pass. Tiny
fixtures exercise the production classes; they do not establish official-weight
quality or GPU performance. Unsuppressed warnings include existing anyio rewrite,
Diffusers/NumPy deprecations, Anima CPU-autocast and Pydantic dict deprecation.

Frontend source review covers types, served defaults, selection, JSON submit,
clearing/validation, run resets, liveness/busy handling, cancellation, errors and
retry. The new clean-mode validation contract and existing interaction harness
pass **27/27** tests. Isolated TypeScript checking and production build both exit
0; verified frontend files match the final source byte-for-byte. Browser
operation is not claimed. Machine-readable scope, report locations, deferred
CUDA cases and frontend source hashes are in
data/moss_clean_io_cpu_2026-10.json（非公開証跡）.

The implementation table retains 408 top-level training defaults / 448 rows,
with a conditional prediction-target assessment. The additional output choice
belongs to the conversion request/default schema, not a new training-default row.
Official-weight GPU quality/speed/memory, low-precision training acceptance,
remaining option cross-products, the source extensions above and learned
vision/reference training remain pending.
