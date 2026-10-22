# MOSS epoch-dynamic crop augmentation

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `b6d27c9c`.

The shared crop planner previously accepted and saved MOSS options, but the trainer's SDXL-only gate ignored them. MOSS now uses the actual pixel crop plan before VAE encoding, and re-buckets original source images each epoch. It does not consume SDXL time_ids.

| Surface | Implemented behavior | Verification / remaining work |
|---|---|---|
| LoRA / Full / FP32 ReLoRA | Shared epoch crop planner and on-the-fly latent encoding | Native floating and packed parent-hybrid sources, live Qwen and pending-gradient continuation on CPU |
| Geometry | Crop boxes are applied to original image pixels; bucket dimensions follow actual codec and U-Net alignment | Independent PIL crop/resize oracle at the VAE input; planner grids 16/32/64 |
| Step accounting | An explicit MOSS step limit is retained during crop-plan precomputation | Ten requested MNT steps encode five batches instead of silently extending to the estimated epoch total |
| Continuation | Active crop policy, effective resolution list/mode and pixel alignment bind the runtime recipe | Changed seed/grid/mode and legacy missing crop contract refuse before an optimizer update; disabled runs add no crop contract |
| Public API / YAML | Existing 12 crop fields round-trip through create, edit, params and preflight | Three methods through isolated ASGI handlers and temporary databases; OpenAPI describes the MOSS boundary |
| Defaults / UI | Crop values and blur fallbacks follow schema defaults; restored crop and bucket geometry survive late defaults | Node contracts cover schema readiness, explicit zero/false/null, late-default merge and stale Control clearing; owner build/browser acceptance pending |
| Micro-conditioning | `crop_microcond_mode=kohya` is retained for shared-format compatibility | Fixed native behavior: it does not change MOSS conditioning |
| Refused combinations | Control, priority sampling, online injection and resolution curriculum | Explicit preflight refusal avoids silently losing the crop plan; these remain future alignment/integration work |

Actual crop replay checks use fresh dataset objects carrying original image dimensions. Reusing the trainer-mutated bucket dimensions as source metadata is not a valid new-launch fixture. Step-2 model and optimizer files are retained and the loaded-checkpoint path is asserted before comparing all replayed latents, model/Qwen weights and optimizer slots. Pixel and replay-latent equality is exact; final weights/slots use 1e-6 absolute/relative tolerance.

The finite option census still contains 406 top-level defaults / 446 nested-inclusive rows. Eleven crop controls move to `conditional_epoch_crop`, and the micro-conditioning field to `fixed_native`; `shared_unexhausted` decreases from 67 to 55. The eight pending/refused rows remain. These counts do not prove every cross-product is accepted.

GPU was not used and CUDA initialization remains false in the CPU harness. No server was started or restarted. Official-weight GPU quality/memory/speed, owner frontend build/browser checks, and crop combinations with swapped codecs, REPA, auxiliary crop loss and the other remaining shared options are unaccepted. Control requires paired condition/outpaint coordinates to follow the same crop before it can be enabled.

Accepted test totals and source/log hashes are recorded in the CPU receipt（非公開証跡）. Exploratory failed logs are excluded from accepted evidence.

Validation: **100 CPU Python cases passed**, including 35 crop cases, and **101 Node contracts passed**. Changed Python files passed explicit `-m py_compile` and real API/trainer/module imports under the CUDA-free harness. All API training defaults equal the previous commit; all 12 crop OpenAPI defaults match the API source. UI-facing static review covered request types, schema readiness, edit/preset/default restoration, the disabled-bucketing payload rule, stale Control clearing and existing request error/cancellation paths. The owner frontend build and mounted browser acceptance have not been run.
