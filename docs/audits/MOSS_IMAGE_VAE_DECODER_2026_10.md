# MOSS standalone VAE training acceptance

2026-10-19, dedicated `codex/moss-image` branch. CPU only; no server lifecycle
operations, CUDA initialization or deployed-weight writes.

The RGB-only boundary recorded below was extended by the
[single-frame/RGBA follow-up](MOSS_IMAGE_VAE_FRAME_2026_10.md). This document
retains the original acceptance scope and receipts.

## Implemented boundary

The existing standalone VAE trainer now resolves MOSS-owned codecs without
loading DiT/Qwen. Base/SFT local/shared directories, transformer directories,
native embedded single/sharded Full checkpoints and relative component locators
are covered. Saved non-native codec declarations resolve the raw module, not
the generation facade; external hash changes are refused by the shared resolver.
Native bundled hashes retain their existing strict checks. Reconstruction uses
raw RGB latents: FLUX.2 BN normalization and 2x2 diffusion packing are not added
to the standalone forward.

The VAE-specific resolver validates generated YAML during API create/update.
Encoder training still requires both explicit gates; refusal returns 400 and
rolls back the run transaction. Diffusion-only MOSS preflight no longer rejects
this separate modality. No API parameters/defaults were added. OpenAPI and UI
help describe model-source and export behavior.

| Surface | Evidence / result | Limit |
|---|---|---|
| Model source resolution | Actual tiny codecs, package/transformer, native single/sharded bundles, relative external locator, non-native embedded/locator | No DiT/Qwen load permitted during codec resolution |
| Decoder scopes | all/up_blocks/mid_block/conv_out update; frozen complement fingerprint holds | CPU FP32 |
| Reconstruction | Independent pre-update loss, actual decoder update, unchanged encoder/quant-conv/BN, exact next-update continuation | Selected deterministic AdamW run |
| Pixel loop | Real PNGs, mixed crops, GAS2, EMA, validation, checkpoints/export and stop before first update | Tiny codec, offline losses |
| Encoder opt-in | Both gates required; actual encoder/decoder update and marked export (encoder-only remains refused) | Latent distribution changes by design |
| Saved identity | External swapped codec hash change refused | Shared embedded non-native identity semantics unchanged |
| Export | Actual Diffusers save/reload weight equality and native MOSS decode using export override | Does not automatically rebind a saved Full hash-bound codec |
| Incompatible operations | RGB2D guard and pre-update bare-LDM refusal for FLUX.2 | Video/RGBA supervision remains unimplemented |
| Official codec | CPU 64px native FLUX.2 output update, frozen encoder/BN, no CUDA | Output scope only, no quality claim |

## Official-weight CPU receipt

data（非公開証跡） records the deployed
codec content hash, raw geometry and measured loss. A deterministic 64x64 RGB
ramp encoded to `[1,32,8,8]`; 2,787 decoder output parameters updated. The
frozen fingerprint remained unchanged. The run took about 2.20 seconds after
imports. It wrote no model export and did not modify `<PRIVATE_PATH>`.

## Verification

`backend/tests/moss_image_vae_decoder_test.py` is the focused integration suite.
Shared refusal/scaling/LR and MOSS loader/public-training/swap/config suites
are included in the CPU regression results recorded below. Changed backend
files receive `py_compile` plus guarded real imports; CUDA remains uninitialized.

UI source review covers model filtering, shared schema defaults, nested
`vae_config` payload, restore/edit, encoder acknowledgement, busy/error state
and creation/update paths. The existing training contracts pass (71 tests).
Isolated TypeScript and production build both exit 0:
`outputs/frontend-verification/moss-vae-decoder/check-IND0B4/report.json` on
the owner's verification volume. No browser/live branch UI acceptance is claimed.

An additional pre-existing tagger AST census check fails with `exempt == 0`
instead of 6 (`vae_and_tagger_nothing_trained_test.py`); neither that test nor
the tagger source is changed here. The combined exploratory run had 258 passes
and this unrelated failure, alongside two fixture/API issues corrected before
the final verification. This failure is not counted as a passing check.

Final combined CPU command: guarded runner over `moss_image_vae_decoder_test`,
`test_vae_refusal_matrix`, `test_vae_scaling_factor`, `lr_schedule_vae_resume_test`,
`moss_image_loader_test`, `moss_image_training_public_test`,
`moss_image_vae_swap_test`, `training_config_refactor_test`,
`training_config_cache_wiring_test` and `training_schema_resume_test`.
Result: **320 passed, 119 subtests passed**, exit 0; JUnit receipt
`tmp/moss_vae_decoder_final.xml`. Eight changed/new Python files compiled and
real API/trainer/codec imports completed under CUDA guards. The unrelated
tagger failure also reproduces alone (`tmp/moss_vae_unrelated_tagger.xml`).
OpenAPI YAML parses and the `VaeTrainingDefaults.vae_source` description resolves.

## Standalone option assessment

All **47** SSOT options are listed with defaults and bounded evidence in
the option table（非公開証跡）. Existing shared
RGB loops/losses apply to the raw native codec; that is implementation
feasibility, not proof of every numerical or GPU combination. LPIPS runtime,
pattern/invented-loss MOSS numerical acceptance, nonzero DataLoader workers
and physical GPU precision/optimizer behavior remain explicitly unverified.
No options/defaults are silently removed or changed. Encoder-only training
remains refused by the existing modality contract.

## Remaining acceptance

Official-weight GPU training/generation quality, perceptual-network loss
execution, physical GPU optimizer/offload behavior and the complete option
cross-product remain unverified. These standalone VAE options belong to
`VAE_TRAINING_DEFAULTS`, not the separate diffusion-options census. The native
FLUX.2 codec supports the shared RGB trainer; inherited 5-D/RGBA codecs need
additional dataset/supervision work and are explicitly refused.
