# MOSS native Hybrid teacher initialization

The public `/models/rewiring/initialize` job now accepts MOSS. Existing schema
and defaults drive the UI; no new public parameter or copied default is added.

| Surface | Implemented | Boundary |
|---|---|---|
| Native ownership | Directory, single-file and indexed-shard sources; matching loaded configuration, shapes and canonical stored weights; no active DiT/text adapters, existing U-Net, codec swap or refiner. Component locators must match the loaded assets. | Native floating and ConvRot only; FP8 and Parent-grid fitting remain refused. |
| Fitting | Shared exclusive frozen teacher, data-noising and full-branch Euler/uniform trajectory targets, multiple resolutions, caption dropout, separate phase optimizers, skip LR multiplier, clipping, weight decay and seed. | Only added Hybrid parameters train. Holdout items are excluded from fit selection. Quality is unaccepted. |
| Optimizers | AdamW and GPU AdamW8bit bindings; shared stochastic BF16 rounding. Standard AdamW uses its native per-tensor updates with one shared FP32 scratch context; independent FP32 moment/clock and rounded-update oracles pass. | CPU requires AdamW and native attention. Actual GPU/8-bit optimizer execution remains pending. |
| Publication | Native tensors and embedded components copied unchanged; fitted modules, topology, initialization lineage and packed decoded-execution declaration added. Same-parent staging, source revalidation, serialized Hybrid tensor verification and existing-output refusal. | A new directory contains the checkpoint/index and component locator. Original tokenizer/TE/VAE assets referenced by locators must remain available. |
| Lifecycle | Public schema/dispatch/UI, loaded manager device including CPU, exclusive owner, status/cancel/failure and release. Flags, modes, RNG, residency, attention/checkpoint settings and packed execution restored. | Browser and official-weight GPU acceptance remain unperformed. |
| Inspection/generation | Initialized lineage appears in model inspection. Strict reload, saved/fitted prediction agreement and production sampler plus VAE decode work on tiny native/packed CPU fixtures. | CPU FP32/BF16 evidence does not establish official image quality or performance. |

**164 unique CPU cases passed**, including **36 MOSS initialization cases** and
shared Anima/Qwen/Ming fitting/export/job and MOSS training regression. The 32-case generation follow-up also verifies initialized-artifact sampling/decode and prediction
agreement at `atol=rtol=1e-6`. Native stored tensors are compared exactly.
Four additional cases verify directly selected floating/ConvRot checkpoint and index inputs. No failures or skips in accepted reports. Backend py_compile and guarded real
imports assert CUDA remains uninitialized. No GPU query, server restart, package
installation or model download is performed.

**309 frontend contracts passed.** Type-check and isolated production build both
returned **0**. UI source review covers dynamic architecture support, defaults,
package naming, returned-file selection, poll/cancel/error paths and initialized
lineage. Browser interaction is unverified. All frontend contracts require the
installed TypeScript path and Moss options/cache JSON exported from the SSOT;
initial incorrectly configured invocations are excluded from accepted evidence.

A stale preset-save guard found during full contract verification now requires
live reference encoding only when Qwen language or vision updates are selected.
Frozen swap/cache/prefetch reference presets reach normal validation. Its VM
fixture supplies the existing model binding; assertions were retained and a
mutable/frozen MOSS regression was added.

See machine-readable receipts（非公開証跡）
and [the implementation table](../guides/MOSS_IMAGE_DESIGN.md).
External VE/gradient routing, further feature combinations and official-weight
GPU/browser/quality acceptance remain part of the full MOSS goal.