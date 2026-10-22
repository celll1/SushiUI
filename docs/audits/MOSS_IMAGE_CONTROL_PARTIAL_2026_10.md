# MOSS Control partial conditioning ownership

Baseline `207149b8f`, branch `codex/moss-image`. CPU only.

## Contract

A weights-only Control initializer can retain saved caption, Qwen-language or Qwen-visual components frozen while selected components update in a new run. All conditioning factors remain active and self-contained in the resulting artifact. Conditioning algebra, rank, alpha and target layout must match; a selected component absent from the initializer starts fresh when another saved component is retained frozen. New optimizer, scheduler, EMA and data position are used. Normal resume preserves the saved ownership and runtime settings and does not require the original initializer.

The additive `component-updates-v1` declaration names trainable/frozen components and hashes the frozen payload against its conditioning metadata. Frozen factors retain source bytes and dtypes; their own parameters remain outside optimizer groups and EMA. The runtime recipe and text-cache signature bind ownership, frozen payload, base identity, token budget and compute/factor precision. Generation validates the declaration and exposes `component_updates` in its automatic conditioning receipt. Fully trainable/frozen legacy paths retain their existing formats.

Caption-only and visual-only Control requests previously dropped low-rank settings in YAML/network extraction and runner construction because the guards required language training. The generator, public params extraction, algebra guard and actual runner helper now recognize any explicitly selected MOSS conditioning component. Existing language-training behavior for other architectures is preserved. No defaults or new API parameters are introduced. OpenAPI includes the partial initializer contract and an example; frontend help explains the ownership boundary.

## CPU acceptance

The new suite covers Native/Parent-hybrid LoRA, LoHa, LoKr and floating DoRA; six nonempty proper caption/language/visual subsets; independent frozen FP32 and mutable BF16 factor storage; all four frozen-Qwen text-cache modes; pending MNT2/GAS3 AdamW/EMA continuation without the initializer; actual Schedule-Free continuation and evaluation-x publication; fresh missing selected components; fully trainable/frozen transitions; corruption and changed-ownership/token-budget refusal; decoder-only adapter rebind; public create/edit/params/YAML and actual runner construction/update.

Automatic and explicit production generation paths agree exactly in the matrix. Mixed-factor-dtype cold velocities match exactly; CPU branch storage follows the existing alignment policy without changing tensor values. Decoder-only rebind retains adapter tensor bytes/dtypes exactly and compares production latent trajectories at the established rebind tolerance (atol 1e-6, rtol 1e-5). Its initial zero-tolerance probe found a maximum difference of 2.384185791015625e-7; no production decoder math changed.

The final machine-readable receipt（非公開証跡） records 296 passing regression cases (60 new partial-ownership and 236 existing cases), plus 17 public params round-trip tests and six subtests. OpenAPI syntax and the partial initializer example pass; the option census remains 410 top-level defaults and 450 rows. All changed backend Python compiles and actual API/trainer/pipeline imports run with CUDA uninitialized. Existing pytest/Pydantic/swig warnings remain recorded.

Frontend source review covers selected-component flags, restored params, submit/YAML transport, default ownership and existing cancellation/error paths. Contracts, standalone type-check, production build and browser operation are reported separately. All 64 frontend contracts pass. Isolated type-check exits 0 with zero diagnostics; production build exits 0. Browser operation was not run. No packages or servers are changed.

## Retention and limits

Before deleting synthetic weights and isolated build payloads, source/baseline snapshots, settings, logs/XML, trace, images, complete logical tensor headers, payload hashes and optimizer metadata are retained under ignored main `local/moss-control-partial-20261021` and registered roots. A fresh dry run verifies exact owner/root, links, file identity, size and hash, and active process exclusion; cleanup verifies every protected path/hash afterward. Removed 6,261 files / 3,575,450,257 logical bytes. All 10,883 protected paths and 10,882 regular-file hashes pass post-cleanup verification. Registered probe roots retain 60,102,027 logical bytes, plus the separately protected archive. Complete logical headers for 3,858 tensor files and 2,256 optimizer metadata records are preserved without final read errors; four deliberate malformed fixtures remain raw. Both probe roots are cleaned; the archive stays protected. Production model weights, other owners and shared caches are outside this cleanup.

Physical GPU/optimized-kernel acceptance, official-weight quality/convergence, browser interaction and unlisted precision/optimizer/codec/residency combinations remain pending. BF16 model-wide partial ownership and optimized frozen-visual products are not established by the mixed FP32/BF16 factor test. This bounded change does not complete the whole MOSS integration.

The [BF16 follow-up](MOSS_IMAGE_CONTROL_PARTIAL_BF16_2026_10.md) extends this historical acceptance to BF16 model/training, both source/selected factor precisions and fresh-run ownership swaps. Optimized frozen-visual products remain separate.
