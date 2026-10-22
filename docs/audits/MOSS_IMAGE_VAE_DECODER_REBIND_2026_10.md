# MOSS decoder-only codec rebind

2026-10-19, dedicated `codex/moss-image` branch. CPU-only implementation and
verification; no owner-server restart or deployed-weight write.

## Contract

`decoder_rebind.export_checkpoint` writes a separate MOSS Full using a raw VAE
export. It checks equal raw class/config (ignoring serialization provenance),
equal state keys/shapes/dtypes and exact equality outside decoder/post-quant
convolution. Encoder, quant-conv and BN are included in a frozen SHA256 proof.
All replacement floating tensors must be finite. Encoder-trained export
sidecars and no-op decoders fail before publication.

Shared checkpoint tensors stream through without a DiT/Qwen load or
materialization. The VAE payload is replaced; active alignment target identity,
Gaussian/target-channel digest buffers and refiner spec binding are updated.
Native FLUX.2 replacements become `identity_native=false` plus plain native IO,
so a fine-tuned decoder is not mislabeled as the official native weight set.
Learned bridge/refiner/Parent parameters and quantization codes/scales remain
unchanged. Refiner resize history is retained as the original manifest inside
the rebind receipt; the active manifest begins at its new codec binding.

Source/index/shard/component-sidecar size/mtime snapshots detect concurrent
changes. Owned temporary directories hold output until inventory, quantization
markers, actual codec hash and refiner shapes are read back successfully.
Cancellation or failure removes only the owned staging directory. Existing
destinations are refused. Decoder copies are released early to bound memory;
no full floating transformer is constructed. A thread-local CPU/no-grad context
also overrides an external default device without changing the loaded pipeline.

## REST and CLI

- POST `/api/v1/models/moss-image/vae-decoder/rebind` with required string fields
  `source_path`, `vae_path`, `output_directory` accepts an offline CPU job (202).
- GET the same endpoint returns state/progress/result/error.
- DELETE its `/{job_id}` child cancels only the matching job. Conflicting jobs,
  obsolete cancellation IDs and existing output directories return 409.
- `tools/rebind_moss_image_vae_decoder.py` accepts corresponding required
  `--source-path`, `--vae-path`, `--output-directory` arguments. Invoke it with
  the repository virtualenv interpreter. The CLI verifies CUDA remains
  uninitialized.

OpenAPI was added before the implementation. There are no new request defaults.
The typed frontend client exposes all three operations. The initial API/CLI
acceptance predates the [monitor panel follow-up](MOSS_IMAGE_VAE_DECODER_REBIND_UI_2026_10.md). Session-scoped thread status is not crash/restart recovery. Completed
model/locator/receipt files persist independently of that status.

## CPU acceptance

| Surface | Actual evidence | Scope |
|---|---|---|
| Native single/sharded sources | SHA256 of original files/shards/component sidecar unchanged; shared output tensors exact | Tiny FP32 codec/model |
| Latent producer | Equal packed encoding and decode against the trained raw decoder | Selected CPU tolerances, not a bitwise image claim |
| Full training | Rebound artifact starts a fresh Full trainer and resaves codec identity | No optimizer/RNG carry |
| INT8 ConvRot | Actual exported packed model/refiner copied with exact code/scale/tensor equality and reload | No requantization |
| Frozen FP8 | E4M3FN/E5M2 decoded Full ownership restores identical FP8 codes/scales after rebind | Tiny CPU, physical CUDA unaccepted |
| Codec/structure variants | Real calibrated legacy, target-channel, plain IO, hybrid/Parent clean and Qwen2.1 RGBA Fulls reload; generation/decode succeeds | Selected tiny configs |
| Refiner | Native/packed/refiner and resized-refiner output reload; learned weights exact and old resize lineage archived | Active identity intentionally changes |
| Metadata | Loader provenance, generated PNG and subsequent Full save retain the rebind receipt | Existing PNG actual-metadata channel |
| Public interface | Real ASGI job completion/conflict/cancel plus a real virtualenv CLI subprocess | No live owner-server/browser claim |
| Failure paths | Encoder/BN/config/encoder-export/no-op refusal; changed source; cancellation during copy and readback | No published partial artifact |
| CPU enforcement | CLI CUDA assertion and execution under an external meta default-device context | No GPU use |

## Verification results

Final CPU regression: **149 passed**, exit 0
(`tmp/moss_decoder_rebind_final.xml`): decoder-rebind acceptance, standalone
native/frame VAE training, local refiner and training export suites. The
source-hash subset also passes separately (2 tests); counts overlap.
All changed/new Python files compile and real API/trainer/codec imports pass
under CUDA guards. OpenAPI paths/methods and all three required request fields
match the runtime router/model. No new API defaults exist.

Existing frontend contract tests: **71 passed**. Typed-client source review
covers request names, job state/result/error types and escaped cancellation ID.
Isolated TypeScript and production build both exit 0:
`outputs/frontend-verification/moss-decoder-rebind/check-nS1M6E/report.json`
on the owner's verification volume. No browser/panel acceptance is claimed.
Machine-readable verification（非公開証跡）
records the focused cases and remaining boundaries.

## Remaining acceptance

Official-weight rebind/quality, physical GPU execution, optimizer/RNG and old
source-bound structural-adapter migration remain unaccepted. SF training-y is
refused; select evaluation-x for inference-oriented rebinding. This is a new
artifact/new-run workflow, not exact training continuation. Crash/restart job
recovery remains absent; live-browser acceptance of the new monitor panel is
still pending. No license/deployment files
under `<PRIVATE_PATH>` were modified.

## Independent readback follow-up (2026-10-20)

Publication now reopens source/target and re-proves canonical FP32 codec state,
source-derived metadata and every shared tensor byte before atomic publish.
The [pair audit](MOSS_IMAGE_DECODER_PAIR_2026_10.md) records the independent CPU
CLI and corruption/cancellation coverage. Old source-bound adapter migration
remains pending.

### Weights-only adapter follow-up (2026-10-20)

Selected source-bound LoRA/Control generation transfers now use the explicit
[adapter conversion](MOSS_IMAGE_DECODER_ADAPTER_REBIND_2026_10.md). This does not
transfer optimizer/runtime state or ReLoRA companions, and does not relax the
existing generation loaders.
