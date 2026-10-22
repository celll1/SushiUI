# MOSS decoder pair verification

2026-10-20, `codex/moss-image`, after `c594749b5`. CPU/static verification;
no deployed weight changes, GPU use or server lifecycle operations.

## Delivered behavior

Decoder publication now independently reopens both checkpoints before atomic
publication. It re-proves the canonical FP32 raw-codec class/config and frozen
encoder/normalization state, reconstructs the expected codec/bridge/refiner
metadata from the source, and compares every shared non-VAE tensor byte for
byte. Only the identity buffers explicitly produced by the decoder rebind may
change. DiT, caption/Qwen, ConvRot codes/scales/markers, frozen FP8 payloads,
structural modules and refiner weights remain covered by the shared comparison.
The verifier loads the raw VAE only, without materializing DiT or Qwen.

The previous readback checked inventory and codec hashes but did not compare
all shared tensor contents. A damaged shared tensor could therefore escape
that readback. Publication now rejects such damage and removes only its owned
staging directory. Signed zero is also compared by bytes in the frozen codec
proof rather than accepting `torch.equal(+0, -0)`.

`verify_pair(source_path, target_path)` is reusable from Python. An independent
CPU CLI re-proves saved artifacts without writing them:

```powershell
<PRIVATE_PATH> tools/verify_moss_image_decoder_pair.py `
  --source-path '<PRIVATE_PATH>' `
  --target-path '<PRIVATE_PATH>'
```

Use a shard index path when sharded. The report includes the actual frozen
codec digest, source/target codec identities, shared tensor count/digest and
rebound identity buffer names. Publication's `decoder_rebind.json` sidecar and
REST completion report include this proof with the final published path.
The compact model metadata/PNG receipt remains compatible. Standalone CLI
verification recomputes the proof; it does not trust that sidecar.

## Contract and limits

All model metadata must match the source-derived rebind result, apart from the
rebind receipt itself, codec serialization hints and packaging `total_size`.
The latter is independently checked against tensor byte ranges. Single/sharded
packaging may differ. File sizes/mtimes detect ordinary concurrent changes;
this is not an authenticated or adversarial filesystem snapshot protocol.
The frozen codec digest describes the FP32 load used by this workflow, not the
original codec's on-disk storage dtype. Shared tensors retain their exact
on-disk dtype/shape/bytes. Only one shared source/target tensor pair is retained
at a time; the extra readback requires a full CPU/disk pass.

This proves a decoder conversion pair, not a model's quality or general
checkpoint validity. It deliberately refuses changes made by subsequent
backbone training. It does not migrate source-bound LoRA/Control identities,
ReLoRA companions or optimizer/runtime state. Strict adapter loaders remain
unchanged. Explicit adapter conversion using this proof is still remaining
work, along with official-weight/GPU quality and browser acceptance.

## Verification

- CPU regression: 49 passed, zero failed/skipped; 21 new adversarial/CLI cases
  plus 28 existing decoder rebind cases. Includes native, legacy bridge,
  target-channel IO, plain/clean Parent, refiner resize, Qwen2.1 RGBA, frozen
  FP8 and ConvRot, repeated rebind and sharded publication.
- New refusals cover shared weight/dtype/key changes, encoder/BN changes,
  metadata/receipt tampering, concurrent changes and cancellation. Injected
  post-write shared corruption prevents publication and cleans its stage.
- Changed Python files compile; real API/trainer imports run with CUDA trigger
  stubs, with `torch.cuda.is_initialized()` remaining false.
- Frontend source review: job `report` is already an open record in TypeScript
  and OpenAPI; phase is a string and counts clear on phase changes. Existing
  cancellation/error/related-run guards apply through the new readback phases.
- Related frontend contract tests: 110 passed. Isolated type-check/build and
  machine evidence are recorded in
  the data file（非公開証跡）. Browser not run.

## Main review

Main `31d89e2e4` adds Anima velocity Parent production-continuation evidence
to the prior `b8ad56633` audit. It changes no shared implementation. The owner
run is untouched; its Anima GPU results are not MOSS acceptance evidence.

### Weights-only adapter follow-up (2026-10-20)

Selected source-bound LoRA/Control generation transfers now use the explicit
[adapter conversion](MOSS_IMAGE_DECODER_ADAPTER_REBIND_2026_10.md). This does not
transfer optimizer/runtime state or ReLoRA companions, and does not relax the
existing generation loaders.
