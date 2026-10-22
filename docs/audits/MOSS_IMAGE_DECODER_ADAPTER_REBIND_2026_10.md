# MOSS adapters after decoder-only replacement

2026-10-20, `codex/moss-image`, after `74c8e6301`. CPU/static work only;
no deployed weight changes, GPU queries, CUDA context or server lifecycle work.

## Delivered behavior

`decoder_adapter_rebind.export_adapter` independently verifies the selected
source/target decoder conversion pair, validates the adapter against the source,
updates its source-bound identities and validates it against the target. Every
adapter tensor is then read back and compared byte for byte before a new output
directory is published atomically. Source/model/adapter files are unchanged.
An unknown source identity, partial target match, changed external Qwen/tokenizer,
changed input file or damaged output prevents publication.

The conversion uses the existing generation/training capability table and strict
architecture loaders. It changes no global adapter acceptance policy. Ordinary
same-geometry latent mismatches which previously warned still warn; explicit
plain-codec/Control checks retain their refusals. The converter itself requires
its declared source latent contract to match exactly. Native component files
without embedded codec metadata are resolved through their existing local VAE
locator and must use the native FLUX.2 geometry/normalization.

| Surface | CPU acceptance in this change |
| --- | --- |
| DiT/caption adapters | LoRA, LoHa, LoKr and dense DoRA; nonzero factors, exact tensor retention and corresponding latent forward outputs. |
| Codec/topology | Native, external native source, legacy bridge, target-channel IO, plain IO and clean Parent/hybrid checkpoints. Parent fingerprints are reconstructed at FP32/BF16/FP16 source precision. |
| Control | RGB and outpaint; codec format/geometry rebound without changing conditioning weights. |
| Global summaries | Source-summary identity retained, codec fingerprint recomputed; LoRA and Control payloads validated against both models. |
| Qwen | Joint/text-only LoRA and Control text payloads from actual CPU updates. Qwen is built on meta for shape checks; file fingerprints bind the unchanged external conditioner/tokenizer or pair-verified embedded weights. Frozen-field payload digest is checked. |
| ReLoRA | Actual cumulative exports, including explicitly materialized ConvRot targets, retain their deltas and generation function. Original resume companions are not copied. |
| Quantized base | ConvRot base codes/functions stay in the proven model pair; selected frozen FP8 LoRA/Control function records are replay-validated. |
| Publication | Cancellation in proof/source/target phases; concurrent source/target/adapter modification and injected post-write corruption prevent publication and remove only owned staging. |

Codec declarations, common latent identity, global codec source, Parent base
fingerprint and Qwen/materialization source-file fingerprints are recomputed
from the selected pair. Algebra, ranks, tensor shapes, strengths and learned
values remain unchanged. External text/tokenizer fingerprints are compared even
when the artifact has no Qwen adapter. The existing fingerprint function now
exposes its inventory without changing the hash encoding.

## API and CLI

All four request fields are required; there are no new defaults or diffusion
training options. OpenAPI was updated before the routes. The independent global
job is backend-session scoped and supports canonical request paths, progress,
matching-ID cancellation, deep-copy status, conflict and error handling:

- `POST /api/v1/models/moss-image/vae-decoder/rebind-adapter`
- `GET /api/v1/models/moss-image/vae-decoder/rebind-adapter`
- `DELETE /api/v1/models/moss-image/vae-decoder/rebind-adapter/{job_id}`

```powershell
<PRIVATE_PATH> tools/rebind_moss_image_decoder_adapter.py `
  --source-path '<PRIVATE_PATH>' `
  --target-path '<PRIVATE_PATH>' `
  --adapter-path '<PRIVATE_PATH>' `
  --output-directory '<PRIVATE_PATH>'
```

Use index paths for sharded models. The adapter is one safetensors file; an
existing output directory is refused. Output contains
`moss_image_adapter.safetensors` and `adapter_rebind.json`. The metadata receipt
records the original adapter SHA256, model-pair proof and weights-only boundary;
the sidecar/job report also records the output SHA256 and tensor count.
Schedule-Free adapters require evaluation-x; training-y is refused.

## Boundaries

This transfers adapter generation weights. Optimizer/RNG/scheduler/dataset state,
ReLoRA resume companions, training position and frozen conditioner caches are
not migrated. Frozen conditioner signatures remain source history and do not
establish continuation. Fresh-run adapter initialization and continuation from
converted artifacts need separate acceptance; no such claim is made here.
Exact source-bound fingerprints must match: an equivalent resave with another
source file hash cannot masquerade as that source. Unlabelled/unknown-source
adapters are not inferred from shapes.

The verifier currently materializes source and target transformers on CPU and
hashes component files; official-size CPU memory/time is unmeasured. Qwen weights
are not materialized. File size/mtime guards detect ordinary concurrent changes,
not an authenticated adversarial filesystem snapshot. Remaining cross-products
include jointly combined FP8/Parent/other precision and optimizer modes. A new
monitor form, crash recovery, live browser and official-weight/GPU/quality
acceptance remain pending. Existing decoder monitor controls do not silently
convert or replace selected adapters.

## Verification

New CPU cases cover both valid and refused transfers, exact payload retention,
real LoRA/Control/Qwen/ReLoRA updates, generation parity, REST completion/conflict/
cancellation, schema/request parity and the CLI. The output oracle aligns CPU
storage through the existing helper to avoid mmap alignment-dependent FP32
rounding differences. It compares latent forwards and text embeddings, not image
quality from the changed decoder.

Final regression: **173 passed**, including 49 new conversion cases and 124
existing cases; zero failed/skipped. Changed Python compilation and guarded real
API/trainer imports pass with CUDA uninitialized. Frontend: **113 contract tests
passed**, isolated type-check/build both exit0. Existing pytest/Qwen/Pydantic
deprecation warnings are recorded; browser was not run.

See machine evidence（非公開証跡） for the final
CPU counts, guarded imports/compilation and frontend checks. Frontend source
review covers the new required-path types, status signal propagation, observed
job ID escaping and unchanged error propagation. The existing monitor remains
unchanged; its tests are regression evidence, not new-form/browser acceptance.

Main `31d89e2e4` remains the owner Anima Parent continuation documentation update;
there is no new shared production change to port during this implementation.

## Monitor follow-up (2026-10-20)

The [monitor integration](MOSS_IMAGE_DECODER_ADAPTER_MONITOR_2026_10.md) now
exposes this job with explicit model-pair/candidate selection, async reconciliation
and related-run guards. A new form is no longer pending implementation; live
browser and training-state transfer are not established by its static tests.

## Control new-run follow-up (2026-10-20)

Selected converted Control now enters new learning through the existing pretrained
field, saves initialization provenance and continues its own checkpoint without
the seed. See [acceptance](MOSS_IMAGE_CONTROL_INITIALIZATION_2026_10.md). This does
not transfer the original optimizer/runtime state or establish LoRA/ReLoRA
initialization.
