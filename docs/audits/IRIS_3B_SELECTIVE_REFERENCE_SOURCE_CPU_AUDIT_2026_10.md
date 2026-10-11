# Iris selective native reference source CPU audit (2026-10-11)

Native generation promotion now reuses the loaded language decoder while loading
only the source Vision component. This supersedes the earlier full-Qwen-parent
reconstruction and duplicate dense-decoder temporary allocation.

## Ownership and source loading

IrisReferenceTextEncoder.from_native validates a frozen eval native decoder,
local context/config and processor/tokenizer geometry. A Qwen parent is built
on meta, then its language module is replaced by the existing decoder and its
Vision by a private CPU module. No language parameter is materialized by the
parent constructor. Learned weights, runtime FP8 modules, parameter identity,
decoder artifact identity and native template/tokenizer state are retained.
The owner component/config/tokenizer dictionary changes only after success.

Safetensors single/index sources read only model.visual (or visual) tensors.
Only shards containing declared Vision keys are opened; an already loaded decoder
continues to work without language-only source shards. Index paths stay inside
the local source root. Vision namespace/key/shape/dtype/finiteness and target
cast overflow are validated, with cancellation between keys. The loaded module
owns copied tensors rather than file-mapped storage.

PyTorch single/index zip sources use CPU weights_only mmap reads. Old non-zip
PyTorch checkpoints retain a weights_only fallback for compatibility; that
fallback reads whole source storage and does not have the Safetensors selective
I/O/peak-memory guarantee. Vision module construction and dtype casting still
require temporary Vision-sized buffers; this is not zero-overhead promotion.
Official 4B source RSS/time and GPU acceptance remain pending.

CPU RNG is restored around meta/CPU constructors. Nonpersistent rotary buffers
retain their constructor precision, matching HF from_pretrained; casting all
buffers to FP16/BF16 was numerically incompatible and is now avoided. The shared
full-reference constructor uses the same processor validation with unchanged
weight-loading and training ownership.

## Evidence

iris_3b_reference_source_test checks five actual local source layouts: single and
sharded Safetensors, single/index PyTorch zip, and old PyTorch serialization.
A full Qwen from_pretrained call is forbidden; the actual text-model constructor
is asserted meta-only; Safetensors get_tensor is instrumented to forbid every
non-Vision read. Missing language-only shards remain unused. Actual Vision
weights and image-prefix DeepStack conditioning match the ordinary full loader,
plain-text embeddings match the original native encoder, parameters retain
identity, and no meta tensors/buffers survive. CPU RNG stays exact.

Malformed/missing/extra/nonfinite/shape Vision members, context/decoder config,
processor mismatch and escaping shard names refuse without live owner/decoder
mutation. FP16 and BF16 tests compare Vision weights, nonpersistent buffers and
actual conditioning exactly against the full loader. The earlier API promotion
cancellation test now interrupts after actual selective Vision loading and still
proves no owner publication. Runtime FP8 reuse and all four public image API
operations remain covered by the generation API suite.

Initial source/encoder/generation/override run:61 passed in23.12 seconds.
Expanded precision/artifact/Full-Vision run exposed two rotary-buffer dtype
failures, with118 passing. After the production precision fix,120 cases passed
in51.02 seconds. Compilation and real API/changed-module imports passed with
CUDA uninitialized. One existing anyio rewrite warning was emitted.

## Boundaries

No API default/schema/frontend behavior changed in this update. Existing ordered
reference UI and File snapshot paths remain; owner build/type-check/browser
acceptance is still open. Official GPU quality/precision/memory and reference
compositions with adapter/Control/style/U-net/acceleration remain unverified.
Other-method reference/Vision training and complete content/window continuation
receipts remain unfinished. The full Iris parity goal is still active.
