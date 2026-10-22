# MOSS frozen inherited Qwen for ordinary LoRA

2026-10-20, `codex/moss-image`, after `1ab643e1b`.

The historical ReLoRA refusal below is superseded by the
[ReLoRA follow-up](MOSS_IMAGE_RELORA_FROZEN_TEXT_2026_10.md).
The BF16 ordinary-LoRA acceptance boundary is extended by the
[BF16 follow-up](MOSS_IMAGE_FROZEN_TEXT_BF16_2026_10.md).

## Delivered behavior

A new MOSS LoRA run can use `moss_adapter_initialization_path` with
`train_text_encoder=false` to inherit existing Qwen adapter factors frozen.
DiT/caption ownership, algebra/options, exported rank/alpha, codec, original
base/tokenizer and structural contracts must still match. Optimizer, EMA,
scheduler, dataset/RNG position and REPA begin fresh, as in existing initialization.
The original initializer is unchanged and is not needed for normal continuation.

Qwen branches remain inside the ordinary strict adapter checkpoint key set.
Their parameters are frozen and excluded from optimizer groups. This preserves
one self-contained artifact for generation, initialization and continuation.
`moss_text_update=frozen` and `moss_text_payload_sha256` declare fixed ownership
and hash tensor names, shapes, dtypes, bytes and adapter algebra/rank/alpha/layout.
Legacy paths-v2 files without these fields retain trainable-text semantics.
Malformed modes, missing/mismatched digests and nonfinite frozen tensors refuse.

The runtime conditioner recipe additionally binds the original base/tokenizer,
DiT/caption scope, sequence length, weight/training/LoRA precision and mixed
precision. Identical Qwen payloads can reuse text caches after body updates;
changed payloads cannot. This recipe participates in existing strict continuation.
Normal resume and direct live checkpoint loads cannot change text update ownership.
A new initialization can freeze a trainable source or re-enable a frozen source.

Materialized ConvRot ReLoRA exports can initialize ordinary FP32 LoRA with Qwen
frozen, retaining existing explicit materialization opt-in and execution targets.
This does not import merge history or optimizer state. Decoder-only adapter rebind
retains the frozen tensor digest while replacing its source/codec identities; the
new run derives its own conditioner signature.

## Usage

1. Select the original compatible MOSS base and ordinary `lora` training.
2. Set `moss_adapter_initialization_path` to the source adapter and match its
   exported rank, alpha, algebra and DiT/caption scope.
3. Disable text encoder training. Existing Qwen factors are inherited frozen.
4. Continue from this new run normally; its checkpoint includes Qwen factors.

No new API/default parameter was introduced. Existing REST create/edit/YAML input,
frontend setting persistence and the method-gated input remain in use. OpenAPI
and the input help explain the expanded initializer semantics.

## Verification

Final CPU regression: **218 passed, 0 failed, 0 skipped**, including 41 new
cases and 177 existing cases. Static UI tests: **200 passed**. Isolated frontend
type-check and production build both exited 0. OpenAPI parsed successfully; the
census remains 409 defaults / 449 rows. Existing Adafactor/Pydantic and pytest
plugin warnings were retained. Detailed results are recorded in
data（非公開証跡）. CUDA initialization is guarded
and asserted false before and after the test suite. Changed Python files receive
`py_compile` and real API/trainer-stack imports.

The new suite covers all four text encoding modes and LoRA/LoHa/LoKr/floating
DoRA, unchanged Qwen state with body updates, optimizer exclusion, self-contained
generation and release, initializer-independent AdamW/Adafactor optimizer/EMA
continuation including MNT2/GAS3, packed Qwen, materialized joint ReLoRA sources
with and without Parent, decoder-rebound artifacts, disk-cache reuse/invalidation,
changed runtime and corrupted payload refusal, ownership transitions and public
ASGI create/edit/YAML followed by actual CPU learning.

UI source review: the existing field remains MOSS LoRA/ReLoRA gated, uses the
central default and preserves its existing change/edit/submit/error paths. Only
its help text changed. Static UI tests, type-check and isolated production build
are recorded separately in the data file. Live browser behavior was not tested.

## Remaining boundaries

Frozen Qwen inheritance into a new ReLoRA run is refused: cumulative export and
merge/reset ownership must be extended before that path is supported. Existing
trainable-Qwen ReLoRA remains available. TE-only sources cannot add randomly
initialized DiT/caption scope. BF16/FP16, mixed precision, physical GPU execution,
offload/compile combinations and official-weight quality are not accepted by this
CPU milestone. Workers and servers were not started, stopped or restarted.

Main remains `31d89e2e4`; no newer production U-Net port was identified this turn.
