# MOSS fixed Qwen factors through ReLoRA cycles

2026-10-20, `codex/moss-image`, after `462f76760`.

## Delivered behavior

`moss_adapter_initialization_path` and `train_text_encoder=false` can initialize
a new MOSS ReLoRA run with inherited Qwen factors frozen. DiT/caption ownership,
codec, algebra, exported body rank/alpha and original base/tokenizer contracts
remain strict. No API/default parameter was added.

Fixed Qwen branches stay in the self-contained paths-v2 adapter, but are excluded
from dense merges, reinitialization, cumulative body factors and optimizer/reset
targets. Their complete encoder state stays unchanged. Frozen packed Qwen needs
no dense merge support. Existing materialized sources retain their exact declared
floating execution targets and explicit materialization opt-in.

Body rank grows across merges; fixed Qwen keeps its original rank and alpha.
`moss_text_rank` and `moss_text_alpha` declare those independent values. The fixed
payload digest substitutes this text rank/alpha for cumulative body rank/alpha,
so text cache identity stays unchanged through merges. Legacy frozen ordinary
LoRA files without independent fields continue to use their global rank/alpha.
The fields must be paired, finite and consistent with frozen ownership.

Merged-base companions contain only mutable Linear base/factor state. Their
recipe additionally binds the frozen conditioner payload and execution contract.
Restoration checks companion identity/targets, body factors, fixed Qwen factors,
alpha, shapes/dtypes and structural payloads before tensor commit. Normal resume
still requires matching frozen/trainable text ownership and runtime settings.

A cumulative artifact can seed a new LoRA or ReLoRA run at its exported body rank
while keeping its smaller original Qwen rank. A new initializer may also re-enable
ordinary Qwen LoRA training at the larger body rank: existing factors are copied,
alpha scaling is preserved, and extra factor capacity begins with zero output.
This does not migrate the original optimizer or ReLoRA merge history.

## Public flow

Use the existing MOSS adapter initializer input and matching exported body rank,
alpha and scope. Disable text encoder training to inherit Qwen frozen; enable it
only for a new run intended to update Qwen again. Normal continuation uses its
own checkpoint, optimizer/runtime sidecars and required merged-base companion;
it does not read the deleted original initializer.

OpenAPI and the existing method-gated frontend input explain fixed Qwen behavior
for both LoRA and ReLoRA. UI source review found no new state, cancellation or
error-handling path: defaults, edit/preset persistence and submit behavior remain
in their existing implementations.

## Evidence

Final CPU acceptance: **737 distinct cases passed, 0 unresolved failures, 0 skipped**, including
35 new cases and 702 existing cases. Frontend static tests: **200 passed**;
isolated type-check and production build both exited 0. OpenAPI parsed and the
census remains 409 defaults / 449 rows.

CPU test results, commands, JUnit/log paths, source review and separate frontend
static/type/build results are recorded in
data（非公開証跡）.
All changed Python files receive py_compile and guarded real API/trainer imports;
the runner asserts CUDA remains uninitialized before and after tests.

The new suite checks multiple merges, unchanged Qwen tensors and cache identity,
independent exported text rank/alpha, generation parity and release, fresh
cumulative initializers, text re-enabling, AdamW/Adafactor optimizer/EMA and
MNT2/GAS3 pending continuation, packed Qwen, materialized joint/Parent sources,
public ASGI create/edit/YAML followed by learning, and corrupted payload/rank/
alpha/companion/ownership/runtime refusals. Existing ordinary fixed-text, Qwen
training, materialization and structural ReLoRA suites are regressed separately.
Existing scheduler/Pydantic/pytest warnings are retained.

The extended existing-ReLoRA batch initially reported one stale capability-test
failure: it still expected Control BlockSkip refusal after Control depth support
had shipped. Capability and runtime source were unchanged. The expectation now
matches the current contract and additionally exercises real Control preload;
the complete affected BlockSkip suite and independent Control-depth forward/
gradient/public-API suite were rerun. Raw initial results and their resolution
are retained in the data file; final case counts use the latest result per case.

The expanded frozen metadata changed safetensors offsets and exposed a CPU BLAS
alignment difference: identical LoRA factors, input and scale produced a
5.09e-11 projection-delta difference, amplified to 1.375e-6 Qwen feature error.
Fixed Qwen generation now aligns only its branch factors using the existing
CPU-storage helper, matching training; shared base storage and mutable/body
branches remain untouched. The existing 1e-6 feature tolerance was retained.
Four direct tests deliberately misalign factor/base storage and verify exact
factor values, fixed-text-only alignment, unchanged base pointers and a
bit-exact independent Linear oracle.

## Remaining acceptance

This is CPU FP32 acceptance. Physical GPU, official-weight quality/performance
and unlisted compile/offload cross-products remain unverified. ReLoRA retains its
existing FP32 base/LoRA and mixed_precision=false contract. ReLoRA still uses the shared ordinary-LoRA algebra boundary; this
change does not introduce dense merges for LoHa/LoKr/DoRA. Main and serving
backend/frontend processes remain untouched.
