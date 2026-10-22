# MOSS generation block compilation

Follow-up: equipped local-refiner convolution blocks now join the generation
compile scope; see the [refiner audit](MOSS_IMAGE_GENERATION_REFINER_COMPILE_2026_10.md).
Training compile scope is unchanged.

The existing `use_torch_compile` flag now selects request-scoped MOSS generation
compilation for txt2img, img2img, inpaint and outpaint. Its default stays false in
`GENERATION_DEFAULTS`. No new option was added. Capability discovery now exposes
MOSS support; unsupported architectures retain their existing boundaries.

## Execution and ownership

Only native caption-refinement and joint block forward math is compiled. The
root model, U-Net/Parent orchestration, Control traversal, Qwen text encoding,
adapter scheduling, sampler, cache decisions and residency hooks remain eager.
Adapter math inside a selected block can become part of its compiled graph.
Compilation uses default mode with automatic dynamic-shape behavior. CUDA graphs
and weight freezing are disabled even for resident requests: adapter activation
windows and streamed weight storage must remain live inputs to execution.

The implementation reuses the training block compiler's setup and forward
fallback. Each block reports configured/executed/setup-fallback/forward-fallback
and its effective options. A forward failure retries that block eagerly and
subsequent visits use eager math. Warnings use `moss_compile_fallback` and bounded
exception messages. Errors from eager execution still propagate through normal
request cleanup. There is no claim that compilation accelerates every request.

The request records whether any compiled forward returned successfully, including
when a later call falls back. It also records successful call counts and exact
restoration status. Setup success alone is not execution. Passthrough edits do
not configure blocks. Disabled requests preserve original forward dispatch.

Every temporary forward is restored before releasing offload hooks and adapters,
including cancellation and callback failure. Restoration preserves whether a
forward was originally a class method or an instance override; it does not add
`_orig_mod` namespaces or change parameter/state identities. Compiler-generated
kernel caches follow PyTorch's normal lifecycle; no global reset is performed by
production request cleanup.

## API, metadata and UI

OpenAPI documents the existing flag, block scope, mutable-weight constraints,
fallback and first-use cost. Touched Pydantic/Form defaults now read the SSOT.
All four frontend transports preserve explicit true/false and omit unspecified
values. Existing developer-mode controls and capability filtering, default
loading, loop/queue inheritance, cancellation and error paths were reviewed.
The viewer displays the requested flag and `(not applied)` for explicit false
actual application. Structured and JSON-string receipts work; malformed or
historical receipts remain unknown. No browser interaction was performed.

`moss_image_actual.torch_compile` persists in PNG JSON and gallery DB parameters.
It includes `enabled`, `applied`, `scope`, `mode`, `dynamic`, `cuda_graphs`,
`weight_freezing`, per-path `blocks` and `restored`. Training compilation recipes
and checkpoint continuation state are unchanged.

## Verification scope

The new CPU suite checks all four manager/API operations, disabled/passthrough
behavior, bad flags before codec work, eager fallback and later-request recovery,
exact forward restoration, unchanged weights and PNG/DB receipts. Tiny real CPU
AOT graphs match eager FP32/BF16 results for ragged text and spatial shapes.
Resident versus streamed CPU transfer simulation covers native, Parent-hybrid
and packed ConvRot models with LoRA and Control switching at local step windows.
Selected native and Parent-hybrid streamed compositions also use actual AOT
graphs; simulated transfer does not establish physical CUDA execution.

An opt-in test additionally drives the actual CPU Inductor backend under the
already installed MSVC x64 environment. CUDA availability/count are stubbed
false/zero and device property requests refuse. It requires generated kernels,
executed block receipts, eager output agreement and exact method restoration.
The final regression reports **495 passed / 1 skipped**; the skipped opt-in case
passes separately under MSVC (**1 passed**, 13 unique graphs / 51 generated
kernels). These final runs cover 496 distinct successful tests, including 41
new generation-compile cases. The initial implementation run had 25 passes and
13 failures; the corrected focused run had 40 passes before the opt-in case was
added. Source compilation and real API/trainer imports pass with CUDA untouched.
Frontend contracts report **27 passed**; isolated type-check and production build
both exit **0**. The training census remains **410** top-level / **450** entries,
byte-identical to the checked-in receipt. Logs/XML and exact final source hashes
are recorded in the linked receipt. This is scoped acceptance, not a claim that
the entire repository test suite passes.

The first run exposed a test-fixture mismatch (four-block SLG index used with a
two-block model) and a second capability restriction that still classified all
DiTs as unsupported. The fixture now uses its actual depth; the capability rule
exempts MOSS. Numeric tolerances were not relaxed for those failures.

GPU compilation, official-weight speed/memory/quality, alternative kernel
cross-products and live-browser acceptance remain pending. CPU compilation does
not prove CUDA code generation. The training-option census remains byte-identical.
See hashed evidence（非公開証跡）.
