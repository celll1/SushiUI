# MOSS native Control on a frozen FP8 DiT

Updated 2026-10-19 on `codex/moss-image`.

| Surface | Implemented | Evidence / limits |
|---|---|---|
| Training base | Native DiT row-scaled E4M3FN/E5M2 from floating or decoded ConvRot sources | Control remains FP32; Qwen and learned structural payloads retain existing precision |
| Text adapters | Optional Qwen LoRA/LoHa/LoKr and floating-Qwen DoRA | Public API/YAML/actual worker accepts Control text DoRA without allowing DiT DoRA |
| Artifacts / continuation | FP8 source/function declaration saved in Control metadata; exact continuation validates it before loading tensors | Disabled/missing/changed dtype or source refuses; no FP8 DiT weights are copied into the artifact |
| Generation windows | Owned base executors follow nonzero overall strength and start/end position | Outside every active FP8 owner, the original native function is restored exactly |
| Multiple owners | Identical FP8 owners share executors; disjoint distinct policies switch with windows | Overlapping distinct FP8 or native/FP8 policies refuse instead of silently changing the trained base |
| Restoration | Request cleanup removes only owned policies, preserving other adapter owners | Success, cancellation, registration failure and shared-Control contexts closed out of order are covered |
| Metadata | Per-Control FP8 dtype/material/function hash and sampler base receipts survive PNG save | Existing parameters, defaults and replay paths remain shared |
| Equipped models | Packed parent-hybrid U-Net pending continuation and calibrated codec/global-summary hybrid continuation | Tiny CPU fixtures; official-weight GPU quality, memory and throughput remain unaccepted |

The function hash covers quantized native Linear functions, not the whole model.
Existing structural, codec and global-summary identity contracts still apply.
FP8 arithmetic currently decodes row-scaled weights for the Linear operation;
this acceptance does not establish a fused FP8 GPU kernel or a performance gain.
Generation retains the original native base to support reversible switching.

Control block weights, global-summary residual strength and spatial gates do not
change its base contract. Overall strength zero or an inactive step window does.
Embedded Control text adapters retain the existing global activation policy;
when one carries the same FP8 declaration it can independently keep the FP8 base
active outside the Control residual window.

A warm start retains the newly selected run's base policy. Exact continuation
requires the saved one. Header validation occurs before Control tensor loading,
and invalid module declarations cannot replace a valid artifact on save.

`backend/tests/moss_image_fp8_control_test.py` covers 29 cases, including actual
MNT4/GAS3 pending continuation, saved-artifact output comparisons, public
API/YAML/worker transport, production generation and PNG save, cancellation,
multiple policies, codec/global-summary continuation and negative resume tests.
Outputs of directly equivalent functions are bit-exact; trained-artifact output
comparisons use 2e-6, and the inherited codec/global-summary comparison uses its
existing 4e-4 absolute / 1e-3 relative tolerance. FP8 raw codes are compared as
bytes because the CPU does not implement every float8 comparison operator.

Frontend source review covers optional API typing, SSOT default loading,
controlled selection and explicit clearing, text-only DoRA availability,
method changes, preset/edit/request transport and existing errors/cancellation.
Semantic type checking, production build and browser acceptance remain owner
work. No server lifecycle or GPU operation was performed.

Full/ReLoRA frozen-FP8 conversion, DiT DoRA, training block swap and non-auto
ConvRot execution remain explicit implementation boundaries. Additional option
cross-products and official-weight GPU acceptance remain pending. The full
integration goal remains active.
Changed backend files passed explicit `py_compile` and eight production-module
imports with CUDA initialization stubbed; `torch.cuda.is_initialized()` remained
false. Frontend contract tests passed 78 cases, and the changed TSX file passed
syntax transpilation. These checks do not replace owner semantic typecheck/build.
The option census remains 407 top-level defaults / 447 rows, including 39
shared/unexhausted and seven pending/refused vision/reference rows; the FP8 row
now records the Control extension rather than declaring it unsupported.

Main was inspected through `73eee65b`: the additional change since the previously
merged `47ab26d1` is an Anima scratch-overfit experiment report and documentation
index. It adds no runtime U-Net changes. Its bounded capacity/optimization
findings are not treated as proof of MOSS quality or target-codec equivalence.
Final acceptance: 29 focused FP8 Control cases plus 324 existing regression
cases passed (353 distinct pytest nodes); no skipped cases. Regression includes
ordinary FP8 adapters, production generation, native Control training/text/frozen
inheritance/outpaint, codec partition/global summaries and shared Composite
lifecycle. The source/log hashes, case list and CUDA-free compile/import receipt
are in machine-readable evidence（非公開証跡）.
Follow-up: frozen FP8 LoRA/Control now also supports H2D-only training block
swap with resident trainable leaves; mutable FP8 swap remains refused. See
[frozen FP8 swap audit](MOSS_IMAGE_FP8_SWAP_2026_10.md).