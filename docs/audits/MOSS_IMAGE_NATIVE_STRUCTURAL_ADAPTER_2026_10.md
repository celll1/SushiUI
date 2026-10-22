# MOSS native-base structural adapters on CPU

2026-10-20, `codex/moss-image`, after `e77170b97`.

## Delivered evidence

A native MOSS base can be used with `dit_rewiring_mode=configure` and a native-grid
gated or hybrid U-Net specification, learn joint DiT/caption/Qwen adapters, then
seed a new run keeping inherited Qwen factors fixed. The resulting self-contained
adapter can install its gates/hybrid module payload onto the same native base
for generation. Equipped Full weights are not required for these two layouts.
Parent-token adapters retain their equipped-base requirement.

This milestone adds verification and option assessments. The selected paths did
not require runtime, metadata, API, defaults or frontend source changes. It does
not broaden the CPU alignment policy: native source storage remains unchanged,
while structural adapter factors use the alignment shipped by `e77170b97`.

## Matrix

| Cases | Coverage | Count |
|---|---|---:|
| FP32 execution | Native gated/hybrid LoRA; sync CPU storage, partition/frozen stream, actual AOT-eager; floating and packed DiT/Qwen | 6 |
| Adapter algebra and precision | Two layouts, FP32/BF16 base/training, FP32 factors; LoRA/LoHa/LoKr and floating-base DoRA, packed DiT/Qwen without DoRA | 28 |
| BF16 factors | Hybrid floating/packed sources, BF16 base/training and factors, all applicable algebras | 7 |
| Refusal and rollback | Both layouts: missing structural payload, bad shape, non-unit strength, duplicate structural owners, late installation failure, late cancellation, missing Qwen component | 14 |
| Public configuration | ASGI create/edit/YAML to actual CPU learning/generation: gated floating FP32 DoRA; hybrid packed BF16 LoKr with BF16 factors | 2 |

All 35 algebra/precision cases learn from a normal joint seed with Qwen fixed,
update body/structural state, save pending MNT2/GAS3 state with AdamW/EMA, delete
the initializer and continue independently. They compare model, optimizer and
EMA tensors/cadence and conditioner cache identity. The six execution cases also
compare with the same partition recipe in resident eager execution and exercise
actual compiled blocks when requested. CPU transfer substitutions implement
logical frozen H2D streaming; pinned/CUDA hardware behavior is not measured.

Algebra/precision generation tests load the saved adapter on a bare native base,
compare conditioning and predictions with the trainer, then release it. They
require original tensor values, storage pointers and bare-base output to return
exactly, and no structural module/spec to remain. BF16 generation/continuation
uses exact comparisons; FP32 uses the existing 2e-5 generation and 2e-6 resumed
state tolerances. Fixed Qwen and cleanup comparisons are exact.

Failure tests check exact state/key/pointer/output restoration, then load a valid
artifact using the same session to verify recovery. The late failure/cancellation
is injected after actual topology installation; it tests cleanup and does not
claim a live user interruption or browser observation.

## Verification

Final CPU suite: **88 passed, 0 failed, 0 skipped** (57 new and 31 existing).
Frontend contracts: **200 passed**; type-check and production build both exited 0.
JUnit counts, command lines, file hashes and separate frontend results are
recorded in data（非公開証跡）.
Changed Python files receive py_compile and real API/trainer imports under the
CUDA initialization guard; CUDA remains uninitialized throughout. Existing
pytest/Pydantic warnings are retained. The initial public tests overrode sequence
length 12 in a helper that explicitly tests 512-to-128 editing; removing that
fixture override resolved both assertions without changing runtime behavior.

UI source review: existing native-grid structure configuration, initializer,
text ownership, factor precision and execution options retain their request,
edit and preset paths. No frontend default/state/cancellation/error-handling code
changed. Public API transport is checked separately from frontend static tests,
standalone type-check and isolated production build. Public learning consumes
the created YAML recipe; editing and params readback are asserted separately.
No live browser or official-weight image-quality check is claimed; no server
lifecycle action occurred.
Main remains `31d89e2e4` (Anima Parent continuation documentation); no newer
shared production U-Net port was identified.

## Remaining acceptance

This matrix uses tiny CPU fixtures, AdamW, cached fixed Qwen and the listed
precision/layout/algebra/execution combinations. Adafactor, other cache modes,
FP16/AMP, other combined products and official-weight CUDA quality/performance
remain unverified here. BF16 resident algebra acceptance does not establish
BF16 streaming/compilation. Parent remains an equipped-source workflow. Frozen
Qwen ReLoRA acceptance remains the earlier equipped-source FP32 contract; this
milestone does not enable native configure ReLoRA hybrid or BF16 ReLoRA.
