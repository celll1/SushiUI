# Public Iris reference LoRA CPU audit — 2026-10-11

This supersedes the public reference-LoRA refusal recorded in earlier Full,
reference-adapter artifact and generation-budget audits. Dense Qwen Vision
updates remain Full-only. No official-weight GPU or owner UI acceptance is
claimed by this audit.

## Implementation table

| Surface | Implemented behavior | Evidence / boundary |
|---|---|---|
| Public admission | Iris LoRA with `use_reference_images=true`; transformer-only, decoder-only or mixed scope; ordered preview prefix paths and token budget | Strict request → real LoRA YAML generator → runner preparation; no component-admission bypass |
| Capability schema | Reference feature available for Full/LoRA; LoRA pins dense Vision training off using the central default | Public capability helper and backend rejection of dense Vision LoRA |
| Shared training | Real LoRATrainer, tiny native Iris + local Qwen/DeepStack; all six algorithm/decomposition pairs, MNT2/GAS2 and CFG dropout | Both selected branches update; Vision remains frozen/eval with unchanged weights; requested CPU prefetch executes live encoding |
| Preview | Ordered positive image prefixes, native negative conditioning; scheduled PNGs; decoder train/checkpoint mode restoration | Actual shared sample path; Full and LoRA HTTP create/edit/live inputs copied into run-owned assets and used by real preview |
| Artifact | Strict frozen Vision recipe, precision and content identity in reference-adapter metadata | Existing adapter artifact validation, not bundled Vision weights |
| Latest continuation | Branch parameters, EMA shadows/counter, optimizer moments and RNG | Uninterrupted four updates versus two updates + latest continuation for all six pairs; tensor tolerance 2e-5/1e-6, RNG exact |
| Semantic continuation | Existing Full receipt unchanged; enabled LoRA additionally records adapter contract and selected trainable layout | Missing receipt, method, budget, Vision digest and layout mutations refuse before RNG/optimizer restoration |
| Frontend | LoRA reference panel and ordered preview widget enabled; dense Vision controls disabled outside Full; stale dense flag cleared on ordinary method switch | Static review and TSX syntax parsing only; restoration/preservation guards retained |
| Documentation/license | Code and weights Apache-2.0; Qwen remains separately licensed | Official LICENSE and model card reconfirmed 2026-10-11 |

## Verification

`iris_reference_lora_verified.tmp.log`: 110 passed, three warnings, 81.46 seconds.
Includes shared reference LoRA, public request/YAML, reference semantic resume,
HTTP sample transport, reference-adapter artifacts and Full Vision regression.
Backend changed files compile and import with explicit CUDA-init stubs; CUDA
remains uninitialized. A separate compatibility pass follows the final
method-scoped capability change: `iris_reference_lora_compatibility_verified.tmp.log`,
74 passed, one warning, 52.61 seconds. It includes public scope/capability,
existing Full semantic resume, reference-adapter generation budgets and native
text LoRA regression. CUDA remains uninitialized. The first compatibility pass
had one existing Full error-message mismatch; preserving the Full-specific label
resolved it. OpenAPI YAML and the 386-entry census JSON parse successfully;
`git diff --check` and TSX syntax parsing pass.

Frontend static review covered existing API field types, central defaults,
Full/LoRA serialization, method transitions, restoration guards, upload-token
tracking, save waiting, ordered removal/thumbnail and live server errors. No
frontend build/type-check or browser acceptance was run: these are owner gates.
The HTTP tests use ASGI transport and the existing process-manager state stub;
they do not launch a training subprocess or prove live TCP/process scheduling.

## Remaining scope

Official weights/GPU precision, memory/performance and composition acceptance;
owner UI/build/type-check; real subprocess lifecycle; complete dataset/content/
window receipts; reference ReLoRA/Control methods; external Vision paths and
Vision gradient routing remain pending. This receipt accepts a bounded CPU
subset, not every training-option value or combination. Option census status
counts are unchanged because references were already CPU-partially verified.

## License sources

- [Official code LICENSE](https://github.com/speridlabs/iris-3b/blob/main/LICENSE): Apache License, Version 2.0.
- [Official weight model card](https://huggingface.co/speridlabs/iris-3b#license): `apache-2.0`, including the model card's separate Qwen Apache-2.0 declaration.
