# MOSS frozen FP8 base and reversible adapter replay

Date: 2026-10-19. Branch: `codex/moss-image`.

## Implementation table

| Surface | Implemented behavior | Evidence / remaining boundary |
|---|---|---|
| `fp8_base_dtype` | Frozen native DiT row-scaled E4M3FN or E5M2, starting from floating or decoded INT8 ConvRot weights | Independent CPU weight/output/input-gradient oracle for FP32/BF16/FP16 source material; zero rows supported, nonfinite sources refused |
| LoRA / LoHa / LoKr | Adapter factors remain trainable; native base codes are buffers | Actual shared-trainer updates and saved-adapter generation for both FP8 types, floating native and packed parent-hybrid fixtures |
| Native scope | Quantize standard native Linear paths, including caption bridge and IO | Qwen and learned U-Net/parent/refiner/global payloads retain their established precision; this is not whole-model FP8 |
| Save / resume | Versioned source hashes, material dtype, code/scale/bias hashes and full function digest | MNT4/GAS3 partial-gradient continuation compares noise, timesteps, weights and optimizer state; missing/different dtype/source contracts refuse |
| Generation | Reconstruct and validate the frozen FP8 function from the loaded source, then install owned base executors | Actual saved LoRA/LoHa/LoKr outputs match the trained models; source mismatch refuses before mutation; adapter files contain no FP8 base weights |
| Step ranges / strength | Follow existing session activity; inactive FP8 returns the original native function | Ordinary adapter windows restore native output exactly; active native/FP8 policy conflicts refuse, identical FP8 owners share execution |
| Structural payloads | Preserve existing structural ownership/range contracts | Parent-hybrid artifacts still require strength one and no step modulation; release restores the original equipped model |
| Hooks / device moves | Preserve native module hook handles and raw FP8 codes/FP32 scales/biases across dtype/device application | Parent feature capture, prediction readout, removable hooks, raw-code equality and input gradients verified on CPU; physical GPU transfers pending |
| Ownership / failure | Register executors as modules; release independently, detach only after all branches and policies are gone | Partial installation rollback, matching owners, existing session transactions and legacy ConvRot/materialized base execution regressions |
| API / YAML / worker | Existing public nullable field reaches the real LoRA worker | Both FP8 selections execute training through temporary-SQLite API creation and YAML dispatch |
| Frontend | Schema-owned nullable select, method/decomposition gates, explicit clear and memory/acceptance explanation | Preset/edit/request preservation and TSX syntax checks; owner build/typecheck/browser pending |

## Function contract

For each output row, use `scale=max(abs(weight))/finfo(fp8).max` and store
`fp8(weight/scale)`. Zero rows use scale one. Source weights and bias are first
rounded to the declared material dtype, then canonicalized to CPU FP32. Codes,
FP32 scales and bias reconstruct the base function in the input activation dtype;
ordinary input autograd remains available. This path does not use scaled-GEMM
kernels and does not quantize activations.

The saved `moss_fp8_base` declaration binds every native target's source and
reconstructed function. Generation repeats deterministic CPU quantization and
checks the complete native target set, source and function before installation.
It must load the original compatible source precision; loading a lower-precision
source that loses required values is rejected rather than silently changing the
function. Native FP8 code buffers are not saved into adapter artifacts.

A composite can own several equivalent execution requests, but cannot apply
conflicting native/FP8 functions in one active forward. Executors are registered
modules so normal model movement reaches their buffers. The original base is
retained for inactivity and release. This can increase generation memory; no GPU
memory reduction, throughput gain or learned quality improvement is accepted.
Source hashes cover native quantized Linear functions; identity of Qwen and
structural payloads remains governed by the existing separate contracts.

Training replacement preserves the original forward/backward hook dictionaries,
including handle identity. Generation executors share the original module's hook
dictionaries, so parent-grid capture and readout remain active when the original
base's forward is bypassed. Failed registration removes a newly empty composite;
other owners' branches and execution requests prevent premature detachment.

## Verification and limits

The final CPU receipt（非公開証跡） records accepted
case counts, module/node lists, log hashes, final source hashes and static checks.
The new FP8 suites cover 41 cases, including the production sampler and receipt
application/removal. Accepted CPU runs total 354 distinct cases with no skips;
the shared awareness run explicitly deselects two incompatible CLIP cases. Actual training fixtures use tiny FP32 native
components and a CPU ConvRot implementation; direct layer oracles additionally
cover BF16/FP16 source rounding. GPU, official weights, CUDA AMP, performance,
other codecs/objectives/precisions and all cross-products remain unaccepted.

Broader coverage includes MNT continuation, shared composite/session behavior,
legacy ConvRot training/generation/boundaries and ReLoRA materialization. One
existing Anima composite-awareness fixture omitted the real trainer's `config`
attribute; its stub was supplied an empty config without changing production
Anima behavior or weakening assertions. Parent-hybrid tests obey the existing
unmodulated structural payload contract; ordinary native tests cover windows.
Saved-adapter output comparisons use atol/rtol 2e-6; FP8 code/scale preservation
and production-sampler replay/restoration use exact equality.

Two shared SD1.5/SDXL text-encoder cases were separately run and fail because
the installed Transformers CLIPTextModel exposes embeddings/encoder directly
rather than the `.text_model` hierarchy expected by those production adapters.
Both fail on the plain model before a composite is installed. This pre-existing
environment/API mismatch is not counted as a passing regression or silently
skipped, and is not repaired by changing unrelated SD adapters here. Twenty-one
other awareness cases pass. The receipt hashes the separate two-failure log.

Changed backend modules pass explicit `-m py_compile` and real imports with
CUDA initialization stubbed and checked false. Frontend static review covers
optional API typing, schema loading, controlled selection, method/decomposition
changes, explicit clear, preset/edit/request transport and existing submit/error/
cancellation paths. No server or GPU operation was started. Semantic build,
typecheck and browser acceptance remain owner work.

DoRA, mutable Full/ReLoRA/Control FP8, training block swap and non-auto ConvRot
execution are explicit remaining implementation boundaries. They are not claims
of mathematical impossibility. The option census has 406 top-level defaults and
446 rows: one conditional FP8 row, 39 shared/unexhausted rows and seven pending/
refused vision/reference rows. Conditional rows retain their stated sub-boundaries.

Main was inspected through `918447f8` (Anima target-channel IO). Its new shared
coefficient design is relevant to future MOSS VAE-swap parity, but its execution
port and automatic initialization currently support Anima only; it is not yet
ported or merged here. Existing MOSS residual/parent/hybrid/folded U-Net support
remains present. The full integration goal remains active.

Follow-up: native Control now also supports the frozen FP8 DiT base, including
floating-Qwen text DoRA, strict continuation, owned generation windows and mixed
adapter requests. See [Control audit](MOSS_IMAGE_FP8_CONTROL_2026_10.md).
The target-channel IO port and main synchronization were completed subsequently;
see [target IO audit](MOSS_IMAGE_TARGET_CHANNEL_IO_2026_10.md).
Follow-up: frozen FP8 LoRA/Control now also supports H2D-only training block
swap with resident trainable leaves; mutable FP8 swap remains refused. See
[frozen FP8 swap audit](MOSS_IMAGE_FP8_SWAP_2026_10.md).