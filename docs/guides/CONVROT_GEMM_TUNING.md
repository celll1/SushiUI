# Shared ConvRot INT8 GEMM tuning

[Assessment and plan](../decisions/CONVROT_AUTOTUNE_2475_PLAN.md). Source technique: [sd-scripts PR2475](https://github.com/kohya-ss/sd-scripts/pull/2475), fixed head `301deb10b37f53cd1dd5c2afca68c0ec04f43859`.

## Execution and maintenance ownership

| Component | Ownership | Reason / preserved boundary |
|---|---|---|
| `core/models/common/convrot_gemm.py` | Shared | One operation dispatches the existing ConvRot callers. It preserves Comfy-Kitchen's selected backend, argument values and native CUDA/eager implementation. No global priority change or package edit. |
| Expanded Triton tuning | Shared, lazy, independently cached | The installed JIT bodies are reused with ten launch candidates from PR2475, rather than forking the mathematical kernels or mutating dependency tuners. Scalar and row-wise scale kernels have separate owned tuners. |
| Dependency compatibility | Shared | Validated private ABI: comfy-kitchen0.2.28, six known source configs, `(m,n,k)` key, JIT function handles. Mismatch warns once and keeps the original selected implementation before execution. Retest before extending this ABI guard to a package update. |
| Launch/index safety | Shared | The reused JIT uses int32 offsets. Empty/unsafe matrix geometry is refused before launch; native CUDA selection is unaffected. Own launch lock protects mutable autotuner arguments and `finally` clears operand references even on a failure. Runtime device faults propagate. |
| `ConvRotInt8Linear.forward` and adapter-base forward | Shared call sites | Both use the common boundary. Existing grad/dequant/frozen-mode selection and the BF16 adapter-base contract stay with the Linear and architecture policy. |
| Transient / cached / prefetch frozen autograd | Shared call sites, existing backward ownership | Only their INT8 forward calls change dispatcher. Floating grad-input equations, nonpersistent BF16 caches, stream/ring and block-swap rules remain unchanged. |
| Request QKV fusion | Shared call site, individual admission | Uses the same dispatcher after its existing plain/frozen/BF16/projection-identity admission. No broader QKV composition support. |
| Loader / LoRA / Control / full-refiner policies | Architecture-specific | MOSS, Ming, Qwen2.1, H3/SenseNova and other participating loaders have different frozen-base and artifact contracts. Merely using the shared GEMM does not grant a new training mode, cached-swap combination or trainable INT8 base. |
| Export, markers, embeddings, other quantization formats | Existing individual/common paths | The GEMM search change does not alter checkpoints, activation quantization, inverse rotation, adapter base-function declarations or embedding lookup. Export's direct Comfy-Kitchen oracle is intentionally unchanged. W4A8/NVFP4/plain runtime INT8 are not redirected. |

The installed registry normally prefers native CUDA (CUTLASS/cuBLAS and its own activation quantizer), ahead of Triton. A native call therefore gets no additional Triton tuning and must retain the same numerical output. Eager calls dispatch directly, matching Comfy-Kitchen's public facade; only compile uses the custom op and fake-shape contract. The initial physical probe exposed the extra cost of wrapping all eager calls in an opaque op, so that version is not the adoption candidate. Inference and already admitted frozen-base training share this boundary; ordinary dequant-forward training and its dense backward are not accelerated by adding INT8 candidates.

Existing common ConvRot loads include MOSS, Ming, Qwen2.1, MiniMax-H3, SenseNova, Iris, MiniMax Music3 and YuE2 components where their loaders install this class. Their capability/training matrices remain authoritative. Ordinary Anima/SD runtime INT8 is a different path; the GPU probe's Anima-sized matrices are dimension coverage, not a claim that these architectures acquired ConvRot support.

## CPU and physical GPU acceptance

Initial broad CPU acceptance:372 pass;53 CUDA-only tests skipped. After the GPU-motivated eager-dispatch adjustment,178 focused CPU cases pass with53 skipped. Four changed backend files compile and real-import with CUDA uninitialized. Tests cover selected native/Triton dispatch, independent tuning state, compatibility fallback, eager versus compile boundaries, fake/compile shape, scalar/row scales, bias, FP32/FP16/BF16, noncontiguous inputs, int32 admission, failure cleanup, actual inference/adapter/QKV call sites, all three frozen autograd nodes and adapter/input gradients. The initial broad suite additionally covers MOSS generation/LoRA/Control/Full, Ming, H3, SenseNova and Iris. Those CPU delegation paths were not changed by the eager CUDA adjustment. CPU substituted kernels establish plumbing only. No API/frontend change is involved.

The initial local CPU driver selected CUDA-marked tests under import stubs; its failed history is retained. The corrected driver explicitly disables CUDA availability and the final372-pass run is the CPU acceptance. It is not physical CUDA evidence.

Physical Ada launch/output/gradient/update/compile/release acceptance is recorded in [the GPU audit](../audits/CONVROT_AUTOTUNE_2475_2026_10_24.md). Original-setting run185 recovery with actual finite updates and named optimizer restoration is recorded in the same audit. Native eager uses a flat facade-style dispatcher; compile alone uses the opaque operator. `tools/probe_convrot_autotune.py --describe` lists the bounded GPU matrix without initializing CUDA. The driver refuses to run while production training is active. Its first-invocation timings are observed per shape/arm; previously compiled code may be reused, so they are not an isolated process-cold comparison.
