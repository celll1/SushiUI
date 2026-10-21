# MOSS Control caption bridge

Baseline `bc64724f2`, branch `codex/moss-image`. CPU-only continuation.

## Contract

MOSS Control accepts explicit train_adapter=true to train LoRA branches on caption projection and caption refinement blocks while retaining the DiT body frozen. Null/false preserves the original frozen-caption policy. adapter_lr controls the caption branches independently; Qwen/vision retains its existing ownership and rates. Ordinary LoRA/LoHa/LoKr and floating-target DoRA use the architecture-neutral adapter subsystem. Packed caption DoRA refuses before model loading.

The versioned conditioning-adapters-v3 record carries caption and optional Qwen tensors in the same Control artifact. Split validation excludes Control body tensors from adapter installation and forbids unannounced or unrelated DiT adapter targets. Automatic generation installs those branches globally once; explicit LoRA selection of the same artifact overrides automatic selection, including disabling both components. LoRA application and normal Control strength/windows retain their existing independent semantics. Native and equipped residual/Parent-hybrid topology binds to the existing base; the Control run does not own gates or hybrid body weights.

Checkpoint continuation binds adapter algebra, target scope and frozen base/tokenizer. Optimizer-owned caption parameters participate in normal EMA, pending-gradient and Schedule-Free machinery. Weights-only initialization can freeze the carried conditioning branches; the resulting Control artifact and cache signature are self-contained and resume after removing the original initializer. Decoder-only adapter rebind validation uses the same transformer+Qwen session for v3 records.

Public create/edit/params/YAML and runner preserve the existing train_adapter/adapter_lr and adapter-algebra fields. The UI exposes the bridge for MOSS Control and retains low-rank settings even when Qwen is frozen. API defaults are unchanged; other architecture Control contracts remain unchanged.

## Verification

The new test module covers these concrete surfaces:

| Surface | CPU coverage |
|---|---|
| Learned caption and production generation | 3 topologies x caption-only/Qwen x 4 algebra settings; automatic/manual agreement, explicit disable and clean-base restoration |
| Packed ConvRot | Native/Parent-hybrid x caption-only/Qwen; frozen codes/base parameters unchanged; generation |
| Pending continuation | Native/Parent-hybrid x caption-only/Qwen; MNT2/GAS3 partial gradients, optimizer and final weights |
| Frozen initializer | Native/Parent-hybrid x caption-only/Qwen; self-contained save and pending continuation after seed removal |
| Public API and YAML | LoRA/LoHa/LoKr/floating DoRA; create/edit/params, independent bridge LR, runner and actual update |
| EMA / Schedule-Free | Parent-hybrid caption+Qwen; actual CPU updates, pending continuation, EMA and separately saved evaluation x |
| Refusal | Missing caption, wrong declaration, nonfinite values, unrelated DiT targets, changed ownership and packed caption DoRA |
| Visual composition | Caption+visual with/without language; exactly one execution owner and frozen caption parameters |

Initial tests found a too-small generation grid and the remaining API guard; both were corrected. Decoder-only rebind additionally required updating caption native-codec metadata along with the Control codec declaration. A separate numerical test compares learned bridge+Control velocity before/after rebind while keeping every tensor byte unchanged. Existing Qwen, frozen, initialization and decoder suites provide regression coverage.

Frontend source review covers bridge visibility, low-rank algebra/rank forwarding with frozen Qwen, null/false/zero LR transport, edit restoration and existing API errors/cancel paths. An AST-driven contract test evaluates the actual request and low-rank expressions. Type-check, build and browser results are separate. The receipt（非公開証跡） records 223 distinct passing CPU cases (51 new, 172 existing). The final 100-case run covers all new feature cases and the decoder suite after the visual/native-codec/target guards; separate final witnesses prove caption EMA inclusion, nonidentical Schedule-Free y/x caption weights and unchanged ConvRot codes/scales. All changed Python compiled; actual API/trainer/pipeline/model imports passed with CUDA uninitialized. Existing pytest/Pydantic/scheduler/swig warnings are retained in logs.

Frontend contracts: 64 passed. Isolated type-check exited 0 with zero diagnostics; production build exited 0. No dependency installation or server lifecycle change. Browser was not run.

## Retention

Two cleanup batches removed 5,114 owner-authorized synthetic/build payloads (4,205,269,866 logical bytes). All 9,146 final protected paths survived; 9,145 regular-file hashes matched. Registered roots retain 46,823,840 logical bytes, plus the ignored archive. Preserved 3,405 tensor-file metadata headers and 1,562 optimizer metadata records without final read errors. Eight deliberate malformed incomplete-checkpoint fixtures remain raw with hashes. Source/config/baseline snapshots, all logs/XML, build trace, headers, optimizer metadata and per-batch lifecycle records remain under ignored main local/moss-control-bridge-20261021 and registered roots. Both ledger entries are cleaned; production models and other owners' artifacts were untouched.

Physical GPU, official-weight convergence/quality, browser interaction and unlisted precision/optimizer/codec combinations remain pending.
