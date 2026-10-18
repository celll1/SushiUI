# MOSS block compilation

This audit records its original milestone. [The adapter follow-up](MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md) admits resident LoRA/ReLoRA/Control compilation; the earlier ownership/refusal table and receipt remain historical evidence.

The existing `torch_compile` and `torch_compile_dynamic` controls now configure MOSS resident Full training. Defaults remain `off` and null, read from `param_defaults.py`. No fields were added. OpenAPI now includes the existing UI's `max-autotune` mode; the UI also exposes the documented `max-autotune-no-cudagraphs` mode and uses the schema-owned default.

| Surface | Implementation | Verification boundary |
|---|---|---|
| Compilation unit | Native caption-refinement and joint block forwards, replaced in place | Root module identity, parameter identity and state keys retained; no `_orig_mod` prefix |
| Outer execution | U-Net/parent/partition/summary/REPA/checkpoint orchestration stays eager | Full-canvas and selected tiled structural CPU oracles |
| Modes | off/default/reduce-overhead/max-autotune/max-autotune-no-cudagraphs; dynamic null/false/true | Policy/transport for all; actual CPU AOT execution uses default |
| Ownership | Full only; Qwen continues eager language training | DiT/caption/Qwen updates, EMA and pending accumulation continuation |
| Incompatible requests | Adapter methods, Block Swap and invalid mode/dynamic types refuse | Request/direct-preflight/runtime policy |
| Forward fallback | Setup or execution compiler failure restores that block's eager forward | Failure injection; checkpoint `_StopRecomputationError` must propagate without fallback |
| Backward failure | Propagate compiler/AOT backward errors | Explicit failure test; no false successful update |
| Save / resume | Mode, dynamic policy, scope and failure policy in runtime recipe; compiled callables excluded from tensors; live policy changes require model reload | Plain artifact reload, optimizer/EMA/pending gradients and recipe mismatch refusal |
| UI / API | Existing create/edit/YAML and preset/pass-through; non-Full MOSS retains Off to clear stale values | Node/ASGI/static review; owner semantic build/typecheck pending |

A first real AOT test exposed checkpoint early-stop being caught as a compiler exception. The MOSS block wrapper now rethrows this control-flow exception, preserving non-reentrant checkpoint recomputation. The shared generic transformer compiler is unchanged.

CPU tests use actual `torch.compile`/Dynamo/AOTAutograd with the `aot_eager` backend and count captured graphs. They do not replace compiled forward/backward with identity functions. These AOT suites prove compilation and lifecycle contracts. A separate opt-in test below also executes physical CPU Inductor kernels. CUDA Graphs, autotuning, launch ordering, peak VRAM, steady-state speed and image quality remain unverified. No GPU execution or CUDA context was used.

Forward fallback is permanent per failed block. Other blocks continue with their own configured callable. Report entries distinguish configured, executed, setup-fallback and forward-fallback; `executed` means the callable returned, and does not prove an Inductor kernel was produced. A backend may itself select eager subgraphs. Local-refiner composition was refused at this milestone; [the follow-up](MOSS_IMAGE_COMPILE_REFINER_2026_10.md) adds all-mode CPU acceptance with eager refiner/outer orchestration. No blanket cross-product or CUDA acceptance is claimed.

## Verification

Accepted CPU suites: **54** unit/shared-trainer regressions (30 compile cases and 24 existing trainer cases), **10** actual Full/Qwen/EMA/continuation/API cases, **6** U-Net/parent/hybrid partition/summary/REPA all-gradient cases and **4** BF16 cases: **74 passed**, plus **1 opt-in physical CPU Inductor case**, for **75 passed** without CUDA initialization. Frontend Node contracts: **50 passed**, including TSX syntax transpilation. Changed Python passed `-m py_compile` and real imports. **58 SSOT/API/OpenAPI defaults** agree, and all **12** mode/dynamic combinations pass official packed-SFT header/schema preflight without loading weights. Owner semantic frontend build/typecheck and live UI acceptance remain pending.

The census retains 406 top-level defaults / 446 rows. Two compile controls become `conditional_compile`; `pending_or_refused` decreases from 11 to 9, while `shared_unexhausted` remains 89. This is not complete model parity.

Machine-readable source/log hashes and precise suite summaries are in the CPU receipt（非公開証跡）. Exploratory failures and repeated executions are excluded from accepted totals.

FP32 independent output/input/all-parameter gradient comparisons use 1e-6 absolute/relative bounds. End-to-end eager vs AOT Adam updates use 1e-5 absolute/2e-6 relative bounds after an exploratory run measured a maximum 8.90e-6 discrepancy in 2/131072 elements of one Qwen projection. Exact source of those low-bit optimizer differences is not independently proven; no bitwise eager/AOT claim is made. The accepted integration additionally requires bit-identical training noise. Same-policy compiled continuation checks model/optimizer/EMA at 1e-6; artifact tensor reload is exact. BF16 output and per-tensor gradients use 0.002 absolute/0.02 relative tolerance and the aggregate parameter-gradient relative L2 must remain below 0.003.


### Physical CPU Inductor gate

`backend/tests/moss_image_compile_inductor_cpu_test.py` passed with `SUSHIUI_MOSS_CPU_INDUCTOR=1`, `PYTHONUTF8=1` and the installed MSVC x64 environment loaded via `vcvars64.bat` in a child process. PyTorch 2.10.0+cu130 generated **12 graphs / 115 kernels**, all four caption/joint blocks reported executed, and eager vs Inductor output plus every parameter gradient matched at 2e-6 absolute/relative tolerance. GPU availability/device count were stubbed false/zero; GPU property requests raise. This tiny FP32 default/static case does not establish steady-state speed, memory savings, dynamic/BF16 Inductor coverage or CUDA acceptance.

The ordinary verification shell had an empty `INCLUDE`: initial CPU Inductor attempts failed at `omp.h`; the header exists in the installed MSVC package. UTF-8 also avoids a cp932 error while decoding compiler diagnostics. With `vcvars64` loaded only for the verification child, no installation or global environment change was needed. The earlier failed attempts confirmed per-block eager fallback; they are excluded from accepted totals. CPU acceleration therefore requires a working C++ toolchain environment. The test is skipped unless explicitly opted in.
