# MOSS checkpoint-input CPU offload

This records the original blocking-save/pinned-restore milestone. [Async v2](MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md) adds event-managed D2H/H2D and a bounded shared arena; the historical table/receipt below remains unchanged.

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `50d4f87d`.

The existing CPU checkpoint flags were previously transported but had no MOSS execution consumer. They now configure the selected native joint-block and differentiable partition replay calls. All calls retain PyTorch non-reentrant checkpointing, RNG preservation, partial block limits and the existing conductor/tile timing contexts. Caption/Qwen/refiner activation policies and model/optimizer parameter identities are unchanged.

| Option / surface | Implementation | Acceptance boundary |
|---|---|---|
| `cpu_offload_checkpointing` | PyTorch `save_on_cpu(pin_memory=False)` around checkpoint input saving | Real CPU pack/unpack hooks, original dtype/device restoration and output/all-gradient comparison |
| `async_cpu_offload_checkpointing` | PyTorch `save_on_cpu(pin_memory=True)`; wins when both flags are true | Blocking D2H saves; pinned nonblocking restoration on supported devices. CPU inputs bypass the GPU pin allocator without querying CUDA; real pinned allocations/copies are unverified |
| Joint paths | Native, residual/gated/parent/hybrid, TREAD/stochastic and folded middle blocks | Existing `_should_checkpoint_block` decisions remain authoritative; selected prefix 0/1/2 and checkpoint replay are verified |
| Partition path | Differentiable tile replay inputs use the same helper | Existing non-reentrant RNG and timing contexts retained; whole input gradients, globally assembled predictions/features and REPA remain valid |
| Training methods | LoRA/LoHa/LoKr/floating DoRA, Full, FP32 ReLoRA and native Control retain their existing ownership rules | Actual all-method packed U-Net/global summary/live Qwen updates, optimizer continuation and generation reload; algebra boundaries unchanged |
| Runtime recipe | Optional `checkpoint_input_offload` record binds effective mode and transfer semantics | Disabled defaults add no key and preserve older inactive recipes; effective-mode changes or missing active declarations refuse exact pending continuation before updates |
| API / UI | Existing fields/defaults/types/YAML/presets; MOSS controls added beside checkpoint settings | OpenAPI describes MOSS semantics and includes a Full example; stale enabled flags remain clearable after global checkpointing is disabled |

Active flags require `gradient_checkpointing=true`, validated before loading. With no selected joint blocks, dense joint calls remain uncheckpointed; differentiable partition replay still has its own checkpoint. Inference, no-grad teachers and native generation retain their existing checkpoint-free paths. Pinned input storage is separate from the bounded activation-dispatch arena: host usage scales with saved checkpoint input tensors and tile count. This change makes no bounded pinned-budget or transfer-overlap claim.

## CPU evidence

**246 Python cases passed**, plus **56 Node contracts**:

- **57 numerical/policy cases:** real PyTorch saved-tensor pack/unpack hooks, native/gated/parent-hybrid, Full refiner joint/refiner-only/base-only, whole/partition execution and FP32/BF16. Independently constructed eager and CPU-offloaded models compare outputs, all three input gradients and every parameter gradient/presence. The parent fixture builds separate model-bound hooks rather than deep-copying closures. FP32 atol 3e-6/rtol 2e-4; BF16 .002/.03. Four policy combinations establish async precedence; four invalid raw configurations refuse. A CPU pinned-policy test makes CUDA availability queries raise and still completes backward.
- **50 boundary cases:** selected native block prefixes; native routing/stochastic BF16/FP32; gated/parent-hybrid routing and folded independent surrogate/RNG/REPA oracles in whole and partition execution; real AOT with all adapter families, packed Control and all-mode parent/refiner partitions; failed-forward hook-stack restoration and conventional conductor recompute-context preservation. Existing independent depth tests use their recorded FP32/BF16 tolerances; no tolerance was relaxed.
- **40 actual integration/API cases:** 16 packed gated/parent-hybrid global-summary/live-Qwen continuation cases, 8 hybrid generation/export/unload cases, 8 real AOT compiled pending-gradient continuation cases and 8 public create/edit/YAML cases. All four methods run with both modes. MNT=2/GAS=3 resumes from the step2 pending-gradient checkpoint; model/Qwen/Control tensors and optimizer slots agree at atol/rtol 1e-6. Turning off storage or changing its effective mode refuses before optimizer updates. ReLoRA retains its merge/materialization contract.
- **4 physical CPU Inductor cases:** native Full/refiner and LoRA in both storage modes; compiler errors unsuppressed, actual generated kernels and all gradients compared with eager. Full/refiner produces 115 kernels/12 graphs per case; LoRA produces 120/12 per case. These are independent per-case counts, not sums of disjoint kernels. Existing MSVC environment is set only in a child process. GPU properties are refused and CUDA remains uninitialized.
- **92 existing regressions:** selective checkpointing, training depth, native loss/encoding and adapter update/save/generation restoration, including original disabled-mode recipes.
- **3 configuration-default cases:** the shared YAML builder reads checkpoint/global-offload defaults from `param_defaults.py` instead of literals; deliberately changed SSOT values propagate while explicit values retain priority. Current default values are unchanged.

The initial numerical fixture attempt passed four cases before a parent-hybrid deepcopy failed its model-bound forward-context check; no production math had failed. A fresh independent factory/state-copy fixture passes all 57 cases. That exploratory attempt is excluded from accepted counts.

Frontend contracts cover both flags across methods and all Boolean combinations, schema-owned defaults, request/preset restoration, enabled-flag clearing after global checkpoint disable, controlled checkbox state before/after default loading and TSX syntax. Static review confirms existing API types and unchanged save/restore/cancellation/error paths. Owner semantic build/type-check remains pending.

Changed Python passes explicit `-m py_compile` and real imports with CUDA initialization stubbed. OpenAPI parses; **61 SSOT/API/spec defaults** agree. Twelve official packed-SFT all-method/flag combinations pass schema/header preflight without loading weights. No API field or default was added. The option census remains **406 defaults / 446 rows**; two previously shared-unexhausted rows now have conditional checkpoint-offload acceptance, leaving **87 shared-unexhausted** and **8 pending/refused** rows.

No GPU was used. CUDA D2H/H2D, pinned allocation/lifetime, copy/compute ordering under real streams, hardware Block Swap interaction, peak VRAM, throughput and official-weight quality remain unaccepted. CPU transfers and compiler correctness are separate claims. Main was reviewed through `c9287369`; the latest shared rewiring change remains `d7f753be`, already inspected, with no uncommitted rewiring diff.

Machine receipt: moss_checkpoint_offload_cpu_2026-10.json（非公開証跡）.
