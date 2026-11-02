# MOSS activation dispatch CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `ae14e1ae`.

The shared activation dispatcher reaches MOSS training through the actual forward/backward and OOM spine. This milestone adds a CPU execution guard, fixes schema-default handling in its UI, and validates its policy/transport composition with MOSS. No model weights, parameter identities, optimizer algorithms or API defaults changed.

## Implementation table

| Surface | Implemented behavior | Evidence / remaining gate |
|---|---|---|
| `activation_dispatch_enable` | Shared proactive predictor uses the physical packed BCHW grid | Actual shared decisions and online cache updates exercised under synthetic telemetry; no real GPU peak calibration claimed |
| CPU execution | Check execution device before CUDA availability or allocator queries | Five CPU guard cases; original HEAD method reproduces the query, current method bypasses it |
| Margin / seed / residual / threshold | Existing shared controls configure headroom, cold prediction, offload estimate and save eligibility | Independent policy/gradient cases exercise cold fast/offload/escalate, calibration and zero threshold; API/default transport verified |
| Batch reduction | Predicted escalation can micro-split; false preserves execution batch and lowers offload threshold | Actual MOSS two-stage live-Qwen split and fixed-batch training/continuation pass; shared fused refusal regressions remain green |
| Transfer mode | Sync pageable or shared bounded async activation storage | CPU saved-tensor transport and simulated async pool run under the real hook/dispatcher implementation; actual D2H/H2D remains unverified |
| Checkpoint composition | Async checkpoint inputs own the pool during fast/sync-dispatch execution, or borrow the active async-dispatch pool | Independent output/all-input/all-parameter gradients, balanced begin/end, private byte accounting and retry-generation checks |
| Training / continuation | Full, LoRA, FP32 ReLoRA and native Control retain normal ownership and saved runtime contracts | 32 actual packed parent-hybrid U-Net/global-summary/live-Qwen continuation cases across both transfer modes and four policy scenarios |
| API / UI | Existing fields survive create/edit/YAML and preset conversion; four UI fallbacks now read schema defaults | Eight HTTP contract cases, 58 Node tests and static frontend review; owner semantic build/type-check remains pending |

The device guard applies to all architectures using the shared dispatcher. A CPU run with dispatch enabled previously queried CUDA availability before deciding to do nothing. It now returns before that query. The negative control compiles the original HEAD method in memory and reproduces this difference without changing the checkout or initializing CUDA.

UI enable, batch-reduction policy, safety margin and transfer mode no longer duplicate fixed defaults. Existing explicit values, including false and zero, retain priority. Before defaults arrive, checkbox/select state is controlled and unavailable choices are disabled; clearing the margin removes the override. Existing request types, cancellation, errors and operation paths remain unchanged. OpenAPI documents the CPU bypass and MOSS pool/accounting boundary; no fields/default values were added.

## CPU verification

**181 Python cases passed**, including **513 shared subtests**, plus **58 Node contracts**:

- **48 new numerical/integration cases:** 4 CPU guard cases; 8 independent eager-reference output/all-input/all-parameter gradient cases across fast/offload/split/fixed decisions and sync/async modes; 32 actual all-method pending-state continuations; 4 failed-forward transfer retry cases. Independent reference gradients are computed before entering offload hooks. FP32 tolerance is atol 3e-6/rtol 2e-4. Retry gradients are bit-exact; the pool reaches generation 2 with two balanced begin/end cycles.
- **133 public/shared regression cases:** 8 public create/edit/YAML cases, 1 CPU tensor fallback without a trainer device, and 124 existing async checkpoint, fused partial-step/OOM, dispatcher config/bucket-key and architecture-selection cases. Shared architecture rows remain covered, including explicit Chimera refusal and YuE2's native AR exception.

Each of the 32 integration cases constructs an actual tiny packed parent-hybrid source, trains with live Qwen, global summary, batch 2, MNT 2 and GAS 3, restores the step-2 pending checkpoint, and compares final transformer/text/Control tensors and optimizer slots at atol/rtol 1e-6. ReLoRA retains its normal merge/reset path. The four scenarios begin with real shared `fast`, `offload`, proactive microbatch-1 escalation or fixed-batch escalation decisions; subsequent decisions use the real measured-cache machinery fed synthetic peaks. The tests do not force a stub decision function.

CUDA driver calls are replaced with explicit synthetic telemetry, async staging with a host-copy engine, and input eligibility is relaxed only inside the test. The real shared dispatcher, saved-tensor hooks, checkpoint helper, MOSS model and training/optimizer/checkpoint loops run. This validates policy and numerical composition, not memory measurements or hardware streams. The independent cases admit small tensors at threshold zero to exercise ordinary activation hooks as well as checkpoint-input hooks.

Final explicit `-m py_compile`, real imports and CUDA-uninitialized assertions pass. **69 SSOT/API/OpenAPI defaults** agree. **32 official packed-SFT dispatcher policy configurations** pass schema/header preflight; the earlier 128 checkpoint configurations remain in the same static harness. Official weights are not loaded for these checks. No backend/frontend server was started or restarted.

The option census remains **406 defaults / 446 rows**. Seven dispatcher controls now carry conditional CPU policy/integration acceptance; **79 shared-unexhausted** and **8 pending/refused** rows remain. [The complete option table](../reference/validation/moss_training_options_2026-10.md) distinguishes these from full hardware acceptance.

No GPU was used. Pending work includes physical CUDA headroom/peak calibration, copy/compute behavior, pinned-memory residency, VRAM/throughput/quality, hardware Block Swap and remaining optimizer/depth/curriculum combinations, plus owner frontend build/type-check. Adaptive memory policy may select different execution batches as headroom changes; these tests establish the recorded cases and tolerances, not universal bit-exact arithmetic across different devices or split plans.

Main remains at `d575c48d`, with Anima probe/document work in progress; its latest shared rewiring remains `d7f753be`. No new shared rewiring changes were found or copied into this worktree.

Machine receipt: moss_activation_dispatch_cpu_2026-10.json（非公開証跡）. Previous bounded transfer audit: [async checkpoint storage](MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md).
