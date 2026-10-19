# MOSS reference swap and CPU prefetch

Follow-up: [native Full vision training](MOSS_IMAGE_VISION_FULL_2026_10.md) now implements visual ownership through live references. Any visual-update refusal below records this audit's original scope; visual adapters and external VE routing remain open.

2026-10-20, `codex/moss-image`, base `456214030`. Main remains read-only.
No GPU context/query, server lifecycle action or dependency installation was used.

## Implementation table

| Surface | Implementation | Boundary |
|---|---|---|
| Frozen modes | Static native-Qwen reference training accepts `swap_onthefly` and `cpu_prefetch`, alongside disk cache and live encoding. | Updating Qwen still requires `onthefly_gpu`. Online/rebased reference datasets and visual updates remain refused. |
| Swap | Existing coordinated encoder/latent refill parks main weights and optimizer state. Native reference packets replace caption-only fills; exact occurrence keys/captions and immutable ordered RGB/processor inputs are checked at consumption, including CFG-null labels. | Missing/conflicting reference rows fail instead of dropping image conditioning. |
| CPU producer | Epoch item metadata is snapshotted; one CPU thread emits detached native embedding/mask/caption rows to a bounded queue. MOSS text-only prefetch uses the same owner with native text rows. The batch cursor is strict. Frozen parameter identity/version/dtype, mode and CPU residency are checked around encoding. | Metadata snapshots retain the epoch plan; only produced conditioning rows are bounded by lookahead depth. Existing encode/pull/stall statistics are retained as wall-clock telemetry; CPU speed and physical GPU overlap are not established. |
| Qwen ownership | Native reference encoding, prompt encoding and full preview sessions share a reentrant lock. Producer hooks check cancellation between Qwen/vision blocks. General TE moves keep an active producer on CPU. | The DiT can train while the CPU producer works; previews serialize Qwen use. This uses one encoder, not a duplicate weight copy. |
| Errors/stop | Producer errors preserve their cause and propagate through the main pull; no caption-only fallback. Main pulls poll stop flags. Queue backpressure and in-encode stops join the thread, remove hooks and clear payloads. Failed thread launch releases its trainer owner. | A running CPU kernel finishes before the next cancellation guard. No timed detach of a live encoder owner. |
| Lifecycle | Epoch completion, exact-step early completion, interruption, failures and outer finally stop the tracked worker before component cleanup. | Unit and real-thread CPU integration are acceptance; physical CUDA transfer/residency is pending. |
| Resume/artifacts | Runtime recipes bind buffer version and selected mode. Reference source/processor artifacts and CFG caption+image null semantics are unchanged. Full/LoRA/FP32 ReLoRA/Control retain pending accumulation and EMA. | Existing source, dtype, topology and packed materialization contracts apply. |
| API/UI | Existing fields/defaults; OpenAPI, advisory and option census expose all frozen modes. Reference activation preserves a compatible selection; Qwen-update activation selects live encoding atomically. | Browser interaction is unverified. |

The initial real-thread run exposed two lifecycle issues: a successful target-step
return bypassed the epoch-local worker stop, and an exception arriving during a
queue wait could be reported as a generic producer-end event. Tracked cleanup now
joins on all exits, and the done branch rechecks and chains the original error.
Neither issue is hidden by a caption-only fallback or a timeout restart.

## CPU verification

CPU: **259 unique passed** and one existing LTX file-symlink test skipped
because this host cannot create file symlinks. The broad phase passed 258 cases;
after preserving telemetry and tightening thread-launch cleanup, the final native
phase passed all **56 buffer cases**. Final commands, case IDs, source hashes and the isolated frontend
report are in `data/moss_reference_buffer_cpu_2026-10.json`. Native small Qwen/DiT
models exercise order, immutable snapshots, bounded queues, frozen ownership and
source errors, preview/worker mutual exclusion, in-encode and backpressure stop,
main stop flags, failure cleanup, live-versus-buffer losses, all-method pending
MNT/GAS/EMA continuation, public POST/PUT/YAML and packed-Qwen/native-U-Net paths.
BF16 ReLoRA remains an expected refusal. CPU BF16 coverage is not GPU acceptance.

Frontend source review covers mode options, reference/TE toggle state transitions,
submit/restore, API/defaults and existing error/cancel paths. Contracts: **225 passed**;
isolated type-check: **0 diagnostics**; production build: **exit 0**. Browser
operation was not run. The receipt reports these checks separately.

## Remaining work

Visual parameter ownership/updates and routing, online/rebased reference datasets,
native MOSS Hybrid teacher initialization, additional feature combinations,
browser acceptance and official-weight GPU quality/performance/residency remain
open. The complete MOSS goal is not claimed complete by this transport change.
