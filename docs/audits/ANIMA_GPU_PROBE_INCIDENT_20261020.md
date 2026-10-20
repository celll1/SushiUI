# Concurrent Anima probe incident

2026-10-20. Scope: the run184 CUDA failure during the frozen middle-delta
diagnostic, the surviving resume family, and restrictions on that diagnostic.
This records observed evidence, not a proven root cause of the driver fault.

## Observed failure

Run184 fails at step141328 with `cudaErrorIllegalAddress`. The asynchronous
exception surfaces in the DiT MLP's `F.linear` call through activation
checkpointing. This stack identifies the reporting point, not necessarily the
kernel that originally failed. The trainer correctly treats its context as
corrupted and skips emergency GPU model/optimizer/state saves. No usable
step141328 emergency family exists.

All times below are UTC, collected from the private probe artifacts, the
Windows System event log, and the training API/database:

| Time | Observed event |
|---|---|
|02:03:11–16|Periodic step141000 model, state and optimizer finishes saving.|
|02:31:32|Latest persisted metric batch includes step141325. This is a DB flush time, not the exact time of each update.|
|02:31:41.69|A diagnostic-only termination manifest records the private streamed generator's verified argv/output/PIDs; those processes are terminated.|
|02:31:41.89|First `nvlddmkm` error153, `Error occurred on GPUID: 100`.|
|02:31:43.69|Second driver error153.|
|02:31:47|The later resident diagnostic generation starts.|
|02:32:01.77|Third driver error153.|
|02:32:05.60|Training API's failed state has been updated, at step141328.|
|02:35:46|Resident generation has completed its16 final latent outputs. Its saved post-generation training status is already failed.|
|02:38–40|Two later private GPU VAE-decode attempts fail their own allocator ceilings.|
|02:40:23|After the owner reports the crash, remaining private decoders are stopped.|
|02:44:42|API accepts an unchanged-configuration resume from surviving step141000.|

The initial driver error is about0.2s after termination of the streamed probe.
This is a concrete reason to suspect the diagnostic's process retirement or
concurrent execution. It is not proof that the probe caused the trainer's
illegal access. The driver events do not identify the failing CUDA kernel.
Earlier streamed generation also exits with a native Windows access violation
after30 logged denoising steps; its cause remains unresolved.

The later VAE-decode allocator failures occur after the training failure and
cannot explain its onset. A private allocator ceiling plus free-VRAM checks
does not establish that sharing a Windows GPU is safe. The diagnostic does not
send a production stop request or change the training topology/head/loss, but
the requested uninterrupted-training condition is not achieved.

## Recovery evidence

CPU inspection of the last completed family establishes:

- The step141000 safetensors file has1008 tensors, complete contiguous data
  offsets and9,738,932,532 bytes. Every floating tensor is finite.
- The4,262,186,297-byte optimizer file loads normally with CPU memory mapping.
  All3806 tensor buffers are finite;757 distinct parameter names are recorded.
  Stored optimizer steps range3147–141000, consistent with later-added paths.
- Training state agrees on `global_step`, `optimizer_update_step` and
  `scheduler_step`, all141000. The epoch/batch position and random state remain
  available. The failed attempt's last328 reported updates are not recoverable
  from a checkpoint.
- The model retains Anima28/D2048, internal80 channels, Qwen2.1 native64 state,
  spatial bridge/estimated-noise R, N-preserved6F16C6F+SDXL-like and
  `adaptive_parent_v1`; latent refiner remains off.

The existing start endpoint repairs the retention-pruned explicit ancestor
step137853 to `latest`, resolving to141000. The saved API response confirms
`status=starting` and `resumed_from_step=141000`. No topology, head, loss, LR,
optimizer, dataset, or attention setting is intentionally changed. Server
restart, GPU reset and driver changes are not performed.

Resume acceptance is not yet an observed successful training update. The owner
ends the middle-delta investigation and its follow-up on the same day. The
follow-up is paused; no additional GPU work or automatic retries are scheduled.
During the subsequent read-only performance investigation, the new process
progresses from caption processing to bucketing. Loading the optimizer and a
new finite-loss update remain unverified; the stale top-level141328 is not
evidence of resumed training progress.

## Diagnostic restrictions and verification

`examples/anima_coarse_delta_probe.py` now refuses GPU execution before CUDA
initialization when `/training/active` reports a running trainer or unknown
liveness. This is a preflight guard, not an exclusive lifecycle lock; keep
training stopped for the entire separate-process GPU diagnostic. Do not force
terminate an active GPU probe to make it faster. Creating `CANCEL_REQUESTED`
under its output root requests cancellation at a block/sampling boundary,
after CUDA synchronization.

`examples/anima_coarse_delta_report.py` exposes CPU-only FP32 full-canvas VAE
decode. Its import stubs cover deferred codec loading as well as direct imports;
the VAE parameter devices and final uninitialized-CUDA state are checked.
Earlier CPU decoder processes created a CUDA context during deferred imports,
although their VAE tensors/computation were on CPU; their final assertion must
not be presented as a successful context-free acceptance.

Ten CPU tests pass for exact delta endpoints, per-sample scaling, frozen gate
gain applied to each arm's own detail, Euler-tail continuation, resident memory
checks, active/unknown-training refusal and synchronized cancellation.
Syntax and real imports pass without CUDA initialization. No production
backend, API or frontend behavior is modified by these diagnostic restrictions.

The immutable step140000 comparison checkpoint,16 finite generated latents,
quantitative reports and incident evidence remain in ignored private outputs.
Both prompts'100% ordinary/fixed-gate final latents match exactly. Image
rendering and visual matrix acceptance are cancelled by the owner; their
completion must not be inferred from these latent checks. The old CPU decoder
exits after writing its PNGs and failing its final no-CUDA assertion; it is not
restarted. Images, latents,
teacher reproductions, weights, raw machine paths/events and the probe ledger
are excluded from Git.
