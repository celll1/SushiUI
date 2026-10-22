# Iris official-weight full training GPU lifecycle, October 2026

Evidence: `data/iris_full_gpu_2026-10.json`. The original official FP32 T2I file
is loaded as BF16, with the real local Qwen3-VL encoder. This is standalone shared
FullParameterTrainer functionality, not live REST/UI or quality acceptance.

## Constructor resume correction

The first GPU probe loads step-two weights but starts the loop at step one with
a fresh optimizer. FullParameterTrainer forwarded no constructor-selected resume
argument to BaseTrainer.train. The new wrapper forwards it when the loop argument
is absent, while explicit loop values, including None, retain their semantics.
YuE2's separate AR loop is unchanged. The public train_runner already forwards an
explicit resume argument; this finding is not presented as a demonstrated API
failure. The failed standalone worker is stopped by command-line-verified PID,
then confirmed terminal; its artifacts are not accepted as continuation evidence.

Before the fix, the tiny native CPU path and latest cases both fail because the
optimizer loader is never called. After the fix, both verify every restored
optimizer tensor exactly, only step three executes and all counters reach three.
Explicit overrides/None and no-resume wrapper contracts also pass. New/full
trainer/epoch-bookkeeping tests: 24 cases. Existing checkpoint cadence, bucketing,
curriculum, scheduler and hybrid LoRA regression: 176 additional cases. Compilation
and real production imports pass with no CPU-test CUDA context. Other full
architectures have wrapper coverage, not actual-weight GPU acceptance here.

## Official-weight full updates and restoration

All 639 BF16 parameter tensors / 2,987,511,888 parameters are selected for training.
Native shared attention, full activation checkpointing, AdamW 1e-4, constant LR,
pre-encoded real TE cache and on-the-fly RGB are used at 512px, batch/GAS/MNT one.
One previously generated fox image and its matching caption are the input.
Two initial updates change the bytes of 431 parameter tensors. No assertion that
every selected tensor changes numerically is made; BF16 update rounding and
zero/small gradients remain relevant. All model parameters are finite.

The saved step-two BF16 model restores with exact hashes for all 639 named
parameters. All 639 optimizer entries, including moments and scalar fields,
compare exactly to the serialized CPU checkpoint before update three. There are
zero fresh entries; counters advance two to three. Progress is exactly [1,2,3]
across the two sessions. Losses are 0.03453996 / 0.04122491 / 0.04474711. This proves
restoration and a further update, not convergence or equality to an uninterrupted
run, complete CUDA RNG restoration or fine-tuning quality.

The final single-file artifact contains 639 BF16 tensors, declares iris_3b and
retains the explicit local conditioner configuration. Native PyTorch AdamW
moments are BF16 in this run; the factory's generic '32bit' log label does not
establish FP32 moments or FP32 master weights. The final artifact SHA is recorded.
The optional VAE dtype is unused because Iris trains RGB directly.

Total measured probe time is 269.984s, including two model/encoder loads, full
parameter hashing, three large save bundles and exact optimizer checks. Peak
allocated/reserved bytes are 30,316,692,480 / 31,258,050,560. These are per-process
allocator measurements on a shared machine, not controlled throughput or
exclusive GPU-memory acceptance. UserSettings lookup falls back to this isolated
worktree's cache; no owner settings or run DB record is created. min_snr_gamma=5
is logged unused. Total steps 2 -> 3 is recorded under constant LR.

After model/TE offload and GC, the original diagnostic bound optimizer-loader
reference still keeps the resumed optimizer alive: 12,132,905,472 allocated and
12,622,757,888 reserved bytes remain before process exit. The reusable probe now
drops that reference before GC; the recorded numbers belong to the earlier
instrumentation and are not replaced by an unmeasured zero-cleanup claim. The
failed PID 612 and successful training PID 57108 are absent afterwards. Global
GPU baseline and live training-job resource release are not certified.

Remaining gates: public REST coordination/cancel/disconnect, previews, FP32/FP16
weights or training, other optimizers, mixed_precision=False, quantized full
materialization, other topologies, larger/different datasets, MNT/GAS, memory
paths, EMA/fused/REPA and owner frontend build/typecheck/browser acceptance.


## Saved full-model generation

The saved step-three BF16 full model reloads through the production generation
mixin with the real local TE, native attention and conduit execution. DPM++ at
1024px/100 steps, CFG default 3 and seed 14 completes all 100 raw forwards with
finite predictions, collectively [-5.5, 5.53125]. The checkpoint SHA is rehashed
after generation and matches the training artifact; the PNG SHA is recorded in
the linked JSON. Visual inspection finds a recognizable sleeping fox in snow,
but conspicuous grid/block artifacts remain. This is functional acceptance,
not fine-tuning quality acceptance or a claim about the artifact's cause.

Measured generation time is 142.265s, peak allocated/reserved bytes are
8,231,075,840 / 8,963,227,648 and pre-exit cleanup values are 48,068,608 /
150,994,944. These are bounded per-process measurements on a shared machine.
The local PNG is `local/verification/iris_gpu_full_generation_1024_ipv4/image.png`.

The first saved-full generation probe is explicitly stopped after 21 forwards
to correct measured diagnostic overhead: localhost status access takes about
2.046s per request while the same IPv4 endpoint responds immediately. The shared
probe now uses 127.0.0.1. That first attempt supplies no accepted output; its
worker is terminal before the new probe. Earlier LoRA timings retain their
original values and include this polling overhead, so timing differences cannot
be attributed to full versus LoRA execution. The accepted generation worker
exits successfully; all four current-round probe PIDs are absent afterwards.
