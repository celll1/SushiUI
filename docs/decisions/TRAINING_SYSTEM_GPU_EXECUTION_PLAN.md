# Grouped training GPU execution plan — 2026-10-25

Continue `codex/training-system-audit` from `82de33492`. Keep production running
until inputs, candidate, CPU gates and disk evidence are ready. The saved run185
YAML already explicitly carries `multiscale_optimizer_epsilon: 1.0e-10`; preserve
it, all other params, sample settings and YAML bytes across the final resume.

## Finite batch

1. Profile actual native Anima and the saved run185 CNN hybrid Full graph on a
   small fixed general-only fixture. Use identical starting weights/moments,
   batches/noise/timesteps and seeds for reference/candidate within each graph.
   Separate input preparation, forward, backward, telemetry norm, adaptive clip,
   global clip and optimizer; compare profiler and ordinary timing separately.
2. Assess exact raw-norm reuse between ordinary gradient telemetry and adaptive
   clipping. Current ordinary factor>0 clipping recomputes a norm already reduced
   for metrics. Keep the original norm tensor to avoid a second gradient read;
   preserve fused/repeated-record semantics and monitor-only behavior. Candidate
   adoption requires measured whole-step benefit, equal loss/updates/moments,
   clipping state and bounded VRAM. Reject speculative arithmetic/fusion changes.
3. Verify native LTX video TREAD with actual adapter injection, checkpointed
   backward, OFF/ON and restored sampling. Use installed official local weights
   if complete and feasible; otherwise bound the CUDA test to the real tiny
   architecture and explicitly retain official-weight acceptance as pending.
4. Exercise the shared norm/clip path on representative LoRA/Full, missing/zero/
   nonfinite/spiky gradients, accumulation, mixed precision, fused fallback,
   save/restore and cleanup. No unbounded model-by-option expansion.
5. If profiling identifies a second meaningful bottleneck, iterate in the same
   stopped window; do not resume between candidate edits and GPU checks.

## Protection and acceptance

Use a fresh lifecycle evidence directory and fresh stop/resume request markers.
Protect current production checkpoint, named optimizer, state, config and sample.
Never adopt probe-trained weights or shorten the permanent production dataset.
Use small derived fixtures for verification; the final run185 resume still uses
its full original config and must prove >=2 actual updates, finite loss, correct
942 named optimizer states/0 fresh and CNN epsilon1e-10 from the resumed log.
Merge only after CPU/GPU gates and latest-main conflict review; preserve owner
files and use the dedicated restart API only inside the stopped window if needed.
Commit receipts/docs and refresh the shared inventory. If a request is accepted
or its result is unknown, diagnose it before any additional POST.

The owner authorized deletion of the previous ~0.31GiB build candidate. A fresh
manifest restricted deletion to its `.next` build tree; source/config/log/image
files outside it were hash-checked, and trace/types/maps/JSON/images inside it
were copied to private evidence before deletion. Actual removed logical size was
327,653,113 bytes (~0.305GiB); residual source and logs are intentionally retained.

## 測定後の採用gateの明確化

独立backwardを含むtrajectoryは旧対旧でもbitwise一致しなかった。最初のforwardは一致し、
backward後のnormと後続更新が変動したため、これをcandidate固有差として扱わない。
通常計時は元の実GPU経路で交互反復し、別に一度だけ求めた実勾配を両方式へ渡す。
この厳密試験では同一開始weight/moments/clip stateから意図的outlierをclipし、
全weight/optimizer/scale/summary/gradient/更新後model出力のbitwise一致を必須にする。
生成品質や独立training trajectoryまで一致したとは記載しない。
CPU検証との競合があったhybridは、最後にCPUが空いた状態で計時だけを再確認する。
結果と共有/個別処理の理由は[GPU監査](../audits/TRAINING_SYSTEM_GPU_2026_10_25.md)を参照。
