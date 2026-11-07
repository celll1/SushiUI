# Anima stagewise GPU acceptance — 2026-11-08

This extends [CPU G1 acceptance](ANIMA_STAGEWISE_G1_20261107.md).
The owner authorized real-weight G0/G2 within the stated memory budget and
waived repeated GPU permission requests for this implementation. Production
remains stopped pending the resource and owner-quality gates.

## Source and comparison

All three source-bundle SHA256 values match the handoff. The comparison restores
942 named optimizer states with no fresh state. Both sides use FP32 owners,
BF16 compute, checkpoint28, fused normalization, AdamW8bit, the same MLP/CFG/jitter
settings and clipping, zero fixed positions and no global-summary application.
All 32 constrained matrices receive one projection check per optimizer update.
Source model, optimizer and training-state files are read-only.

The full-frame reference uses the ordinary native forward, not a one-tile
handoff graph. The candidate uses retained fine entries and a full-canvas
middle. Inputs are synthetic with batch four and zero/one extra CFG row.
Each timed sample restores original weights and moments first; reset I/O is
excluded. Timing includes forward, CFG survey, backward/handoff, gradient
clipping, optimizer, MLP checks and zeroing. Data, VAE/text encoding, DB and
checkpoint writes are excluded. Four samples per mode follow warmup.
The external 285 W limit is unchanged.

## Initial measurements before early buffer release

These measurements use implementation `48fe9386e`. Time is the median update
time; memory is maximum allocated GPU memory across the four samples. They are
bounded updater comparisons, not production iteration measurements.

| Canvas | Extra CFG rows | Full / stagewise seconds | Full / stagewise GiB |
|---|---:|---:|---:|
| 1024 × 1024 | 0 | 2.351 / 2.289 | 25.594 / 25.690 |
| 1024 × 1024 | 1 | 3.043 / 2.953 | 26.738 / 26.621 |
| 1728 × 1248 | 0 | 5.145 / 4.871 | 29.498 / 28.889 |
| 1728 × 1248 | 1 | 6.726 / 6.438 | 32.488 / 31.066 |
| 1280 × 2048 | 0 | 6.881 / 6.346 | 31.678 / 29.937 |

No OOM, optimizer retry or fusion fallback occurred. At the subsequent larger
CFG bucket, one allocator cache-flush/reallocation retry triggered the probe's
strict guard, which stopped that process. This is not a successful zero-retry
acceptance for the whole batch. Previous reserved memory was 38.50 GiB versus
31.68 GiB maximum allocated under a 41 GiB allocator ceiling; changing shapes
can exhaust the remaining pool without the live tensors reaching the ceiling.
Further probes trim unused allocator cache at bucket boundaries before warmup,
with the same maintenance on both comparison sides.

## Buffer lifetime correction

After middle backward, the completed middle output and its detached gradient
owner were unnecessarily retained throughout prefix backward. They are now
released before the prefixes, and consumed entry outputs/skips are released
after each prefix. This changes lifetime only; no forward is recomputed and no
gradient is approximated. The focused CPU regression passes 87 cases, including
a weak-reference lifetime check and retained-graph gradient comparisons.
Physical peak/time remeasurement follows; the table above must not be attributed
to this later lifetime change.

## Pending acceptance

Larger-canvas measurements, offload transfer/host accounting, physical
gradient parity and the 4K capacity gate remain open. G0 position comparisons
and G3 owner quality judgment are also pending. No production configuration,
learning rate or source bundle has been changed or resumed by these probes.
