# MOSS native IO CPU tensor storage

Date: 2026-10-19. Baseline: `697bb313`. This extends the
[pixel-residency change](MOSS_IMAGE_NATIVE_IO_PIXEL_RESIDENCY_2026_10.md)
through normalized calibration cases and teacher predictions.

## Behavior

Calibrated exports through the CLI and public CPU worker create an owned
`.moss-native-io-*` scratch directory below the destination parent. Each source
image stores one normalized clean/text/mask packet. Native noisy states regenerate
from the existing image/sigma/seed domain when accessed, without consuming global
RNG. Teacher outputs are also packets; a separate base teacher is stored only
when a local refiner is attached. No tensor cache grows with case count.

Input regression, complete held-out teacher predictions, base-refiner targets,
Parent phase regressions and final quality receipts retain their prior contract.
Resident list-based helper callers are still supported. Disk-backed cases pass
the same validation and canonical state/timestep normalization. Overlap uses
shape/value SHA-256 fingerprints in linear case count instead of pairwise tensor
comparison. Equal float values across dtypes and signed zero compare consistently;
missing and explicit-None masks normalize to the same absent mask.

Packets detach tensors and compact noncontiguous/offset views or tensors backed
by larger allocations: `torch.save` otherwise persists unused backing storage.
Only CPU tensors are accepted. Reads use `weights_only=True`. Normal completion,
exceptions, disk-write failure and cooperative cancellation close reads and remove
the owned directory. Source checkpoints remain byte-identical. Calibration
scratch is removed before writing the separate exported checkpoint.

Model weights, regression matrices, active-case tensors and small per-case
metadata remain resident. Packet reads, repeated noise generation and disk writes
add work; no speedup is claimed. Temporary disk capacity must accommodate clean
and teacher packets. A force-killed process can leave scratch files; recovery or
automatic sweeping of another job's files is not implemented.

## Verification

The latest result of each of 133 distinct CPU cases is passing, with no remaining
failures or skips. The final acceptance run passes 52 cases: all 25 new storage
cases and the 27 public API/CPU-worker cases. Earlier passing suites cover real
codec/export/generation/training, pixel preflight, target-channel and Parent
checkpoint restoration. Exact resident/disk coefficient, complete state-dictionary
and receipt parity is checked for legacy/target channel IO, ordinary/Gaussian
boundaries, global summaries, and residual/hybrid U-Nets with nonzero refiners.

U-Net/refiner comparators reload the same checkpoint twice through the normal
loader. An initial deepcopy-based comparator failed and was replaced by these
independent execution instances; tolerances were not relaxed. Optional missing
masks and compact tensor views have dedicated regression cases. Tests exercise
real export success/cancellation, scratch existence during capture, cleanup after
exit, source-byte preservation, global RNG preservation and rollback with no
remaining hooks. A simulated disk-full exception also removes owned scratch.

Changed Python files compile and production API/trainer/calibration/storage
modules import with CUDA initialization guarded; CUDA remains uninitialized.
There are no new REST parameters, defaults, checkpoint fields or frontend edits.
A new browser/build result is not claimed.

## Isolated resource probe

Two fresh processes prepare 8 distinct 512px PNGs with 16 sigmas: 128 native
`1 x 32 x 64 x 64` cases. A tiny deterministic encoder and synthetic teacher
`state*2+3` isolate tensor residency from official-model weights and regressions.

| Measurement | Resident | Disk packets |
| --- | ---: | ---: |
| Peak working set | 841,568,256 bytes | 713,760,768 bytes |
| Peak growth from pre-fixture baseline | 145,551,360 bytes | 16,572,416 bytes |
| Temporary packet bytes | 0 | 71,523,152 |
| Output SHA-256 | `d9ddc2e0e32fbac81124133d582ded5b60d3c751f5f50701faae372798a1349a` | same |
| Scratch removed | yes | yes |

These are process working-set measurements, not total system RAM, filesystem
cache, official-model memory or throughput. The exact fixture, scope and test
reports are summarized in
data/moss_native_io_storage_cpu_2026-10.json（非公開証跡）.

## Remaining scope

Main's separate `sample_v1` clean-readout contract was reviewed. Adopting it for
MOSS would require a new explicit output declaration, direct clean training
objective and physical-velocity conversion throughout generation, sampling,
Control and U-Net/refiner paths. This change preserves the shipped velocity
contract; clean-head MOSS remains pending. Learned vision/reference training,
remaining option combinations and official-weight GPU quality/performance also
remain pending. The implementation table still has 408 top-level defaults and
448 rows; this resource-management change adds no user-facing option.
