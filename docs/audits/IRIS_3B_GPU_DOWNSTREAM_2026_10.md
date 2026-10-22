# Iris official-weight downstream GPU acceptance, October 2026

Scope: standalone production `DownstreamModel` with local official FP32 weights,
BF16 autocast, native shared attention, RTX 6000 Ada, Torch 2.10.0+cu130.
Evidence: `data/iris_downstream_gpu_2026-10.json`.
The source is the previously accepted 1024px fox T2I image, not a held-out depth
or degraded-restoration evaluation dataset.

| Task | Effective input | Output | Forwards | Inference | Peak allocated |
|---|---|---|---|---|---|
| Relative log depth | 1024 × 1024 | 1024 × 1024, float32 NumPy + PNG | 1 | 15.734 s | 11.939 GiB |
| Restoration, scale 4, color fix | 512 × 512 after input budget | 2048 × 2048 PNG | 9 overlapping 1024px tiles | 59.969 s | 12.082 GiB |

The first depth probe failed before output: FP32 RMSNorm gain promotes Q/K while
V remains BF16 under autocast. Native PyTorch SDPA casts eligible inputs before
checking their dtype, but our shared dispatcher validates them first. The
instance-local Iris conduit now casts eligible FP16/BF16/FP32 Q/K/V to the active
autocast dtype before dispatch. Outside autocast, and for FP64 mixtures, the
strict shared dtype refusal remains. No vendor or global attention code changed.

CPU regression compares native versus routed complete tiny Iris outputs exactly
under BF16 and FP16 autocast, with and without gradients. Gradients compare at
rtol 0.02 / atol 2e-6 for half-precision backward rounding. A mock external kernel
receives all-BF16 inputs; this is not actual external-kernel GPU acceptance.
Attention/downstream runtime/downstream HTTP suites pass 62 cases. Compilation
and real production imports pass with CUDA uninitialized in the CPU process.

GPU hooks check finite raw predictions before clamp: depth [-1.0234375, 0.984375],
restoration tile ranges collectively [-3.046875, 2.625]. The relative-log-depth
array is finite float32, with 2/50/98 percentiles -0.95703125 / 0.00994873 /
0.96484375. PNG and NumPy hashes are recorded. Final floating fusion and wavelet
color-fix intermediates were not separately instrumented.

Visual inspection shows the fox silhouette and foreground/background separation
in depth, and coherent fur/snow in restoration without a gross tile grid. No
metric-depth accuracy or detail-recovery quality benchmark is inferred from one
synthetic input. Local artifacts remain in ignored `local/verification/` folders
`iris_gpu_depth_1024` and `iris_gpu_restoration_2048`.

Both processes offload their model to CPU and empty the CUDA allocator. Each
retains 9,568,256 allocated bytes and 23,068,672 reserved bytes immediately before
process exit; zero-memory cleanup is not claimed. The failed process and both
successful process IDs are absent afterwards. Owner status is checked before,
after and at each completed forward, but these standalone probes do not reserve
the live backend slot or prove exclusive GPU ownership. Global GPU baseline is
not certified; other processes remain active. Timing is not a controlled benchmark.

Live REST/GPU resource coordination, cancellation/disconnect on CUDA, owner
frontend build/typecheck/browser acceptance, varied real inputs and downstream
training remain pending. The owner's backend was not restarted or altered.
