# Partition conditioning implementation and runtime acceptance

Date: 2026-11-01. Scope: common image partition conditioning and its public
API/frontend composition. The [implementation contract](../guides/PARTITION_CONDITIONING.md)
describes the shipped boundaries. Runtime acceptance is separate from general
image-quality acceptance; the quality limits below remain material.

## Implemented behavior

- Shared canvas/feature coordinates and accepted-step flow Guide mixing.
- Anima Guide, hybrid/native Style banks and assembled local-refiner execution;
  Qwen Guide/Style with packed coordinates and complete reference prefixes;
  Ming Design/Layer Guide/Style, including differently sized whole-style capture
  grids and complete native reference-frame context.
- SD1.5/SDXL partitioned UNet and region-local residual ControlNet, active-codec
  geometry and Gaussian noise tracking. Single/multiple Style references also
  compose with ControlNet through separate residual calculation for each CFG
  branch. Unsupported LLLite hooks and failed loads produce explicit errors.
- Whole-style reference budgets are applied before VAE encoding. Prepared-reference
  sampler callers remain bounded too. Target randomness is not consumed by
  reference preparation. Contexts and banks are released on failure and reuse.
- `sd_partition` defaults and four multipart routes follow the shared defaults
  and OpenAPI schema. Model info serves composition capabilities and SD codec
  stride. All four panels and loop/queue transport retain these settings.
- Generic executed layout metadata reaches previews and saved results. Initial
  callback state clears an inherited layout; unknown/auto configuration alone
  is not drawn. The shared preview/enlarged toggle does not alter image pixels.

## CPU and frontend evidence

The integration suite passed **295 tests**. It covers actual SD UNet/ControlNet
and public samplers, CFG isolation, single/multiple Style plus ControlNet,
FP32/BF16, swapped codecs, schedules, masks and cancellation. Anima covers
native/hybrid/refiner execution and installed LoRA preservation. Qwen checks
packed target/condition geometry and tracked noise; Ming checks public image
operations, auxiliary Layer frames and reference preparation budgets.

An extended partition/hybrid/style regression group passed **111 tests plus
13 subtests**. The final Guide precision and callback transport group passed
**50 tests**, including preservation of FP32 scheduler sigma with BF16 state.
These groups overlap and are not summed. Changed Python sources passed
`py_compile` and real imports with CUDA remaining uninitialized.

Frontend contracts passed **141 tests**. The final isolated type-check reported
zero diagnostics and the production build exited 0. Source review covered
types, defaults, four submit paths, loop inheritance, stale result clearing,
cancellation ownership and unavailable conditions.

Browser acceptance used the actual partition editor, ControlNet selector,
`PartitionImage` and `ImageViewer` with a synthetic SVG. Auto composition labels,
Guide/Style addition, unavailable learned control, bidirectional boundary toggle
and clearing for a full-canvas result were verified. The temporary fixture route
was removed. Qwen and Anima real requests each delivered four WebSocket progress
frames carrying their executed `partition_actual` layout; initial null clearing
is additionally covered by the CPU callback test.

## Physical GPU evidence

NVIDIA RTX 6000 Ada, 48 GB. **32 API generations** used a synthetic reference,
fixed seed 22101, the same neutral red-teapot still-life prompt and four steps.
Anima/SDXL used 768x512; Qwen/Ming used 512x512. Compared modes included full
canvas, partition, Guide, Style, SDXL ControlNet and SDXL ControlNet plus Style.
Anima used the owner's hybrid checkpoint (SHA256 beginning `35635385c601`),
SDXL used Illustrious XL v2.0 with Xinsir Tile, and Qwen/Ming Design used their
installed INT8 packages. No dataset image was inspected or used.

| Architecture | Warm full request, s | Warm partition request, s | Style request, s | Maximum sampled device memory, GiB |
|---|---:|---:|---:|---:|
| Anima hybrid | 3.70 | 4.76 | 5.30 | 11.74 |
| SDXL | 2.17 | 3.37 | 3.69 | 13.04 |
| Qwen-Image 2.1 | 4.22 | 5.29 | 4.84 | 13.70 |
| Ming Design | 13.92 | 13.69 | 16.06 | 21.88 |

These are request wall times, not per-step times. Device memory was sampled
with `nvidia-smi` every 0.8 seconds and includes cached/display allocations;
it is not a PyTorch allocation peak or proof that every transient was sampled.
Cold requests include initialization: Ming took 128.92/134.40 seconds before
subsequent warm requests. SDXL ControlNet plus Style took 13.75 seconds including
control-weight loading. These numbers do not establish a partition speedup.

Every output had nontrivial RGB variance and visible alpha, and its recorded
SHA256 matched the file. Guide/Style/control changed pixels relative to the
same-seed partition baseline: mean absolute RGBA differences ranged from 5.01
to 55.06 on the 0-255 scale. This establishes observable conditioning, not an
image-quality score. Style was not silently disabled in the combined SDXL case.
The observed memory saturation from the earlier training incident was not
reproduced in these bounded generation probes.

## Limits and restoration

Four-step and zero-halo probes are deliberately bounded execution checks.
Visual inspection found rough low-step outputs and, for Qwen, a seam and object
duplication in both the partition baseline and Style result. Halo/global target
conditioning remains necessary; a whole-style appearance bank does not restore
full-canvas target attention. **No general scene-quality or full-frame-equivalence
acceptance is claimed.** SD1.5 and Ming Layer have CPU coverage here; their real
weight GPU matrix is not claimed. Other architecture-specific unsupported
wrappers, caches and weight formats remain explicit boundaries.

All server lifecycle operations used the authorized restart API after checking
main and auxiliary training and generation activity. The original Anima source
was restored and final real generation completed on it. No training run was
started or stopped. Generated media, browser captures, raw reports and build
outputs remain ignored; no media is included in this audit or source commit.
The dedicated build/probe roots measured approximately 1.28 GiB and are deletion
candidates after acceptance; no artifact deletion was performed.
