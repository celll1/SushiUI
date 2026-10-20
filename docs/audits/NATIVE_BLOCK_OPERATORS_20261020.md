# Packed and convolutional DiT block conversion audit

Date: 2026-10-20. Implementation: `a3aff82d0`.

## Scope and result

The common native depth converter accepts selected self-attention replacements
through `replace`. Anima and Krea2 have explicit operator ports; other depth
ports reject this option. Block count, external hidden grid, codec, conditioning,
and native FFN remain unchanged. See the
[conversion contract](../guides/NATIVE_DEPTH_CONVERSION.md).

One fine-grid Anima block was replaced in a full-weight checkpoint. Phase packing
retained the held-out images closely; the CNN candidate retained their broad
composition with visible changes to faces, clothing and clouds. Both passed the
default 5% native prediction-error criterion in the measured strata. That result
is not pixel equality, a general quality guarantee, or approval for production.
Neither candidate was promoted.

## Implementation and static evidence

`core/block_ops` owns reversible packing, spatial operators, explicit native
ports, strict saved manifests and analytical initialization. The depth converter
owns calibration, independent publication, cancellation and named optimizer
mapping. Normal loaders reconstruct the saved operator before loading weights;
no teacher branch is present in the saved inference model.

Phase packing keeps four positions at width D within each 2x2 group. Each phase
attends to the same phase in other groups; a local convolutional correction mixes
nearby positions. Native Q/K normalization and position transforms precede
packing. A position-wise shared FFN commutes with packing and executes in native
position order. This is not an ordinary dense width-4D Transformer block.

CNN replacement uses a depthwise 3x3 convolution, rank-128 nonlinear pointwise
correction and learned global-mean contribution. Native value/output projections,
FFN, modulation and text conditioning remain. Anima's unused Q/K projections and
norms are removed. Krea retains native prefix-query and image-to-text attention.

Actual stage grids and full-canvas packing origins are passed through parent and
hybrid U-Net execution. Odd grids use validity masks. Unsupported style/cache
state and incompatible native execution fail explicitly.

CPU regression evidence contains 131 passes and six opt-in CUDA skips, followed
by scoped checks after the final layout optimization. Changed backend modules
compiled and really imported with CUDA initialization stubbed, without creating a
CUDA context. Eight separate unstubbed CUDA tests passed: Anima/Krea2,
packing/CNN, FP32/BF16 forward and backward. Full-weight Krea generation and
performance were not measured.

Frontend source/API/default and operation-path review was performed. Isolated
TypeScript checks and a production Next build exited zero. Browser interaction
was not tested. API fields and defaults are documented in OpenAPI and exposed by
the depth-conversion schema; the training editor exposes replacements through
the common conversion JSON panel.

## Full-weight generation protocol

The source is step 142043, SHA256
`7ecff0bc05350869ee8d18fb7d2efdfe18abc588b89d0cc6d4ca8727fad2c8da`.
Its checkpoint, named optimizer state and resume JSON were copied and verified
before GPU work. The protected copy and original source were not overwritten.

- Anima, 28 blocks, D=2048, N-preserved 6F16C6F with SDXL-like modules and
  `adaptive_parent_v1` detail skip.
- At 1024x1024: N=4096 for the first/last six blocks and N=1024 for the middle
  16. Only block 3, zero-based, is replaced. Patching remains 2x2.
- Qwen2.1 VAE, 64 channels, W/H compression 16. External normalized diffusion
  state is `[1,64,1,64,64]`; internal 80-channel bridge/R velocity path remains.
  The separate latent refiner is disabled.
- Packing: four phase sequences of N=1024 and D=2048, equivalent group payload
  8192. CNN: native N=4096 and D=2048, depthwise 3x3 and rank 128.
- Three fit prompts: a fully clothed adult in a library, a red bicycle, and an
  empty Japanese room. Three disjoint holdouts: portrait, full-body character,
  and landscape. No held-out prompt is used for calibration updates.
- Calibration uses noisy teacher trajectories, 20 teacher steps and eight
  captured states per fit prompt, bounded rank-128 ridge initialization, then
  128 local and 64 global updates at 1e-5. Only the replaced attention's shared
  tensors and its new operators change; FFN and other blocks remain exact.
- Final generation normally reloads each saved candidate and uses training
  SplitLinear IO. It starts from noise, with Euler 40, constant CFG 3.5,
  shift 3.1581929097, and the same prompt/negative/seed across columns.
  Portrait/full-body seed is 611809507; landscape seed is 918273645.
- FP32 master weights, diffusion state, CFG/Euler and VAE; BF16 denoiser/autocast;
  native SDPA. These are complete generations, not one-step reconstructions.

Ignored evidence is under `outputs/audits/block_operator_20261020`: `cases.json`,
`generation_report.json`, native candidates, `matrix.png` and
`matrix_detail.png`. Both matrices were visually inspected. Images, latents,
weights and their reproductions are not included in Git.

## Output preservation

Relative RMS is native velocity-prediction error divided by teacher output RMS.
The first two columns evaluate held-out teacher-trajectory states; the third
uses held-out student rollout states.

| Replacement | Before calibration | After calibration | Student rollout | Largest final observed stratum |
|---|---:|---:|---:|---:|
| Phase packing | 0.645% | 1.051% | 1.051% | 1.268% |
| CNN | 14.381% | 3.360% | 3.593% | 4.197% |

Packing already approximated this block well before calibration. This short
calibration worsened its held-out native error, although the final error remained
small. Calibration must not be described as an improvement in that candidate.
CNN calibration substantially reduced native error. Both candidates satisfy
0.05 in every measured final prompt/trajectory stratum. The probe's publication
tolerance of 1.0 is experimental and is not the basis of this 0.05 result.

| Held-out image | Packing latent MSE | Packing RGB PSNR | CNN latent MSE | CNN RGB PSNR |
|---|---:|---:|---:|---:|
| Portrait | 0.002671 | 34.43 dB | 0.033234 | 24.25 dB |
| Full body | 0.001305 | 34.38 dB | 0.042872 | 21.05 dB |
| Landscape | 0.001459 | 33.35 dB | 0.035025 | 24.67 dB |

RGB PSNR compares decoded 8-bit images against the unchanged source, not against
a ground-truth quality target. Packing largely preserves face, clothing outlines,
composition and clouds. CNN changes expression, clothing/pose and cloud contours;
the 5% prediction threshold does not establish fine-detail image preservation.
The baseline full-body image already contains block artifacts, which remain in
both replacements. This conversion is not evidence of an artifact-quality fix.

## Matched performance and arithmetic

Each cell ran in a fresh process on an RTX 6000 Ada. Batch 4, 1024x1024, 128
synthetic conditioning tokens, FP32 masters/BF16 compute, token-grid 24
checkpoints with mask 0-17/22-27, resident activations and fresh AdamW8bit were
matched. Ten timed forward/backward/global-clip/update iterations follow three
warmups. No benchmark update is saved or promoted. TE, VAE, data loading and
production per-parameter clipping are excluded; global clip 1 is included.

The actual benchmark backend was native SDPA. The probe looked up
`attention_type`, whose fallback is `native`; production is configured through
`attention_backend=flash`. Thus these are controlled SDPA comparisons, not
production FlashAttention timings. No second production interruption was made
to repeat them with FlashAttention.

| Configuration | Update median | Forward median | Peak allocated | Peak reserved | Counted forward TMAC, batch 4 | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Source | 2.974 s | 0.623 s | 23.360 GiB | 25.188 GiB | 19.274 | 2,096,935,957 |
| Packing, one block | 2.945 s | 0.620 s | 23.362 GiB | 25.254 GiB | 19.077 | 2,097,478,678 |
| CNN, one block | 2.877 s | 0.604 s | 23.316 GiB | 25.020 GiB | 18.870 | 2,089,089,814 |

Packing reduces counted forward MACs by 1.023% and observed median update time
by 0.971%; it adds 542,721 parameters and about 2.12 MiB peak allocation. CNN
reduces MACs by 2.093% and median update time by 3.244%; it removes 7,846,143
parameters and saves about 44.93 MiB peak allocation. The small time differences
are single-run observations, not statistical speed guarantees. Reserved memory
also reflects allocator behavior and is not live tensor storage.

MAC counting covers module Linear/Conv/SplitLinear and main Anima attention
GEMMs. Norm, softmax, RoPE, pooling, interpolation, layout and functional codec
operations are excluded. One MAC corresponds to two FLOPs; these figures are
not exact complete-model FLOPs. Per-image counts are one quarter of the batch-4
values. Forward counts do not include checkpoint replay or backward work.

For the replaced image attention, four phase sequences reduce QK/AV pair work
to one quarter while retaining native projection/FFN work. The CNN removes
image QK/AV work and Anima Q/K projections but retains FFN and value/output
work. Replacing one of 28 blocks therefore gives modest whole-model savings.
Neither method reduces external ND storage by four. Replacing many blocks may
accumulate approximation error and requires another quality evaluation.

## Production recovery boundary

The consolidated suite completed all GPU stages and matrix rendering. After GPU
children exited, it refreshed the idle backend through the restart API, checked
unchanged run/sample configuration and source-family hashes, and requested one
resume from the regular 142043/latest family at 2026-10-20 05:37:15 UTC.
Candidate and benchmark updates are excluded from production.

Recovery is complete. A read-only check at 2026-10-20 06:02:44 UTC found active
training at step 142138, 95 updates beyond the source, with finite loss
0.2987765074 and no reported error. The latest production log confirms 757 named
optimizer tensors restored and zero fresh entries, with the token-grid 24 mask
0-17/22-27. The full live parameter map and sample configuration exactly equal
their pre-stop snapshots.

Production therefore retains N-preserved 6F16C6F, SDXL-like modules,
`adaptive_parent_v1`, the 80-channel bridge/R velocity path, no latent refiner,
and the original learning rates, data and dispatch settings. No candidate or
benchmark update is included. The startup confirmation performed no additional
GPU work, start, stop, backend restart or run-setting mutation. Its bounded
follow-up is stopped after this successful confirmation. This startup check
establishes recovery, not a new end-to-end speed or long-term quality result.
