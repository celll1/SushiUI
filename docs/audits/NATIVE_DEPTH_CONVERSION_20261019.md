# Native depth conversion audit — 2026-10-19

## Shipped boundary

`core/depth/` provides source-index insertion/removal plans, private native
construction, interval fitting, end-to-end prediction distillation, numerical
acceptance, native artifact publication and named optimizer/EMA continuity.
The public contracts are documented in
[NATIVE_DEPTH_CONVERSION.md](../guides/NATIVE_DEPTH_CONVERSION.md).

The five explicit ports are Anima, Qwen-Image 2.1, Ming-Image 0.1, Z-Image and
Krea2. They edit the main image denoiser block stream; they do not imply support
for other architectures, native CNN U-Nets, or video/audio/multi-stream surgery.
Codec, diffusion-state geometry, patching and hidden width remain unchanged.
Native residual/hybrid U-Net boundaries are rebased; incompatible stages and
owned skip endpoint removals are refused.

Added blocks copy compatible native donor weights and zero residual output
projections. They retain trainable projection gradients. No teacher model,
removed block, depth gate, reference image or teacher clean latent is added to
the inference graph. Removal is approximate distillation, not an algebraic
identity theorem. The output-error gate rejects unsupported quality outcomes.

## Private full-weight experiment

Source: the previously validated R-free native clean-head step133852 candidate,
SHA256 `c35c5f066b5f811f9bd7e791e7afe04db261a229f3fc5a3010e967cfa8e04511`.
This is the migrated native64 model, not the original 80-channel checkpoint.

All columns use Anima TE/DiT, Qwen-Image 2.1 VAE (64 channels, spatial stride16),
native diffusion state, flat ssDiT, patch2, D2048, no local latent refiner and no
output R. At 1024x1024, the latent is 64x64 and N=1024, the historical quarter-N
layout. Weights are FP32, forward is BF16, TF32 is disabled.

Generation uses pure noise, Euler40, shift3, CFG3.5, portrait seed611809507 and
landscape seed918273645. Comparison prompts and cached text conditioning match
the prior native64 experiment. No dataset image is loaded or encoded.

The job uses the real native sampler and actual `api.depth_job.execute`, with a
private manager supplying the saved text conditions. It does not exercise the
live server's text-encoder loading or request queue. Candidates are loaded again
through the ordinary native Anima loader for generation.

### Addition

Insert one identity block before source boundary13, donor12: 28 -> 29 blocks.
Held-out native prediction errors and the student's held-out trajectory errors
are zero. Saved/reloaded portrait and landscape **generated latent MSE=0.0**.
The added output projection has finite nonzero backward gradients. Source SHA256
and the loaded source graph are unchanged. This establishes exact initialization
parity for these deterministic generation conditions, not equal training RNG
consumption or guaranteed usefulness of the new layer before training.

### Removal and the calibration limit

An initial removal of source block12 used local64/global192 updates, LR1e-5,
one fit prompt and an independent landscape holdout. Worst held-out relative RMS
was 1.3057 in the late stratum. The converter rejected publication.

With per-example energy-normalized loss, three fit conditions, local64/global768
and LR3e-6, the same removal reached aggregate held-out relative RMS0.517738 and
late0.712579. It was also rejected. Lower training loss did not establish output
preservation for a new prompt.

Removal sensitivity was then ranked on the portrait fit trajectory only.
Block15 was least sensitive (worst observed relative RMS0.138610). Neither the
landscape prompt nor its states participated in selecting the layer.

Fitting the entire retained body after removing block15 still overfit the small
calibration set: local64/global512, LR1e-6 changed landscape aggregate RMS from
0.099876 before fitting to0.220081, with late RMS0.285629. This failed the default
0.05 gate. The rejected student was rendered privately for diagnosis, without
publishing its weights or changing a run. Its generated latent MSE against the
source was0.200976 for portrait and0.267680 for landscape.

This evidence changed the implementation: `global_scope: local` is the default.
It fits compatible neighboring blocks using the full native output loss and
keeps distant retained blocks frozen. `all` remains an explicit option for
broader calibration. A few trajectories are insufficient evidence for fitting
billions of retained parameters. The default acceptance threshold remains0.05;
an experiment's explicit alternate tolerance is not a change to that default.

The final near-neighbor experiment used local256/end-to-end256, LR1e-6 and
`global_scope: local`. Only the two retained neighboring blocks were fitted.
Three fit conditions used 512x512 native trajectories (N256); landscape remained
held out. Fit labels were `portrait`, `teacher-B`, `teacher-C`; calibration
seeds were611809507 through611809510 in that order including the holdout. The
explicit probe tolerance was0.10, while the API default stays0.05.

| Held-out native metric | Naive deletion | Near-neighbor repair |
|---|---:|---:|
| Aggregate relative RMS | 0.099876 | 0.062674 |
| Early stratum | 0.080160 | 0.057441 |
| Middle stratum | 0.083826 | 0.049135 |
| Late stratum | 0.120181 | 0.072705 |

The student's own held-out generation trajectory measured aggregate0.061069,
early0.058867, middle0.047134 and late0.069350. It passed the explicit0.10
criterion and was published separately, then normally reloaded. It **does not
pass the default0.05 criterion**. Publication under the looser probe tolerance
must not be described as satisfying the default gate.

| Generated latent MSE against source | Naive block15 deletion | Repair |
|---|---:|---:|
| Portrait | 0.290458 | 0.128712 |
| Landscape | 0.094503 | 0.088837 |

Portrait normalized RGB MAE fell from0.112217 to0.052854; landscape from0.056632
to0.053542. These are unaligned pixel comparisons, not perceptual quality scores.
Visual inspection finds that the broken portrait's ghosted eyes/hair are
substantially recovered and the composition survives, but expression and fine
details differ from the source. Image equality is established only for addition.
This bounded deletion result is not evidence that arbitrary blocks or a larger
removal percentage are safe. No depth candidate is promoted to production.

The private comparison is
`outputs/audits/depth_conversion_20261019/comparison/matrix.png`, with source,
identity addition, naive deletion and compensation columns, full generations and
identical-coordinate face crops. Its labels include architecture, VAE, native
latent format, N/D, sampling, fit conditions and the explicit acceptance limit.

The final artifact retains639 mapped tensors (1,893,725,824 parameters) bit for
bit from the source. The40 fitted tensors belong only to target blocks14/15.
Thus far-block and shared IO/conditioner weights are actually preserved, rather
than merely omitted from a reported optimizer group. The ordinary named-state
loader test independently confirms moment clocks and a subsequent optimizer step.

## Verification and operational isolation

CPU tests cover real native FP32/BF16 forwards, identity and gradients, invalid
edits, residual/hybrid boundaries, actual common parent-grid hook rebinding,
bounded captures, source immutability, rejection, strict saves, Qwen/Ming
packages, one/two-layer inspection, optimizer/EMA mapping and the normal trainer's
next optimizer update. API tests cover OpenAPI/default parity, validation, busy
gates, cancellation and backend restart refusal during cleanup.

Anima mmap-backed CPU weights exposed about9.1e-7 forward rounding differences
between equivalent files. Every mapped weight was bit-identical; cloning both
normally loaded models into owned storage made all block/output differences
zero. The CPU test explicitly aligns storage instead of relaxing the equality
criterion. GPU generation after normal reload is independently exact above.

BF16 repair uses sequential FP32 AdamW updates, FP32 moments and stochastic BF16
writeback. The initial use of the existing seam adapter correctly failed because
vanilla AdamW exposes no per-parameter seam; it was replaced, not silently left
at deterministic BF16 rounding. Z-Image synthetic padding parameters are
explicitly initialized in fixtures; the native constructor leaves them empty
until checkpoint loading. Existing quantized-loader coverage also now accounts
for Ming's distinct native loading route.

Backend edits receive syntax checks and actual imports. CPU trainer/API imports
stub only CUDA initialization triggers and assert no CUDA context is initialized.
CUDA tests run separately without those stubs. No dependencies are installed.
Frontend source review covers settings/defaults, source changes, preview/start,
polling only active jobs, cancellation, errors and explicit result selection.
Browser operation is not covered by the source/build checks.

Final verification: **163 CPU tests passed**, with ten opt-in GPU cases skipped
in that process; **all ten CUDA depth cases passed** separately, across five
native ports and FP32/BF16. A 44-test CPU follow-up passed after the final default
and fused TE-state continuity updates. The six deferred C_after GPU cases also passed. The final isolated
frontend type-check had zero diagnostics and production build exited0
(`outputs/frontend-verification/check-8Phkan/report.json`). Syntax checks and
real trainer/API/depth imports passed. Only Anima has full pretrained-weight
generation evidence in this change; other ports have small native-model GPU
integration coverage, not official-weight quality acceptance.

The owner authorized a single bundled normal-stop window. Run184 was stopped at
step142813 with model, optimizer and training-state siblings saved. Its run YAML,
model choice and production weights are not modified by the depth probes. The
prior C_after GPU acceptance was completed in the same window; its evidence is
recorded in [the native-channel audit](NATIVE_CHANNEL_GENERALIZATION_20261019.md).
The cancelled idle-GPU heartbeat remains paused.

The backend was restarted through its supported self-restart API after GPU work.
The previous Ming generation-model selection restored normally. Live schema and
status endpoints returned the new contracts, and starting conversion while the
resumed run184 was active returned409 without creating a job. The original YAML
was checked byte for byte before restart of training. Run184 was started from
its own step142813 checkpoint and was observed processing all116606 captions
without an error; a requested/initializing resume is not proof of the next update.

The private depth evidence/candidates occupy19,889,868,136 physical bytes and
remain retained for owner review and possible continuation. Four owned isolated
frontend verification directories total638,789,520 physical bytes and are marked
`cleanup_proposed`; deletion is proposed after owner approval. The shared build
parent, installed dependencies and production resume artifacts remain protected.
No such deletion was performed.

All images, crops, generated latents, private weights, optimizer payloads,
cached conditions, probes and build outputs stay outside Git. Source files and
existing baselines are preserved. The ignored probe inventory tracks candidate
and atomic staging paths and measured storage; cleanup proposals do not delete
owner artifacts.
