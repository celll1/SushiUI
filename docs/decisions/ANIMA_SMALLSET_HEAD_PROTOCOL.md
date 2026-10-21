# Native64 small-dataset head diagnosis

Owner refinement: prioritize memorization of ALL eight trained images. Fit the
same head jointly on all eight; unseen-image evaluation and four-image fitting
are deferred supplemental questions, not prerequisites or acceptance gates.
The already prepared four unseen caches may remain unused. This refinement
supersedes the initial optional split diagnostics.

Extend the fresh one-image study, not the legacy80 production checkpoint.
Production run184 remains stopped153785; private candidates are never promoted.
Use eight distinct, source-hash-deduplicated General images and four additional
folder-disjoint General images. Preserve the dataset caption processing used by
the earlier audited selection, without caption shuffle/dropout. Freeze the split
before encoding or training; source paths, captions and artwork remain ignored.

Train original Anima/native16 stride8 and fresh target64 stride16, R-free clean
Anima from the same original pretrained checkpoint. Both use flat28, N4096,
D2048, no U-Net/CNN/latent refiner. The swap uses the verified token-lift path.
Keep original native velocity loss and swap native clean loss explicit: the
original arm is a memorization/protocol control, not a matched-objective causal
test. Use the same eight images/captions and image/sigma schedule, FP32 master
weights, BF16 compute, FP32 VAE, native SDPA, TF32 off, fresh AdamW8bit,
peakLR3e-5, warmup20/cosine floor0.1, per-parameter clip8/global1. TE, Anima LLM
adapter and VAE are frozen, excluded from the optimizer, with exact hashes and
absent gradients checked. Cache one fixed posterior per image/codec, using one
aspect-preserving Lanczos downscale and padding, without upscaling.

Each arm uses4000 raw BS1 updates (500 exposures/image), saving raw2000/final
evaluations and a resumable final state. Every image visits all eight sigma bins;
do not accidentally bind an image to one bin through an eight-image cycle.
Evaluate pure T2I Euler40/shift3/CFG1 with the same two seeds and exact captions,
plus independent noisy-state evaluation at sigma0/.0625/.125/.25/.5/.75/.95.
Sigma0 has clean diagnostics only; never divide by zero. At1024, state is native
16x128x128 or64x64x64 while both hidden grids contain4096 tokens.

On the final raw swap body, fit the SAME phase-aware W0 and sigmaWt readout for
multiple images, freezing all remaining parameters, including input, spatial
halos, bias, norm and AdaLN. Primary ridge.001 is fixed from the earlier study;
.01/.0001 are sensitivity controls, not a held-out-selected winner.

1. Calibrate on all eight training images, evaluate all eight with independent
   noise and pure T2I. No image is excluded from this memorization target.
2. Compare W0-only against W0+sigmaWt at the primary ridge to isolate time-readout
   optimization. Teachers are offline regression targets only, never inference
   inputs. All phases share the same calibration images; no per-image head.

Report raw versus calibrated full/content/face/clothing PSNR/SSIM, high-frequency
latent errors, per-image and aggregate distributions, all conditions in matrices,
parameter/gradient/weight changes and normal native reload parity. Face/clothing
ROIs are fixed before training after reviewing a General-only contact sheet.
Use the prior28dB/.90 gate for all trained-image ROIs and both CFG1 seeds, alongside
actual fine-pattern inspection; passing some images is not an overall pass.
Preserve raw finals and do not substitute initialization or a selected best.

If raw original does not memorize, report the update-budget/protocol limitation
before drawing architecture conclusions. If shared head fitting repairs trained
images, that implicates readout optimization but does not establish a universal
head-capacity defect. Failure of a linear fit cannot by itself distinguish hidden
information loss, spatial readout restrictions, timestep coverage or head capacity.
No inference leak is introduced by fitting supervised weights offline.

Run one supervisor with persistent progress, failure and pause records. Pause at
an update boundary with weights/optimizer/RNG retained. Check API/GPU availability
before GPU children, without stopping another job or restarting servers. Register
all output paths and refresh the shared probe inventory at save boundaries.
Yield long waits to a verified scheduled follow-up; do not repeatedly poll.
Commit code/text only; no dataset images, reproductions, matrices, latents,
weights, optimizer or local inventory. No automatic cleanup or production resume.
