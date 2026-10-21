# Fresh swap capacity: setup and calibration audit, 2026-10-21

Scope: current C_after64/R-free Anima-to-Qwen2.1 swap at fullN4096 versus lowN1024,
using the matched original-Anima one-image protocol. Production remains stopped;
no experimental weight/configuration is promoted. See
`docs/decisions/ANIMA_FRESH_SWAP_CAPACITY_PROTOCOL.md` for acceptance and continuation.

## Completed implementation checks

The probe now creates the current production swap from the same original Anima
source instead of relying on an old80ch checkpoint. It uses actual FP32 parameters
after loading, BF16 compute, frozen TE/LLM adapter/VAE, and correctly labels native
clean-head training loss. Metadata carries the target IO, topology and head for
ordinary native reload. Final native weights share the last snapshot's storage;
optimizer/RNG states remain private. Pure-T2I generations are evaluated at0/300/
600/1000, with separate full/face/clothing metrics against the target VAE.

The real full-N GPU preflight completed one raw update with finite forward/backward,
100% parameter-count gradient presence, all28 blocks atN4096, no outputR, and normal
native-reload prediction MSE/maxabs0. Frozen conditioner hash before/after:
`0337ac043ace81e421172e70c72d9260a83d3f9d5ed4a96e094c7588e1a03726`.
The warmup LR at that first update was0: this is a path/save/gradient check, not
evidence of actual optimizer learning or memorization. The full arms exercise
nonzero updates. The initialization uses one private audited image at five noise
levels,5120 patch rows; this is separate from1000 optimizer updates.

Output-calibration audit found that disabling U-Net pooling cannot undo deleted
layers or replaced attention. The shared independent-source route now explicitly
declares physical output coordinates/head, refuses writable source aliases, caches
references offline and rolls candidate weights back on rejection. The existing
depth/operator fitting paths already retain the original teacher. Their boundaries
and all13 rewiring port checks are documented in
`docs/guides/ARCHITECTURE_OUTPUT_CALIBRATION.md`.

An additional integration gap prevented generic parent-grid IO from running narrow
high-N CNN regions. The residual runtime now transports timestep conditioning and
detail checkpoint flags through the parent recursion; image-only2D parent regions
are accepted, while temporal-only grids remain refused. Small-model tests check
initial output equality, actual coarse/fine grids, fine-path gradients and
checkpoint execution. This does not establish GPU quality after compression.

Validation: syntax and real imports completed with CUDA creation stubbed. A combined
calibration/native/depth/analytic-fold/operator run passed116 CPU tests,6 GPU-only
conditions skipped. Parent/hybrid/multiscale coverage passed73 tests. The final
fresh-probe/renderer/structure/multiscale selection passed37 tests. Suites overlap;
these counts must not be summed as unique coverage. An earlier snapshot test failed
because safetensors could not write the sandbox's default temporary location;
rerunning inside the registered private output root passed. Source/frontend API
fields were not added; the shared calibration entry is a Python primitive. Existing
frontend package-hash changes are outside this audit and remain untouched.

## Completed raw1000-update controls

Both GPU children and their supervisor completed exit0. All full/face/clothing
matrices were viewed: composition is reproduced, but faces, hair and clothing
retain coarse patches. Neither swap passes the PSNR28dB/SSIM0.90 gate. Their frozen
VAE reconstructions preserve fine details; before/after pixel difference is0.
Normal native reload prediction MSE/maxabs is0 for both models, frozen conditioner
hashes match exactly, and the supervisor verifies identical teacher pixels/latents,
contexts and sigma/noise streams between swap arms. Production params/sample are
unchanged and run184 remains stopped.

Ranges cover both primary CFG1 seeds against EACH frozen VAE reconstruction.
Original Anima uses native16ch/stride8 velocity training; swaps use64ch/stride16
clean-head training. Thus original-versus-swap also changes initialization/objective,
despite matching dtypes, schedule, image and raw1000 optimizer updates.

| Model | Full PSNR / SSIM | Face PSNR / SSIM | Clothing PSNR / SSIM | Raw gate |
|---|---|---|---|---|
| Original Anima N4096 |38.98–39.72 /0.9954–0.9955|36.51–36.82 /0.9920|39.91–40.23 /0.9931–0.9933|Pass|
| Swap N4096 |24.64–24.66 /0.8622–0.8623|21.90–21.96 /0.6712–0.6715|24.89 /0.7860–0.7866|Fail|
| Swap N1024 |24.38–24.39 /0.8515–0.8517|21.93–22.00 /0.6844–0.6862|27.48–27.49 /0.7976–0.7981|Fail|

N4096 brings little benefit in these raw controls; this is not a hard capacity
limit. Initial swap generations are visibly poor regular patterns. N4096's held-out
clean MSE is0.0170 at sigma0.0625 and0.0121 at sigma0.25. Its center head has full
row rank256, singular values0.0660–5.2866. Lift input/phase weights have changed
from zero; actual raw last-block child variation is0.000923 of feature RMS.

## Frozen-body supervised readout diagnostic

The entire raw1000 N4096 body, input mapping, output halos/bias, TE/LLM adapter and
VAE are fixed. Only center and timestep readout matrices are refitted by ridge
regression. Four phase-specific systems respect the2x2 lift's output-row selection;
each receives16384 rows from16 noisy teacher states (8sigmas x2 calibration noises).
Teacher clean is an OFFLINE regression target only. Evaluation is pure T2I from
different seeds, without any teacher/reference input, outputR or new module.

All three prespecified strengths pass both CFG1 seeds on every ROI. All matrices
were viewed: eyes, hair strands and fine clothing motifs reappear. This is a
separate supervised-calibration condition, NOT a retrospective raw1000 SGD pass.

| Ridge | Full PSNR / SSIM | Face PSNR / SSIM | Clothing PSNR / SSIM |
|---|---|---|---|
|0.01|33.33–33.34 /0.9750|29.39–29.46 /0.9311–0.9318|35.78–35.93 /0.9641–0.9648|
|0.001|38.65–38.66 /0.9916–0.9917|34.97–35.02 /0.9815–0.9817|41.26–41.43 /0.9893–0.9894|
|0.0001|39.60–39.64 /0.9936|36.65–36.68 /0.9884–0.9885|43.07–43.14 /0.9927–0.9928|

At ridge0.0001, held-out sigma0.0625 clean MSE falls from0.0170 to0.000260 without
a body update. Clean/velocity paths match the same actual noisy state with MSE0,
and the reloaded VAE reproduces the reference with pixel error0. The diagnostic
takes184.1seconds. This refutes an inability of this architecture/frozen feature
set to represent this image with a suitable readout. It does not prove ordinary
training had already learned semantic fine features: a high-dimensional positional
basis can support single-image memorization. Multi-image generalization and a
production remedy remain unverified. Supplementary CFG3.5 face PSNR26.75–27.50dB
does not meet the primary face threshold. No production candidate is promoted.

A native ridge0.001 candidate is saved separately; exact comparison finds only
`final_layer.linear.weight` and `vae_latent_bridge.output_time` changed. This strength
passes with margin and uses smaller coefficient norm than0.0001. The separate300-update
continuation at peakLR3e-6, fresh optimizer and frozen conditioner completed exit0.
Its final raw state passes both CFG1 seeds and all ROIs; full/face/clothing matrices
were viewed and show preserved eyes, hair lines and clothing motifs. Full PSNR
39.35–39.36/SSIM0.9930–0.9931, face35.91–36.11/0.9861–0.9866, clothing42.24–42.36/
0.9916–0.9918. Supplementary CFG3.5 reaches full30.28, face28.00 and clothing32.87dB.
No initialized/best state replaces the final300-update model.

Native reload MSE/maxabs is0, VAE pixel difference0 and conditioner hash exact.
All three initial generation latents from the separately saved calibrated head
match the diagnostic with MSE0. Snapshot metadata and manifest report cumulative
1300 updates and the calibrated source overlay hash. The experiment's history is
1000 prior SGD updates +16 offline calibration states +300 additional updates;
ordinary raw1000 remains failed. This establishes one-image capacity and further
training retention with that bootstrap, not a production remedy or vanilla-SGD pass.

The same N1024 frozen-body readout diagnostic completed exit0 in72.1seconds. All
full/face/clothing matrices were viewed; all three strengths pass both primary
seeds. At ridge0.001, full PSNR37.01–37.03/SSIM0.9883, face34.52–34.57/0.9805–0.9808,
clothing39.55–39.67/0.9854–0.9856. Clean/velocity contract MSE0 and VAE pixel error0.
Thus both token layouts can reproduce this image's details with a fitted readout;
inadequate ordinary readout optimization deserves priority over a hard N-only
capacity explanation. No multi-image generalization is implied.

The real3-update CNN GPU preflight also completed exit0, ordinary reload MSE0,
conv2 weight delta0.03037 and feedback delta0.00481. Actual fine/coarse block grids
and frozen conditioner/VAE passed. Warmup update1 has LR0, so feedback gradient at
update2 is not required; by final update3 its weights have genuinely changed.
The next batch ran matched cold1000-update6F16C6F /6F16C6F+CNN256 controls.
Those controls start from the same original fresh-swap initializer as the primary
arms, not the memorized continuation. Their raw results and any subsequent identical
16-state readout fits are reported separately below. The batch completed with
production stopped; multi-image learning remains unverified.

## Cold compressed controls

The6F16C6F raw1000 arm completed exit0. All three final full/face/clothing
matrices were viewed. Composition returns, but face/hair/clothing retain block
artifacts and the fine-pattern gate fails for both primary seeds. It starts from
the same fresh swap initializer as the two flat controls, not their memorized
or readout-calibrated final. Actual block grids are6x4096,16x1024,6x4096 atD2048;
the topology uses residual delta pooling and adaptive_parent_v1, without a CNN.

| Raw1000 model | Full PSNR / SSIM | Face PSNR / SSIM | Clothing PSNR / SSIM | Gate |
|---|---|---|---|---|
|6F16C6F|24.078–24.082 /0.83535–0.83540|21.450–21.498 /0.64317–0.64357|26.309–26.359 /0.76878–0.76889|Fail|
|6F16C6F+CNN256|24.330–24.335 /0.83996–0.84003|21.809–21.817 /0.65036–0.65217|26.557–26.566 /0.76765–0.76790|Fail|

Frozen conditioner hash is exact, unchanged VAE pixel error0 and ordinary native
reload MSE/maxabs0. First-update gradient coverage is100%. This does not establish
fine-child differentiation; the later readout diagnostic records actual child
features separately. Median recorded update time from100 onward is0.9316seconds,
observed training allocated/reserved peaks19.6910/19.8398GiB. These are BS1
cached-conditioner/nativeSDPA probe observations, not productionBS4 benchmarks
or generation timing. The CNN raw1000 arm also completed exit0; all three final
matrices were viewed and still show distorted fine patterns. CNN gradients are
nonzero after warmup, including condition, encoder, decoder, conv1/2 and feedback.
At raw1000, aggregated conv2/feedback weight-change norms are1.6581/3.0219; this
is actual branch learning, but it did not make the raw control pass. Its native
reload MSE/maxabs is0 and frozen conditioner/VAE invariants also pass.

## Completed compressed readout controls

Both fixed-body compressed readout diagnostics completed exit0 with the same16
supervised states and three prespecified ridge strengths as the flat controls.
All full/face/clothing matrices were viewed. Both primary seeds pass every ROI
numerically for all three strengths; at0.001/0.0001, eyes, hair strands and fine
clothing borders/motifs visibly return. The0.01 result is softer. The following
comparison fixes ridge0.001; values are both-seed PSNR ranges/SSIM ranges.

| Raw1000 +16-state readout fit | Full | Face | Clothing |
|---|---|---|---|
|28F N4096|38.65–38.66 /0.9916–0.9917|34.97–35.02 /0.9815–0.9817|41.26–41.43 /0.9893–0.9894|
|28F N1024|37.01–37.03 /0.9883|34.52–34.57 /0.9805–0.9808|39.55–39.67 /0.9854–0.9856|
|6F16C6F|35.57–35.61 /0.9847–0.9848|32.86–32.89 /0.9714–0.9716|38.36–38.44 /0.9803–0.9806|
|6F16C6F+CNN256|36.26–36.29 /0.9863–0.9864|33.89–33.95 /0.9773–0.9780|38.57–38.62 /0.9814–0.9816|

Both compressed diagnostics have clean/velocity contract MSE0 and unchanged VAE
reconstruction pixel error0. These are additional supervised fits of two existing
readout tensors; the body and spatial halos remain fixed. Raw1000 failures are
preserved. Only flatN4096 received the subsequent300-update SGD stability test
and calibrated native-head save/reload acceptance. The compressed fitted heads
have generation/metric evidence but no equivalent post-fit SGD/native-candidate
acceptance. Supplementary CFG3.5 remains weaker: at ridge0.001, face PSNR is26.17
for U-Net and26.57 for CNN, below the primary face threshold. Pass claims are
restricted to the predeclared CFG1 tests, not all guidance settings.

Actual raw child-feature RMS difference divided by total feature RMS, measured
at the end of the held-out sweep (sigma0.95, noise911002), is0.08136% at the last
U-Net block and0.10857% with CNN; lift-output differences are5.9915%/5.8930%.
These are nonzero but small last-block differences. They neither prove semantic
feature disentanglement nor that the CNN caused the calibrated success; phase
specific readouts and a high-dimensional positional basis can memorize one image.

## Cost and final acceptance boundary

The table uses median adjacent training-record wall intervals after update100
for all conditions. Occasional save/evaluation intervals remain in this statistic;
the median avoids presenting total experiment time as pure optimizer time. Direct
update timers for the original/U-Net/CNN give1.5034/0.9316/0.9963seconds. The two
primary swap arms predate direct timer/training-peak instrumentation; their
missing memory entries are not inferred from a later arm or setup peak.

| Condition | Median record interval (s) | Training allocated / reserved peak (GiB) |
|---|---:|---:|
|Original native Anima28F|1.500|19.4785 /19.5820|
|Swap28F N4096|1.516|Not recorded|
|Swap28F N1024|0.532|Not recorded|
|Swap6F16C6F|0.937|19.6910 /19.8398|
|Swap6F16C6F+CNN256|1.000|20.1274 /20.3320|

This is BS1, cached conditioner, nativeSDPA and this1024-square overfit probe,
not a productionBS4 or generation benchmark. Whole-probe allocated peaks are
24.8577/24.8568/24.8573/25.1167GiB for fullN/lowN/U-Net/CNN respectively, but include
fresh swap setup/evaluation and are not substitutes for missing training peaks.
The narrow CNN is added beside the low-N DiT; it adds cost relative to U-Net alone.

All six stage2 GPU children and the supervisor exited0 by02:27:35UTC. The supervisor
verifies bit-identical swap teacher pixels/latents and training noise/sigma streams,
production params/sample unchanged and run184 still stopped. Consolidated raw
and fitted full/face/clothing matrices were rendered and actually viewed. The
original reference uses its own frozen native VAE; swap references use Qwen2.1.

The planned one-image study is complete: all four swap raw1000 controls fail fine
memorization, whereas each can represent this image with the supervised readout
bootstrap. This supports investigating output optimization/initialization before
asserting a hard N/D capacity limit. It does not isolate the cause of ordinary
optimization failure, establish multi-image learning or justify a production
change. The original velocity objective versus swapped clean objective remains
a confound. No candidate is promoted; run184 remains stopped153785. The scheduled
follow-up is stopped after recording these results.

## Why joint training has not reached the calibrated solution

The owner's follow-up asks whether joint body/head learning itself causes the
failure. The successful post-calibration300 updates argue against inevitable
destruction by joint training. Frozen-body readout success and raw1000 failure
identify an optimization gap for this image, but do not isolate its cause.

Read-only CPU comparison at ridge0.001 finds a substantial change in the center
readout, rather than simple gain suppression: fullN raw/fitted Frobenius norms
13.4197/20.9832, relative coefficient change1.4456 and flattened-weight cosine0.4333.
U-Net/CNN cosines are0.3744/0.3889, with relative changes1.7328/1.6867. These are
weight-space measurements, not feature-covariance condition numbers or proof of
any particular optimizer defect. No GPU work or production changes were added.

With fixed body features, head regression is a regularized linear least-squares
problem. Joint training also changes those features; correlated directions can
make local gradient updates slow while the ridge solve handles the full feature
covariance. Ill conditioning and feature drift are plausible, unmeasured causes.
Sparse norm logs consistently rank timestep/final-modulation weights above the
linear head; this alone cannot establish head gradient starvation, especially
with Adam's adaptive scaling. Actual head-update trajectories or controlled
head-only SGD are required before attributing the effect to clipping or LR.

Pure clean MSE also equals sigma-squared times velocity-equivalent MSE at positive
sigma under the tested conversion; its weighting differs from original Anima.
This algebra does not establish that objective choice caused the observed fine
artifacts. A matched frozen-body head-only SGD versus ridge control can separate
head optimization difficulty from joint feature drift before changing training.

## Artifact boundary

Fresh dry runs and process/path checks preceded owner-authorized deletion of15
completed isolated `.next` payloads, measured4.291269GiB. All source/configuration,
success reports/logs, live serving build and shared dependencies were preserved.
One historical payload without local success evidence was left for separate review.
No other session's artifacts were removed. The ignored shared ledger records
cleaned states and residual evidence. Current probe finals/optimizer/RNG and the
production recovery source remain required for acceptance and later comparisons.
No teacher images or reproductions, generated images, matrices, latent, weights,
optimizer states or inventory data are included in Git.

Final hardlink-aware root measurement is144.2722GiB, retained for owner review
and any chosen continuation. Two now-obsolete smoke optimizer states are separately
marked cleanup_proposed: N4096 one-update3.72165GiB and compact-CNN three-update
3.80758GiB, total7.52923GiB. Completed full1000-update native reload checks supersede
their resume purpose; smoke models/reports and all raw finals remain retained.
These child capacities are included in the root total, not additional usage. No
further files were deleted; any future deletion requires owner authorization and
a fresh manifest/path/process check.
