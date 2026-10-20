# Original Anima: native-grid and narrow-fine-path overfit controls

Status: all six1000-update arms and the matched-input comparison completed
successfully. Every CFG1 arm passed one-image fine-detail memorization review.
Pristine run184 recovery passed new finite progress and full named-optimizer
restoration; the startup follow-up is stopped.

Owner requested28F/6F16C6F/2F24C2F and corresponding low-N DiT plus high-N CNN
controls, with stronger learning rates and the original28F memorization checked
first. The owner then explicitly stated adapter training was unnecessary.

The historical original-Anima trial generated only300-update images and lost
the unsaved later state during an external pause injection. It did not prove
fine-detail overfitting. This study uses cooperative boundary snapshots and
preserves raw states instead of selecting initialization as the final result.

## Source and scope

All six arms start from the same original pretrained Anima DiT and original
Qwen VAE16ch/stride8, without swap/bridge/R. Native normalized state is
`[1,16,1,128,128]` at1024square, patch2, D2048, F=N4096 and C=N1024. The image
source is the same previously audited general one-image teacher and fixed
caption, with a single Lanczos downscale and fixed posterior.

CNN controls use high-N width256 states: source28F becomes10F8C10F plus CNN8
at blocks10-17;6F16C6F adds CNN16 at6-21;2F24C2F adds CNN24 at2-25,0-based.
The latter two preserve their native grid schedules. Native DiT weights remain
inherited. CNN depths differ, so results are capacity comparisons rather than
fixed-cost causal estimates. U-Net uses common residual-delta avgpool/nearest
and adaptive skip; additional lightweight SDXL-like modules are not installed.

TE, LLM adapter and VAE are frozen. Only image DiT and new image paths train.
Each run asserts optimizer exclusion/absent LLM-adapter gradients and exact
conditioner state hashes before/after. The shared one-image probe defaults to
freezing the LLM adapter; `--train-llm-adapter` is retained solely for explicit
historical reproduction. Earlier original and swap controls did train this
adapter, which is a documented protocol difference.

Each primary run is1000 updates, BS1, fresh AdamW8bit, FP32 weights/BF16 compute,
nativeSDPA, TF32 off. BodyLR3e-5, fineLR9e-5,20-update warmup and cosine decay
to0.1peak. Per-parameter clip8/warmup20 followed by global norm1; all28 native
blocks checkpoint. Evaluation includes raw0/300/600/1000 pure T2I and separate
held-out-noise single-step denoising, before/after fixed VAE reconstructions,
full/face/clothing matrices, fine-path gradients/weight changes/child variation,
and native checkpoint reload. No dataset-wide initialization occurs in probes.

See `docs/decisions/ANIMA_NATIVE_MULTISCALE_OVERFIT_PROTOCOL.md` for exact seeds,
baseline-first visual review gate, provisional numeric criteria and limitations.
No teacher image, reconstruction, generation, crop, matrix, decodable latent,
weight, optimizer or inventory file belongs in Git.

## Verification and live state

Implementation78700b5fa. CPU30 combined checks plus one synthetic-render test
passed: all six true block-grid schedules, inherited source weights, fine-path
gradients and growth, frozen-conditioner optimizer exclusion/hash stability,
disjoint LR groups, native snapshot restoration and raw-update matrix labels.
Syntax and real imports passed without CUDA initialization. No frontend/API or
core runtime was changed, so there is no frontend build for this experiment.

The supervisor normally stopped production at148408, finite loss0.5607244372,
and hash-protected checkpoint/optimizer/state under its registered private
`production_source/`. Production params and sample configuration equal the
previous comparison's pre-stop snapshots. This also confirms that the previous
148151 production restart had progressed before the new authorized interruption.
The old startup monitor was paused and superseded, not reactivated.

One supervisor in exec session57460 owns preflight, first28F run, review gate,
the five remaining arms, consolidated matrices and pristine production restart.
Actual GPU preflight has completed three updates and reported exactly three
image parameter groups,1,956,405,248 trainable parameters, adapter0. Initial
sigma-wise evaluation matches the original-model prior control. The three-update
preflight completed successfully with the conditioner SHA256 identical before
and after: `0337ac043ace81e421172e70c72d9260a83d3f9d5ed4a96e094c7588e1a03726`.
The ordinary native reload prediction has MSE0 and max-absolute difference0.
Final weights share snapshot storage. Three update times were1.445/1.291/1.305s;
this short preflight is a wiring/freeze check, not an overfit or speed result.
The primary28F arm started from pristine original source after the preflight;
its updates do not inherit the preflight state.

## Original28F baseline result

The raw1000-update checkpoint completed with exit0 at2026-10-20T15:26UTC.
Pure-noise T2I used Euler40/shift3 and the fixed training caption. Neither
teacher pixels/latent nor teacher model output enters this generation path.
The following scores compare to the frozen original VAE reconstruction.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|39.722dB /0.99548|36.817dB /0.99199|39.909dB /0.99308|
|918273645|38.982dB /0.99544|36.510dB /0.99196|40.230dB /0.99329|

Actual full/face/clothing matrices at raw0/300/600/1000 were reviewed. At300,
pose and clothing were still inaccurate;600 recovered composition and detailed
patterns. At1000, both CFG1 seeds reproduced facial contours, hair strands and
the fine embroidered clothing pattern. The broad block artifacts motivating
the swap investigation are not apparent in these selected baseline regions.
These observations and both seeds' numeric results satisfy the provisional
baseline criterion. Supplementary CFG3.5 is slightly worse: full34.202dB,
face31.151dB, clothing35.357dB; no CFG dropout was used during training.

The conditioner hash remained exactly unchanged for all1000 updates; its
parameters were excluded from the optimizer and had no gradients. Frozen VAE
before/after pixel error0, original source hash unchanged, and ordinary native
checkpoint reload MSE/max-absolute error0. Mean measured update1.512s,
median1.503s, peak training allocated19.4785GiB. Timing excludes evaluation and
checkpoint I/O; this BS1 nativeSDPA probe is not a production speed benchmark.
Held-out-noise velocity MSE at sigma.25 fell from0.127682 to0.003215, separately
from the pure-T2I evidence. No best-state selection replaced the raw final state.

At2026-10-20T15:30UTC the local review decision allowed the supervisor to run
the remaining five already-requested controls. This demonstrates memorization
for one image under this original-codec protocol, not generalization or a
diagnosis of Qwen2.1 swap. CNN branches have different depths and parameter
counts; their comparisons will include those limits.

## 6F16C6F result

The second arm completed1000 raw updates with exit0 before the15:51UTC review.
Its actual block-grid record is sixN4096, sixteenN1024, sixN4096, allD2048.
No fine CNN is installed. Trainable count1,956,405,252 differs from28F only by
the four adaptive-skip scalars. Source, training noise stream and conditioner
hash agree with28F; the conditioner remained frozen, VAE pixel difference0,
source hash unchanged and ordinary native reload prediction difference0.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|37.207dB /0.99404|33.255dB /0.98844|40.790dB /0.99199|
|918273645|38.524dB /0.99473|35.950dB /0.99148|40.553dB /0.99215|

The full/face/clothing matrices were actually viewed. Facial outlines, hair
strands and fine embroidered clothing are reproduced at1000; the selected
regions lack broad block artifacts. Both CFG1 seeds satisfy the provisional
memorization criteria. Facial agreement is somewhat worse than28F. Clothing
PSNR is slightly higher but SSIM slightly lower, so this is not evidence of
better detail. Supplementary CFG3.5 scores full32.088dB, face29.979dB,
clothing34.126dB. Held-out-noise velocity MSE at sigma.25 is0.003819.

Mean update0.9409s, median0.9288s, training peak allocated19.4785GiB and
reserved19.5938GiB. Relative to28F mean1.5116s this is37.76% less update time
(1.607x throughput). Peak allocated is effectively unchanged with the same
weight/optimizer footprint and all-block checkpointing. These are BS1 probe
costs excluding evaluation/save I/O, not production batch4 speed measurements.

The conversion's initial pure-T2I columns are nearly flat, unlike original28F.
This native-grid pooling initialization did not preserve initial generation.
The arm establishes recovery and detail memorization after1000 supervised
updates; it must not be cited as an output-preserving conversion success.
The supervisor proceeded to2F24C2F from pristine original weights; remaining
CNN comparisons and pristine production restart are still pending.

## 2F24C2F result

The third arm completed1000 raw updates with exit0 before the16:11UTC review.
The recorded grid is twoN4096, twenty-fourN1024, twoN4096, D2048 throughout,
with the adaptive parent detail skip and no fine CNN. Trainable parameter count
is1,956,405,252, identical to6F16C6F. The fixed source and training-noise hashes
match28F; conditioner frozen/unchanged, VAE pixel difference0 and native ordinary
reload MSE/max-absolute difference0 all passed.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|36.799dB /0.99240|34.831dB /0.98737|37.573dB /0.98963|
|918273645|36.204dB /0.99224|33.236dB /0.98605|38.729dB /0.98977|

Actual full/face/clothing matrices show recovered composition, facial outlines
and embroidered clothing. Fine lines have modest residual discrepancies but
the selected regions do not show the broad block artifacts of concern. Both
CFG1 seeds pass the provisional numeric and visual criteria. Agreement with
28F is somewhat worse; this is not exact identity. Supplementary CFG3.5 scores
full31.304dB, face29.839dB, clothing33.041dB. Held-out-noise velocity MSE at
sigma.25 is0.006183, compared with28F0.003215 and6F16C6F0.003819.

Mean measured update0.6530s, median0.6418s, peak allocated19.4785GiB and
reserved19.6523GiB. Relative to28F, update time falls56.80% (2.315x throughput)
under this same BS1/SDPA/all-block-checkpoint protocol. Fixed image weights and
optimizer are unchanged in size, and measured peak allocation is essentially
unchanged. No batch4 or production-wide speed conclusion follows.

As in6F16C6F, conversion-initial pure T2I is nearly flat; this pooling
initialization failed output preservation. The trained result demonstrates
one-image recovery with fine native layers and a high-resolution skip still
present. It does not prove adequacy of all-low-N networks or of swapped VAE
states. Three CNN arms remain; the supervisor is running28f_cnn8. Production
recovery remains pending until all probe children finish.

## 28F-derived low-N DiT plus fine CNN8 result

The fourth arm, profile28f_cnn8, completed1000 raw updates with exit0 before
the16:31UTC review. This is10F8C10F, with high-N width256 CNN at blocks10-17
(0-based), not28 native fine blocks plus an unrelated CNN. Native D2048 blocks
runN1024 in that interval while the fine branch remainsN4096. Added image-path
parameters23,083,008 bring the trainable total to1,979,488,260, approximately
1.18% above28F. Fine-path LR9e-5 versus native-DiT3e-5 follows the shared protocol.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|39.394dB /0.99542|36.715dB /0.99202|37.664dB /0.99150|
|918273645|38.202dB /0.99541|35.139dB /0.99190|37.576dB /0.99224|

Actual full/face/clothing matrices show fine facial lines and embroidered
clothing at1000 without broad block artifacts in the selected regions. Both
CFG1 seeds satisfy the provisional criteria. Clothing PSNR is below28F despite
good visual pattern reproduction; do not call this a CNN quality improvement.
The initial converted generation is visibly degraded, so this result is again
learned recovery, not successful initial output preservation. Supplementary
CFG3.5 scores full34.033dB, face31.618dB, clothing34.792dB. Held-out-noise
velocity MSE at sigma.25 is0.003133.

Mean update1.2706s, median1.2564s, peak allocated19.7014GiB and
reserved19.8516GiB. Update time is15.95% below28F; the allocated peak increases
by0.223GiB. These costs reflect both eight coarsened native blocks and the
new CNN; there is no matched10F8C10F-without-CNN arm in this six-cell study.

The added path is trained, rather than remaining at its zero-output start.
At update1 only zero-initialized conv2/feedback roles receive nonzero gradients;
after the warmup, all recorded role aggregates receive finite nonzero gradients.
At1000 the aggregated L2 weight changes from initialization are:

| Role | L2 weight change |
|---|---:|
|encoder|0.44038|
|decoder projection|1.02117|
|normalization|0.61282|
|conv1|0.02725|
|condition|0.01732|
|coarse-state projection|1.88653|
|conv2|1.55582|
|feedback|2.82790|

Here decoder means the fine-CNN-to-native-hidden projection, not the frozen VAE
decoder. Its sigma.25 output RMS changes0 to0.08875; the component remaining
after subtracting each2x2-cell mean has RMS0.06027. First/last selected conv2
outputs have nonzero within-cell difference RMS0.01388/0.01995. Thus the fine
output is not four identical child features. These observations establish
gradient flow, parameter growth and spatial variation, not causal responsibility
for reconstructed detail without an ablation. Conditioner/source/noise hash
checks passed, VAE difference0 and ordinary native checkpoint reload difference0.
The supervisor advanced to6f16c6f_cnn16; two CNN arms and production recovery
remain pending.

## 6F16C6F plus fine CNN16 result

The fifth arm completed1000 raw updates with exit0 at the16:51UTC review.
The native grid matches its CNN-free6F16C6F control, with high-N width256 CNN
on blocks6-21. Added parameters45,117,440 produce total2,001,522,692 trainable
image parameters,2.31% above the CNN-free control. The fixed source/noise hashes,
frozen conditioner, unchanged VAE and native reload difference0 all passed.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|38.563dB /0.99501|34.653dB /0.99084|38.694dB /0.99230|
|918273645|38.258dB /0.99493|35.856dB /0.99185|41.096dB /0.99261|

Actual full/face/clothing matrices show detailed faces and embroidered clothing;
both CFG1 seeds meet the provisional memorization criteria. Compared with the
same-grid CNN-free arm, PSNR changes are mixed across seed and region. SSIM
increases slightly in all six CFG1 region/seed comparisons, but this one-image,
one-training-seed experiment does not establish a reliable CNN quality benefit.
Initial generation is again nearly flat because the native pooling conversion
did not preserve original generation. Supplementary CFG3.5 scores full33.215dB,
face30.674dB, clothing34.296dB. Sigma.25 held-out-noise velocity MSE0.003826 is
essentially the same as the CNN-free0.003819.

Mean update1.0244s, median1.0046s, peak allocated19.9179GiB and
reserved20.1074GiB. The same-grid CNN-free mean is0.9409s: CNN16 adds8.88%
update time and0.439GiB peak allocation. Relative to28F, update time remains
32.23% lower under the same BS1/SDPA protocol. No inference speed or production
batch4 performance was measured by these training timings.

All recorded fine-path role aggregates receive nonzero gradients after warmup.
L2 changes from initialization at1000 are encoder0.45893, output projection
1.18131, normalization0.68313, conv1=0.11121, condition0.07200, coarse projection
3.86868, conv2=2.61679 and feedback5.30169. At sigma.25 the fine-to-hidden
projection RMS grows0 to0.26878; within2x2-cell difference RMS is0.16744.
First/last selected conv2 difference RMS0.04038/0.01917 also confirms spatially
varying learned residuals. These are evidence of an active trained path, not
an ablation demonstrating that this path causes the reproduced fine detail.
Only2F24C2F plus CNN24 and pristine production recovery remain pending.

## 2F24C2F plus fine CNN24 result

The last arm completed1000 raw updates with exit0 before the17:11UTC review.
Its native grid matches the CNN-free2F24C2F arm, plus high-N width256 CNN on
blocks2-25. Added image parameters67,151,872 produce total2,023,557,124
trainable parameters,3.43% above the CNN-free control. Source/noise/conditioner
hash checks, frozen VAE pixel difference0 and ordinary native reload difference0
all passed, as for the other five arms.

| CFG1 seed | Full PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM |
|---|---|---|---|
|611809507|34.885dB /0.98980|31.256dB /0.97850|38.240dB /0.98682|
|918273645|36.008dB /0.99066|33.304dB /0.98258|38.504dB /0.98761|

Actual full/face/clothing matrices were viewed. Fine clothing patterns remain
legible and facial detail is recovered without the broad block artifacts of
concern in the selected regions. Both CFG1 seeds pass provisional criteria,
although face/full-image agreement is generally worse than the CNN-free
2F24C2F arm. Clothing PSNR changes have mixed signs; SSIM is lower for all six
CFG1 region/seed comparisons. This is not evidence of a CNN quality benefit.
Supplementary CFG3.5 scores full29.894dB, face27.090dB, clothing31.257dB and
is outside the primary CFG1 acceptance condition. Sigma.25 held-out-noise
velocity MSE is0.005988, versus the CNN-free0.006183.

Mean update0.8184s, median0.7514s, peak allocated20.1291GiB and
reserved20.3652GiB. Mean update time increases25.34% against the same-grid
CNN-free control and remains45.86% below28F. Recorded time dispersion is not
eliminated by this single sequential run. All fine-path role aggregates have
nonzero gradients at1000; L2 changes are encoder0.47395, output projection
0.98122, normalization0.92884, conv1=0.19533, condition0.12060, coarse projection
4.78026, conv2=3.65115, feedback6.02560. The fine-to-hidden output at sigma.25
has RMS0.27219 and within2x2-cell difference RMS0.19062, from zero output at
initialization. First/last selected conv2 difference RMS is0.02942/0.03183.
This proves an active spatially varying learned path, not its causal quality
benefit. Conversion-initial generation remains degraded, as in other pooled arms.

## Completed comparison and limits

The supervisor reports eight child stages with exit0: GPU preflight, six arms,
and consolidated comparison. The comparison independently asserts bit-identical
stored training clean/encoded latent tensors and conditional/unconditional
text tensors, matched full training noise streams and unchanged conditioner.
All three consolidated matrices were actually viewed. Raw1000 final states
are used throughout; no initial or best-state replacement occurred.

| Architecture | Trainable image params | Mean update | Peak allocated/reserved GiB |
|---|---:|---:|---:|
|28F|1,956,405,248|1.512s|19.4785 /19.5820|
|6F16C6F|1,956,405,252|0.941s|19.4785 /19.5938|
|2F24C2F|1,956,405,252|0.653s|19.4785 /19.6523|
|10F8C10F +CNN8|1,979,488,260|1.271s|19.7014 /19.8516|
|6F16C6F +CNN16|2,001,522,692|1.024s|19.9179 /20.1074|
|2F24C2F +CNN24|2,023,557,124|0.818s|20.1291 /20.3652|

All six can memorize this image under the stated1000-update protocol. The
front/back fine paths and high-resolution skip remain available in pooled
arms, so these results do not establish adequacy of all-low-N architectures.
No consistent CNN quality advantage appears in the two matched-grid pairs;
CNN increases compute and memory and demonstrably learns spatial residuals.
This is one image and one training seed, with two primary generation seeds,
not a generalization or VAE-swap diagnosis. No swapped VAE was used here.
The pooled initialization failed original generation preservation and must not
be promoted as a successful output-preserving conversion. BS1/nativeSDPA
training costs exclude evaluation/snapshot I/O; inference speed, forward MACs
and production batch4 throughput were not measured by this study.

## Native initialization contract follow-up,2026-10-21

The owner's concern about failed original-Anima output preservation prompted a
CPU-only source/artifact audit. Production was neither stopped nor changed;
no new GPU generation or training was started. This experiment deliberately
tested capacity from an uncalibrated pooled structure, not a calibrated
output-preserving conversion. Learning recovery is not acceptance of that
initialization, and severe initial collapse is not excused by permitting an
approximation.

`examples/anima_multiscale_overfit_support.py:configure` installs independent
native-token pooling, parent-average RoPE and a residual detail skip. It does
not install token_lift, parent_grid or preserve_output, and performs no teacher
fitting or analytic compensation before update0 evaluation. Added CNN residuals
start zero, which preserves the already-pooled function, not the original28F
function. Zero-initialized SDXL-like additions have that same conditional scope.

Earlier successful Anima-Qwen parent-lift examples first duplicated native
low-N features and positions. Pooling complete groups of identical children
recovers their actual parent states. For the original model, the four native
children instead contain distinct features and positions. They cannot be
discarded and reconstructed by applying the same nonlinear DiT to their mean.
The current restoration is `h + R*(F_low(P*h)-P*h)`, whereP averages andR
broadcasts. The high-resolution input skip retains existing fine features;
it does not recover the missing fine-dependent updates of the original blocks.
The parent-lift equality only holds for the repeated-parent subspace with
matching copied position context. Pooling below that parent resolution also
loses that guarantee. See `VAE_SWAP_NATIVE_PARENT_20261017.md` and
`../guides/VAE_SWAP_SOURCE_GRID.md` for the already-scoped contract.

RoPE inspection shows that Anima stores raw rotary angles and pools those
angles. It is not averaging cosine/sine values and attenuating their amplitude.
That check does not make nonlinear attention commute with pooling. The prior
native-VAE control already failed zero-shot U-Net preservation, as documented
in `ANIMA_FRESH_SWAP_BLUR_20261017.md`; this limitation was not repaired by the
one-image experiment.

Saved update0 outputs permit direct measurement without occupying the GPU.
For the same stored clean latent, first held-out noise seed911001, sigma and
caption, velocity is reconstructed from the saved FP32 clean estimate. Its
per-noise MSE matches the original saved evaluator within FP32 roundoff.
Relative RMS below is `RMS(v_pooled-v_28F)/RMS(v_28F)`; these are single forwards
on normally noised teacher states, not a full pure-noise generation trajectory.

| Layout | Relative velocity RMS difference,sigma.25 | At sigma.0625 |
|---|---:|---:|
|6F16C6F|23.90%|35.46%|
|2F24C2F|47.47%|107.82%|

The saved initial pure-T2I images, compared to the original model's generation
at the same prompt/seed, score14.578/12.939dB for6F16C6F and14.558/12.613dB
for2F24C2F across the two CFG1 seeds. This is a material function change before
any optimizer update. It cannot be called output preservation because later
one-image training succeeds. These figures do not isolate the contribution of
each layer or prove the exact cause of the final trajectory collapse.

Five CPU regressions passed with no CUDA initialization: four real small-Anima
parent-lift dtype/refiner cases and one native gated-replay case. They recheck
the conditions under which equality is expected, not full pretrained-model
calibration quality. `gated_teacher_v1` can preserve native output by replaying
the original full-N region, but its extra compute does not meet the goal of
immediate compute reduction. It is not enabled here or in production.

The next output-preserving native conversion needs offline matching of the
pooled interval/boundaries and, where needed, fine corrections or surrounding
weights against the frozen original function on identical `(x_t,t,text)`.
Teacher outputs may be calibration targets only; no teacher replay or clean
reference should remain as a runtime input. A possible analytic initializer
must be judged with held-out prompts, timestep ranges and full generated
trajectories, not only hidden-state MSE. If that check fails, reject the
conversion instead of calling later recovery preserved output. This is a
proposed calibration direction, not an implemented or GPU-verified repair.
Private evidence is `initialization_audit/report.json` and `cpu_contracts.log`
under the existing registered experiment root; it contains scalar comparisons
only and no new image/latent/weight artifact.

## Production recovery boundary

All GPU children exited before the supervisor checked original/copy source
hashes and exact run params/sample invariants and requested original148408/latest
once at2026-10-20T17:09:28UTC. Probe weights were excluded. At17:13UTC API status
was running/initializing, still148408 with old loss0.5607244372; captions were
116606/116606. Live params and sample configuration exactly match pre-stop
snapshots. The latest log names the original148408 checkpoint and token_grid24
indices0-17/22-27. At that snapshot, optimizer restore and a new finite update
were not yet verified, so the study did not claim production recovery complete.

At2026-10-20T17:38UTC, API top-level status was training at148585 with new
finite loss0.5644621849 and LR7.5e-7. The latest log confirms the original
148408 training state and **757 optimizer tensors restored,0 start fresh**.
Live params and sample remain exactly equal to their pre-stop snapshots.
The original token_grid24 mask0-17/22-27 is unchanged. CPU source-header checks
confirm80ch native DiT IO, the64ch/stride16 Qwen2.1 target, paired spatial
bridge weights and estimated_residual_v1 output R. The original N-preserved
6F16C6F+SDXL-like+adaptive_parent_v1 remains installed; latent_refiner is off.
Production adapter training is unchanged from before; only the private six-arm
study froze that conditioner. Recovery acceptance is complete and no candidate
or probe update was promoted.

Scheduler warnings reported a temporary3799625 target during restoration,
then final3886881 total steps versus prior3886882. The scheduler reports
continuous remapping; observed LR remains7.5e-7 and no run parameter changed.
This record does not claim a bit-identical future batch/scheduler trajectory.
No further GPU validation, setting change or duplicate lifecycle action occurred.

Private evidence root `outputs/audits/native_multiscale_overfit_20261020` and
its production source were registered before creation. Snapshots500/1000 retain
weights/optimizer/RNG; the final weight name shares the final snapshot's physical
storage by hardlink. Capacity budget is approximately170GiB including controls,
preflight and production backup. Do not sum parent and child ledger entries.
Raw1000 final model/optimizer states and the protected production148408 source
remain available for owner review and rollback. The post-suite inventory refresh
measured164.6585GiB physical for the root, including its protected production
source13.0417GiB; these overlapping ledger entries must not be added together.
After production acceptance,15 preflight/intermediate500 filenames were marked
cleanup_proposed, with87,201,787,904 unique allocated bytes (81.2130GiB).
The two preflight model hardlink names count once. Every final1000 model alias,
its snapshot and resumable optimizer state, source/config/report and production
backup is excluded. No deletion occurred; owner authorization and a fresh
dependency/path dry run remain mandatory. The absolute-path proposal and
hardlink-aware measurement are retained only in the ignored local inventory.

The bounded follow-up `original-anima-multiscale-overfit-and-resume` was paused
after accepted new progress and full optimizer restoration. No older monitor
was reactivated. All requested experiment and production recovery work is complete.
