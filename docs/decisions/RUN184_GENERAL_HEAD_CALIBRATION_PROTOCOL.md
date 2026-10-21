# Run184 General-only readout generalization control

Use the protected153785 checkpoint, unchanged historical80ch velocity model,
bridge/noise residual, N-preserved6F16C6F+SDXL-like/adaptive skip and frozen
conditioner/VAE. This is not the fresh64ch clean-head one-image experiment.
Production remains stopped; no setting, source tensor or optimizer is modified.

Select64 calibration,12 validation and16 test images from run184 datasets with
an exact General rating tag, rejecting conflicting ratings. Freeze item IDs,
source/caption hashes and deterministic source-folder-disjoint splits, deduplicate
source hashes and record any unavailable original rating metadata. The test is
held out from calibration and ridge/model selection; images were part of the
production training dataset, so this is not unseen-training-image generalization.
Use each dataset's configured caption types and category order, with stochastic
shuffle/dropout disabled. A General tag authorizes selection but must not replace
a dataset's configured natural-language caption with tag conditioning.
Use one aspect-preserving downscale/letterbox to1024 square without upsampling,
the declared Qwen2.1 normalized64ch/stride16 latent and frozen posterior seeds.

Freeze all body/input/bridge/R/conditioner/VAE tensors. Fit only the existing
320x2048 final-layer weight. Compare whole80-channel and added-target64-only
head corrections (old16 rows fixed in the latter). For each frozen noisy input,
solve the fixed spatial output bridge's regularized right inverse for the
prediction residual, then regress the existing phase-specific head correction
on its actual features. This is an offline teacher-supervised fit; generation
receives noise/text only, with no new teacher, reference or inference module.
Record right-inverse residuals and verify cached-head replay against actual
forwards. An imperfect inverse cannot establish a head-capacity limit.

Calibration sigmas0.0625/0.25/0.5/0.875 use one noise per image. All are exactly
representable in BF16. Validation/test use
independent noises. Prespecify ridge0.1/0.01/0.001/0.0001 around the original head.
Select ridge using validation velocity MSE, with per-sigma regressions reported;
never select using test images or replace a failed fit with baseline and call it
success. Report clean MSE and latent high-frequency error beside velocity MSE.
Mask letterbox padding and boundary cells for scores; sample fit rows inside
the image content rather than learning predominantly the white padding.
Store compact calibration rows and frozen validation/test features in registered
ignored storage. Cached fixed-body evaluation is valid only after replay parity.

Compare baseline and selected heads on all16 test images and sigma strata. Use
paired per-image effects, not generation-to-teacher PSNR as a general T2I score.
Render annotated one-step sigma0.25 comparisons against teacher/VAE reconstruction
and pure-T2I fixed-seed general portrait/full-body prompts for the three previously
reviewed characters. Main CFG3.5 uses both seeds; supplementary CFG1 uses the first
seed to expose guidance-specific degradation. Text-to-image output quality requires actual image review;
denoising improvement alone is insufficient. State checkpoint, geometry, dtype,
head scope, calibration count and sampler in matrices. Verify native serialized
candidate reload, frozen tensors and source/config invariants before acceptance.

If linear fitting does not meaningfully improve held-out denoising and fine
generation, continue the authorized small nonlinear readout comparison using the
same frozen features/splits, counting its extra training separately. Linear
versus nonlinear outcomes identify candidates for investigation, not a proof
that the trunk contains all necessary semantic information. No candidate is
promoted. Use a quiet scheduled follow-up for long private GPU work and retain
all evidence outside Git; record results/limitations in an audit document.

The validation condition triggers that extra control: both selected linear fits
increase adjacent-latent-difference error despite lower overall MSE. Add four
phase-specific2048->128->64or80 SiLU residual MLPs to the validation-selected
linear head, with calibration-only fixed feature normalization and zero initial
output. Train only these extra head parameters for1000 FP32 AdamW updates at
peak1e-3, warmup20/cosinefloor0.1, weightdecay0.01 and gradientclip1. Match the same
offline spatial-preimage residual targets. Select among trained250/500/1000
states using validation velocity MSE only; preserve the raw final1000 and never
substitute the zero initializer. Test data is not used for model selection.
The nonlinear head is a private prototype, not a folded linear matrix or a
shipped production format. Verify actual-forward versus cached-feature parity
before pure-T2I comparisons at CFG1 and3.5 using the first seed. A negative result
for this bounded MLP/optimizer does not prove that the trunk lacks fine information.
