# CNN coarse-scale / optimizer-epsilon comparison

## Request and starting point

Compare current behavior, CNN epsilon only, coarse scale only and both from
identical saved weights, named optimizer moments, data, noise and timestep
schedule. Continue run185 during implementation/CPU checks, then use one GPU
window. Select a production profile only from measured stability and image
quality, not parameter movement alone. Preserve original resume evidence and
confirm real production updates after resumption. This branch builds on
`6b212af4a` (previous epsilon implementation; not yet in main when this plan was committed).

## Scope and shared component decision

Use the shared `core/rewiring/multiscale.py` FineResNet for Anima/MOSS only:
it couples a pooled 2x2 coarse DiT region to a narrow, retained fine CNN state.
Ordinary hybrid LocalCorrection/refiner CNNs do not have that coarse/fine sum;
they must reject this option instead of silently accepting it. No standalone
CNN-wide or output-residual scaling is implied. Existing epsilon scope remains
FP32 trainable multiscale CNN, ordinary AdamW/AdamW8bit, Full training, no swap
or multi-optimizer groups. MOSS receives shared CPU coverage; official-weight
MOSS GPU acceptance is outside this run185 comparison.

Expose nullable `multiscale_coarse_scale` in training defaults, OpenAPI,
Pydantic, YAML, presets/edit persistence and UI. Null inherits checkpoint scale.
Persist explicit scale in each multiscale region's topology metadata so
generation, reload and training samples execute the same function. Omitted
legacy scale means 1; legacy behavior/keys/parameter count must remain exact.
Use a shared topology scalar validator and installer; architecture ports keep
their existing identity/metadata handling. An explicit training override may
change only this execution scalar after admitting the original topology;
it must preserve every parameter identity and named optimizer moment. Other
resume topology edits remain refused. No silent moment reset or probe-weight
adoption. Validate snapshot/reload/metadata and checkpointed backward.

## Agent image-read boundary

Agent-operated real-data acceptance and visual inspection use only currently
verified rating:general images. Check current DB/API rating and source-path
identity BEFORE opening/decoding an image; reject missing or conflicting
sensitive/questionable/explicit metadata. Keep item IDs, rating proof and
verification time in the ignored manifest. This probe uses general-only data
for both fit and holdout; it does not change the owner's runtime dataset policy.
See HYBRID_UNET_SSDIT.md and VAE_SWAP_SAMPLING_METHOD.md for the pre-existing
boundary. This is an agent acceptance restriction, not a product rating filter.

The first CPU selection decoded80 unfiltered images before this check. No
model visual inspection occurred. Those pixels/manifests are superseded and
excluded from training/quality acceptance; incident evidence is retained.
Rebuild the comparison manifest from verified general items before proceeding.
Where no reusable real latents exist, freeze raw general pixels on CPU and
encode VAE/text once inside the later stopped GPU window, shared by all arms.

## CPU gates before stopping run185

1. Commit this plan before implementation. Register local evidence, GPU output
   and isolated build roots in the main ignored probe inventory before writes.
2. Test scale validation, omitted/1 exact parity, nonunit forward/gradient
   effects, fp32/bf16, checkpointing, metadata roundtrip and incompatible graphs.
3. Verify public defaults/contracts, YAML/JSON/preset/edit state, null clearing,
   unsupported-setting errors and both enabled/disabled paths.
4. py_compile and real backend imports with CUDA initialization blocked;
   focused regression suites, frontend contract tests/type/build with installed
   dependencies, no serving directory changes.
5. Build a fixed read-only dataset manifest from existing run185 caches.
   Split train/holdout by source image identity before selecting samples;
   never use the same image under different crop/cache keys across splits.
   Keep paths/captions only in ignored local evidence, publish hashes/counts.
   Prefer real cached data at the production resolution. If cache coverage
   prevents this, document the limitation before GPU work rather than substitute
   generated latents and claim production-quality evidence.

## One grouped GPU window

Protect fresh normal-stop checkpoint, optimizer, state, API params, sample
config and YAML before any trial. Stop exactly once; inspect live children
before allocating GPU. Keep failures and fix within this same idle window.

Predeclare four profiles: current (eps inherited, coarse 1), eps-only
(CNN eps 1e-10), coarse-only (coarse 0.01), combined (1e-10 and 0.01).
These are bounded candidate settings, not an exhaustive optimum search.
Same starting full model, full named optimizer, batches/noise/timesteps/LR,
precision/attention/checkpointing and clipping for all profiles. Target 128
updates/profile, batch4 at production-compatible resolution, all production
trainable parameters (expected942). Record any necessary resource reduction
as a scope change before interpreting results. Reset all trained parameters
and moments between profiles; never continue one candidate into another.

Measure per-step loss, finite gradients/moments/weights, clip norm/frequency,
CNN LayerNorm/conv updates, activation branch RMS and residual visibility,
time and VRAM. Evaluate the same heldout noise fixtures before training and at
fixed intervals, separate training from validation. Save complete small-table
metrics and candidate checkpoint/optimizer payloads with source/profile hashes.
Check reload and named continuation without requiring fresh CUDA gradients to
be bitwise deterministic (previous audit explicitly found nondeterminism).

Generate fixed prompts/seeds with original sampling settings before and after
each arm; decode and visually inspect actual PNGs side by side. Record source
image changes, artifacts/blank/nonfinite output and prompt adherence. Paired
heldout denoising loss is a stability/generalization proxy, not an aesthetic
quality score. A short trial cannot establish long-term convergence or a
universal optimum. Prefer the least invasive profile when differences are
within noise; select current if alternatives lack convincing evidence.

## Adoption and completion

Record the selection and exact settings before production changes. If a new
profile is accepted, retain the original production checkpoint/moments and
change only the selected explicit options; do not adopt probe-trained weights,
probe data/sampler settings or arbitrary configuration. Check latest main
compatibility, retain concurrent owner edits, and publish required code safely
before an API-only backend restart during this stopped window if needed.
Existing image pipeline model restoration must not race a load request.

Resume once from the protected production checkpoint with the selected profile
(possibly unchanged), then prove >=2 new steps, finite loss,942 restored/0fresh
named states, correct optimizer source and intended-only params/YAML diffs;
sample config and all unrelated settings remain unchanged. Keep responsibility
until this is observed. No duplicate POST after an accepted/unknown request.
Write final Japanese audit/data, shared-vs-specific implementation rationale,
quality limits and selection, commit with agent trailer. Refresh inventory;
retain source/config/logs/PNGs/resume evidence and propose cache cleanup only.

## Predeclared bounded selection gate

After four128-update arms, compare paired holdout losses per image (four sigma
fixtures per image) and each dataset; report paired bootstrap uncertainty by
image, not by treating four noises as independent images. A candidate is
noninferior only if the upper95% paired relative-loss interval is below+1%,
all losses/gradients/moments/weights remain finite, clipping does not show a
large sustained new spike, and matched generated panels have no observed new
artifact or prompt-adherence regression. Use restored input-side updates as
an additional mechanism benefit, never as an image-quality score. If several
profiles meet those gates with no convincing image/holdout difference, prefer
epsilon-only over a forward-changing scale profile when it corrects the
observed update disappearance. If no candidate has that supported benefit,
retain current. This selects a conservative short-trial profile, not a global
or long-term optimum. Do not adopt any candidate's trained weights.

## Execution record

Plan committed before implementation as `caea6b9f3`. Completed CPU190 and UI87,
type-check/build, four128-update full-model arms at1024 and canonical reload
quality24PNGs at1472x896/40steps/CFG3.5. Formal training uses code`340a51d2b`;
canonical recovery uses`dcb5e608d`. All harness failures, precision supersession,
metadata packaging correction and original general-filter incident are retained
in the [audit](../audits/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.md). Failed/partial trials are excluded from adoption.
The valid8 source quality images were hash/recipe checked rather than repeated.

Selected **epsilon**, with only the selected explicit options
applied to original step63724 source weights/moments. Actual step
**63726**, finite loss,942restored/0fresh and unchanged
sample/unrelated configuration are verified. Global defaults remainnull;
long-run convergence, all production aspect buckets and MOSS official-weight
GPU quality remain outside this bounded acceptance.
