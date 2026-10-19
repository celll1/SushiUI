# Analytical layer-removal compensation folded into existing weights

> MOSS extension: the dedicated branch adds its native FFN/gate port and CPU acceptance in [MOSS analytical folding](MOSS_IMAGE_DEPTH_LINEAR_2026_10.md). Full-weight GPU measurements below remain Anima-specific.

## Outcome and boundary

Native depth conversion now accepts `compensation: linear_fold`, in addition
to `neighbor` and `none`. Analytical compensation uses no backward pass or
optimizer. Its estimated maps are folded into existing MLP output projections;
the exported network has no extra compensation module, hook or matrix multiply.
The default compensation method remains `neighbor`, and the default held-out
relative RMS gate remains0.05.

Full-weight Anima evidence shows useful approximate preservation, including an
uncalibrated landscape prompt. It does **not** establish exact preservation:
portrait appearance/details still change, and neither repair satisfies the
default0.05 gate. The probe explicitly used0.10 for both repairs. This looser
comparison setting is not a production default or a reason to promote either
candidate automatically.

## Implementation

The common implementation is `backend/core/depth/linear.py`. Explicit ports
in `ports.py` declare the terminal projection and its native condition/time
gate for Anima, Qwen-Image2.1 and Krea2. Ming and Z-Image have nonlinear
normalization after the relevant projection, so this particular folding
contract refuses them. Their existing neighbor-compensation route is unchanged.
Native CNN U-Nets, multi-stream, video and audio architectures are not newly
claimed by this option.

For a retained projection output `z`, native channel gate `g`, and teacher
interval exit `y`, the corrected student exit is
`student_exit + g * (z Q C)`. An uncentered PCA of calibration projection
outputs supplies the orthonormal basis `Q`. FP64 channel-wise gated ridge
systems estimate `C` from the residual interval gap. The regularizer scales
with each channel's Gram diagonal; the additive transform's spectral norm
is capped after solving. Targets are never divided by gates. A zero gate is
therefore safe, though it cannot supply a correction through that channel.

With PyTorch's Linear convention, folding writes
`W_new = W + C^T Q^T W`, and similarly transforms an existing bias. No new bias
is introduced. Anima's tested terminal projections have no bias. Its final
candidate changes exactly two existing weight tensors: target blocks14/15
`mlp.layer2.weight`, corresponding to original blocks14/16 around deleted15.
There are33,554,432 affected weight elements, with two rank128 coefficient maps
estimated during conversion; no additional inference parameters survive.

`linear_following: false` fits the first adjacent retained MLP. The default
`true` also fits a compatible following MLP against the teacher exit after
that block, consuming the already corrected student interval. Both solves
are closed-form and use the same fit prompts. Edits remain within an equal
native token-layout/width stage. Hybrid refiners, skip endpoints, and insertions
inside a fitting interval are refused. Only folded tensors are marked fitted
for optimizer/EMA reset; untouched states use the existing name mapping.

Capture/solver budgets, cancellation and model ownership use the common depth
conversion lifecycle. BF16 weight writeback uses stochastic rounding by default.
Teacher states are offline targets, not runtime inputs. API/OpenAPI/defaults
and frontend types/JSON controls expose the method, rank, ridge, norm cap,
token budget and optional following fold. Nonlinear fitting update counts and
LR are ignored for analytical and uncompensated conversion.

This is a gate-aware rank-limited adaptation, not an implementation-parity
claim about [ReplaceMe](https://arxiv.org/abs/2505.02819) or
[Ghosted Layers](https://arxiv.org/abs/2605.15491), whose evidence does not
establish Anima output preservation.

## Fixed comparison conditions

- Source: the previously verified133852-step R-free native64 clean-head
  candidate migrated from the80-channel checkpoint. SHA256:
  `c35c5f066b5f811f9bd7e791e7afe04db261a229f3fc5a3010e967cfa8e04511`.
- Anima TE/DiT, flat ssDiT,28 source blocks; remove original block15 for
  every deletion condition. No latent refiner or output R.
- Qwen2.1 VAE,64 channels, spatial compression16. Generated native diffusion
  state is `[1,64,1,64,64]` at1024 square pixels; patch2 gives N1024, D2048
  (the historical quarter-N layout). No N/D or VAE conversion is applied here.
- FP32 checkpoint weights, BF16 forward, TF32 off, native attention.
  Pure-noise Euler40, shift3, CFG3.5, empty negative prompt. Portrait
  seed611809507, landscape seed918273645. All face crops come from these
  complete generations, not from a single denoising step.
- Calibration:512 square pixels, latent32 square, N256, Euler20,
  seed611809507 plus prompt index;16 native evaluations per prompt.
  Fit keys are portrait, teacher-B, teacher-C. Landscape is excluded
  from fitting, including PCA, normal equations and both folded projections.
  Native CFG calls supply positive/null conditioning as actually sampled.
- Neighbor comparison reuses the exact accepted local256/global256,
  LR1e-6, neighbor-only candidate from the prior depth audit. Source,
  calibration recipe and candidate hashes are checked. Its ordinary-load
  generations are repeated alongside source and uncompensated deletion.
- Analytical conditions: rank128, ridge0.01, additive norm cap2,
  256 tokens per native interval call,2GiB CPU cache limit, zero SGD updates.
  Each fold uses12,288 sampled tokens. The uncapped norms5.1888 and3.6403
  are both reduced to2 before folding; this is a deliberate stability bound.

The full portrait/landscape prompt strings and all generation conditions
are printed on the matrix and retained in the private report. The landscape
generation uses a different seed and larger resolution than its held-out
calibration-trajectory evaluation. This is exploratory evidence on a very
small set, not a broad generalization benchmark or a blinded model-selection
test. No landscape data participates in parameter estimation.

## Measurements

| Method | Held-out native prediction RMS | Late stratum RMS | Student-owned held-out RMS | Portrait generated latent MSE | Landscape generated latent MSE |
|---|---:|---:|---:|---:|---:|
| No compensation |0.099876|0.120181|not measured|0.290458|0.094503|
| Neighbor repair |0.062674|0.072705|0.061069|0.128712|0.088837|
| Analytical, first MLP only |0.076645|0.090659|0.078299|0.227255|0.073846|
| Analytical, both MLPs |0.073219|0.085386|0.070245|0.156268|0.060391|

Native RMS measures fixed-teacher prediction error on captured states;
generated latent MSE measures the final full-chain sample against the source.
These are different tests and neither is a perceptual quality metric. The
two-MLP student's worst own-trajectory stratum is0.082238. Both analytical
conditions pass the explicit0.10 comparison gate, including own-trajectory
checks, and fail the unchanged0.05 default gate.

| Normalized RGB MAE against source | Portrait | Landscape |
|---|---:|---:|
| No compensation |0.112217|0.056632|
| Neighbor |0.052854|0.053542|
| Analytical, first MLP |0.092555|0.049293|
| Analytical, both MLPs |0.068899|0.046610|

The second fold improves both examples over the first fold. The final
analytical candidate is closest in the landscape comparison, while neighbor
repair preserves the portrait better. Visual inspection finds that analytical
folding reduces the gross ghosting of uncompensated deletion, but facial
proportions, hair and expression retain visible differences. Its landscape
keeps the overall composition, with local texture/structure changes. Claiming
detail-level or universal output preservation would overstate these results.

Final ordinary-load artifact SHA256:
`b676d07d1385486494934707047cd228c96944c88b6f921f0f4315c0d12efccd`.
Target native parameters:2,032,138,880. A checkpoint-level comparison verifies
677 surviving mapped parameter tensors (1,998,584,448 elements) bit-identical
to source; only the two declared MLP weights differ. Strict native reload
and the inference key set confirm that compensation adds no runtime module.
The final candidate remains separate from production.

## Verification and operations

- 65 CPU tests pass, with6 GPU-only cases skipped in that process. Coverage
  includes gated ridge algebra, exactly zero gates, spectral cap, FP32/BF16
  folding, native save/load, no optimizer invocation, untouched weights,
  same-stage U-Net execution, unsupported normalization refusal and API parity.
- 6 unstubbed CUDA tests pass separately for Anima/Qwen/Krea2 and FP32/BF16.
  These small native models are integration evidence; only Anima has full
  pretrained-weight generation acceptance in this audit.
- Changed backend files receive `py_compile` and real imports. CPU imports
  stub CUDA initialization triggers and assert that CUDA remains uninitialized.
  A sandbox-blocked API-event-loop test attempt was replaced by a permitted
  execution; the successful65-test result is the acceptance result.
- Final isolated frontend type-check has zero diagnostics and production
  build exits0. The initial sandbox symlink denial was retried with execution
  permission. Serving `.next` and dependencies are unchanged. Frontend source
  and API paths are reviewed; browser interaction is not claimed.

One normal-stop window covers the CUDA tests and both full-weight analytical
conditions. Run184 saves its own model/optimizer/state at143070. Its YAML is
checked unchanged before and after resume. Backend API changes are activated
through the supported self-restart endpoint; live schema returns the new
defaults. Run184 is restarted from its original143070-step checkpoint, without
selecting a depth candidate or changing its VAE, topology, dataset or LR.
It is observed processing captions with no reported error; initialization
progress alone does not prove a subsequent optimizer update.

Private evidence is under `outputs/audits/depth_linear_20261019/`:
`matrix_final.png` is the primary two-MLP comparison, `matrix.png` is the
first-MLP comparison. Full images, generated latents, cached conditions and
converted weights remain outside Git. No teacher image or its reconstruction
is included in the commit. Only source, tests and text documentation are staged.
The probe ledger retains the final candidate for owner review and separately
marks superseded candidate/build output for cleanup proposal; nothing is
deleted without owner authorization and a new dry run.
