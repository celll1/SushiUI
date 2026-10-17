# MOSS normalized-latent regularization acceptance

Updated2026-10-17, dedicated `codex/moss-image` branch. This ports the existing
SushiUI SNR/Energy penalties; no paper benchmark or image-quality improvement is
claimed. Decoder-domain crop loss and latent diagnostics are separate features.

## Shipped option table

| Existing control | MOSS contract |
|---|---|
| `regularization_type` | null/empty/none disables; snr, energy or both selects terms |
| `snr_regularization_weight` | Finite nonnegative weight; zero bypasses construction |
| `snr_timestep_adaptive` | Boolean; multiply each penalty by1-sigma |
| `snr_penalty_mode` | relu or abs of latent-statistic difference |
| `energy_regularization_weight` | Finite nonnegative weight; zero bypasses construction |
| `energy_timestep_adaptive` | Boolean; multiply each penalty by1-sigma |
| `energy_penalty_mode` | abs norm-ratio deviation or under-only penalty |
| `energy_normalize_by_pixels` | Boolean; divide norm by sqrt(element count) |

Defaults remain unchanged and come from `param_defaults.py` in API models,
YAML generation, MOSS setup and frontend fallback values. Nonzero default
weights alone never enable a term. MOSS active-option validation runs before
component loading, including direct trainer construction. Unknown types/modes,
nonfinite/negative weights and invalid boolean configuration values are refused.
Inactive sub-options do not construct a loss. Other architectures retain their
existing regularization selection/method boundaries.

Direct LoRA/Full/ReLoRA/Control construction shares MOSS setup. The three generic
runner setup sites dispatch to that setup for MOSS; prepared Control obtains it
through component loading. Public ASGI create/read/edit and real YAML preparation
cover all four methods and all three active selections. Training UI checkboxes
now update MOSS's explicit selection and weights together, preserving the other
selected term and custom nonzero weights. An explicit selection field also makes
the legacy runner selection visible. Switching away from MOSS with `both`
retains the saved selection but blocks submission until the user selects a
supported term; it does not silently drop the combined loss. Edit/preset restoration retains null,
none/snr/energy/both, zeros and false flags. The outgoing form explicitly writes
`regularization_type`; common pass-through writes the other seven fields.

## Tensor semantics and numerical limits

Recover `x0 = noisy - sigma*prediction` with the native flow sign, retaining its
graph whenever either regularizer is present, even at reconstruction weight0.
The model receives time1000*sigma; penalties receive unit noise fraction sigma.
Undo the model's outer2x2 packing before channel-wise spatial moments. Keeping
phase channels separate would compute a different SNR statistic. These tensors
remain in the normalized training domain; no codec denormalization or VAE decode
occurs. Restored parent/hybrid and swapped codecs use their declared external
grid and retain the existing method restrictions.

SNR is the shared latent-moment statistic, not a measurement of separately known
signal/noise components: with P=mean(x^2), V=mean_channel(unbiased spatial
variance), it is10*log10(P/(V+1e-8)+1e-8). Apply relu or abs to the predicted-minus-
target statistic. Energy uses E=norm(x), optionally normalized by sqrt(N), and
penalizes E_pred/(E_target+1e-8) relative to1. Optional timestep adaptation uses
1-sigma. Computation and recovered latents are FP32. This does not establish that
penalizing these moments improves MOSS images or prevents overfitting.

Add the weighted penalties after flow/guidance/reconstruction mixing and before
optional crop decode. Existing per-item/concept flow reports retain their old
meaning; `snr_regularization_loss` and `energy_regularization_loss` record the
weighted scalar terms separately. Native Control's unused-option reporting now
recognizes the actual MOSS consumer. Default and zero-weight paths retain native
outputs exactly. No additional VAE residency is required by these penalties.

A zero-energy probe exposed an existing shared bug: sqrt(sum(x^2)) returned a
finite loss but NaN gradients at an all-zero prediction. `EnergyRegularizationLoss`
now uses `torch.linalg.vector_norm`, giving the finite zero subgradient while
preserving the norm objective elsewhere. Four abs/under and normalized/raw
boundary cases are tested on CPU and CUDA. No training tolerance was widened.

## Evidence

Independent manual formulas compare total loss and every model gradient for24
SNR/Energy/both, adaptive/static, mode/normalization and reconstruction0/0.3
combinations. Additional cases cover disabled/zero weights, invalid options,
combined crop loss, API/YAML persistence and positive metric emission during real
training. Native/parent Full and LoRA, swapped Full and native/parent Control
continuation exercise ordinary and MNT2/GAS4 paths as applicable.

Actual RTX6000 Ada CUDA on final norm implementation:

| Scope | Result | Peak allocated |
|---|---|---|
| Independent objectives/all-model gradients plus four zero-norm boundaries |28 passed;13.969s total|29,481,472 bytes|
| Mutable native/packed/parent/hybrid/swapped Full/LoRA/ReLoRA/Control preview/save/resume |8 passed;24.344s total|43,238,400 bytes|

Final-source focused CPU verification passed199 tests (16 CUDA cases skipped)
in89.34s. Broad regression passed1862 tests and6 subtests (114 skipped) in445.92s.
That broad run started before the final zero-energy repair; the later numerical
change is covered by final-source CPU/GPU and official-weight reruns. Final
routing/configuration/default-parity checks passed18, proving all eight OpenAPI
and Pydantic defaults equal the SSOT. CPU/static receipt（非公開証跡）.
Shared routing/configuration checks passed65, with27 historical
comparisons skipped because commit `095206c0` is absent and32 integration cases
deselected from that narrower shared run. The suites overlap.

Official packed SFT DiT + shared packed Qwen + native VAE also completed two
rank4 LoRA updates at512px with seed17, AdamW, BF16 model precision, checkpointing
and both penalties enabled. SNR weight0.1/abs and Energy weight0.05/abs use adaptive
weighting. The final norm implementation took68.047s, peak allocated
9,933,031,936 bytes; all84 joint-block checkpoint calls completed. Weighted SNR
terms were0.0029149435 and0.0035373122; Energy terms were0.0026988948 and0.0026811282.
The frozen DiT hash stayed
`60516d41b9443bead40c3ac4eee75f4c902ab64a0e7137251cf3a51c823c6c23`;
the frozen VAE hash stayed
`0f7c23d4f709f18b25ad6cfdf76c6099fe5a66f0b08f3c2bb468846e19eae9e8`.
The adapter is39,035,388 bytes. No sample image was requested. This is integration
and finite-loss acceptance, not convergence or generated-image quality.

Receipts: CUDA objective/boundaries（非公開証跡）,
CUDA mutable continuation（非公開証跡）,
official training（非公開証跡）.

All CUDA probes check owner generation/training idle before and after and run in
standalone processes. Shared legacy SNR/Energy routing and configuration tests
are verified separately, including updated mock aliases/config for the current
Z-Image training contract. CPU checks compile changed Python, really import API
and trainer modules with CUDA triggers stubbed, and assert CUDA uninitialized.

Frontend static review covers defaults, both-checkbox state transitions, custom
weights, edit/preset restoration, outgoing request composition and the existing
training cancellation/error lifecycle. Ten helper tests and TSX syntax
transpilation pass. Owner build/type-check and live branch UI acceptance remain
pending. No backend/frontend server was started, stopped or restarted.

Main advanced to `4a5dfd4b`: its Anima-only refiner predicate permits native-outer-
grid residual/hybrid U-Nets and adjusts the Anima training preflight. It does not
change the shared MOSS U-Net runtime. MOSS still refuses `latent_refiner`; that
future port must honor the feature tap and parent-grid limitations identified
there. Main was inspected without modifying it.

REPA, reference conditioning/caches and latent diagnostics remain open, as do
broader official-weight quality/convergence and owner UI acceptance. The full
MOSS objective remains active.
