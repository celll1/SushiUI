# MOSS commitment front

MOSS now executes the four existing commitment controls. They retain their
server defaults: strength 0, near 0.35, far 0.80 and distance cap 32. A zero
strength constructs no front or anchor and leaves the base sampler unchanged.
The existing controls are now reachable through frontend types, schema-backed
numeric inputs, reset/active state and Form transport as well as REST.

## Native flow contract

The port operates on `clean = sample - flow_sigma * velocity` before SSC,
then BDR and B1. It does not change DiT evaluation count or encode/decode through
the VAE. Distance and low-pass units refer to the active normalized packed codec
grid, independent of the internal U-Net/Parent grid. Per-image distance maps use
Euclidean distance into the generated region and require a known/generated
boundary. With D=min(actual maximum distance, configured cap):

```
f = near + (far-near) * clamp(distance/D, 0, 1)
z = clamp((schedule_progress - f + 0.04)/0.08, 0, 1)
gate = repaint_mask * z*z*(3-2*z)
clean += strength * gate * (Gaussian_2(anchor) - Gaussian_2(clean))
```

The Gaussian is the existing replicate-padded separable kernel. Hard known
cells receive no correction. Only low-frequency content is nudged; high-frequency
residual remains free. Equal or reversed near/far values remain valid, with the
corresponding uniform or reversed temporal front. This is an experimental biased
continuity regularizer, not a claim of exact sampling or improved image quality.

After 10% schedule progress, the first new logical step captures the model's
pre-proximal clean estimate; later new logical steps update the anchor by
0.5*old + 0.5*current. B2 visits to earlier steps and additional Heun/DPM2/PRK
stages reuse the current anchor without advancing it. They do not restore an
older per-step anchor. Partial edits use the full grid clock; fixed-step edits
use their prepared active suffix, matching the existing B1/SSC clock.

The request-local anchor and maps are not installed on model modules or written
to checkpoints. Per-image prepared/applied state, effective distance extent,
anchor updates and application stages persist through HTTP, PNG and database
storage. Gallery receipts distinguish requested controls from actual application.
Passthrough and missing-boundary cases do no commitment work.

## UI and API

`param_defaults.py` remains the only default source. The frontend displays schema
values when saved preferences lack the new fields and sends only supplied values,
including explicit zero. The distance field supports fractional values without
an artificial upper limit. Controls honor generation cancellation state and
architecture capabilities; reset clears the four values back to schema defaults.
The capability boundary is SD1.5/SDXL/MOSS; other architectures retain their
unsupported-control warning. OpenAPI describes the native clock and grid.

## Verification and remaining gates

The CPU receipt（非公開証跡） records exact test counts,
initial failures and log/XML hashes. Independent NumPy/SciPy front, EMA and
Gaussian oracles cover different batch masks, FP32/BF16-derived inputs, reversed
and constant fronts, repeated visits and extra stages. Twelve solvers and three
sigma grids match independent clean-coordinate predictions with B2 on/off.
Zero-strength cases retain exact solver outputs and call counts. Separate
partial/fixed-step checks verify the two clock conventions.

Actual small-model cases cover Parent/U-Net and INT8 ConvRot with LoRA/Control,
streaming ownership, compile plumbing, active synthetic SSC/BDR states, swapped
normalized codecs at scales 2/8/16, all cache modes and preview non-interference.
Cancellation/nonfinite failures restore components and the next request succeeds.
Public outpaint requests verify ordinary persisted metadata. Mixed-batch flags
are tested at the native manager/save boundary because the image-edit HTTP API
intentionally forces batch one. Test assertions remain exact where appropriate;
cache replay comparisons explicitly fix the ancestral seed.

Official deployed VAE-only CPU latents [1,128,4,6] match independent commitment
math within 5.3e-7. Source weights and global RNG are unchanged; CUDA remains
uninitialized. This does not establish full-model image quality. Backend changed
files pass py_compile and actual API/trainer imports with CUDA triggers stubbed.
Frontend source review covers defaults, transport, reset/active state, capability
switching, cancellation and actual metadata; contracts/type/build are recorded
separately. Browser operation and official MOSS GPU quality/memory/speed remain
pending. B3 masked self-attention injection remains pending; completion of the
full integration objective is not claimed.

## Main U-Net follow-up

Main advanced to `f8f6b4711` while this work was in progress. Its implementation
commit `952861fda` adds compact high-resolution fine states beside coarse DiT
stages through shared multiscale conversion modules. Anima currently supplies the
native condition adapter; joint/prefix streams are refused by that implementation.
The source/design and CUDA-smoke handoff were inspected read-only. MOSS requires
a native joint-caption/condition port and artifact/training/continuation checks;
that work is pending and is not implied by the existing phase/CNN/U-Net support.
Anima smoke/comparison evidence is not MOSS GPU acceptance.

The final capability check also verifies that retained near/far/distance
preferences do not warn on an unsupported architecture when commitment strength
is zero; a positive unsupported strength still emits its normal warning.

Final evidence contains 991 distinct latest passing CPU cases, including 128
commit-front cases across the named runs; this is not one single invocation.
Frontend contracts pass 43 cases, isolated type-check has zero diagnostics and
production build exits 0. Configuration/source/log assets remain protected in
the ignored local probe manifest. New payload cleanup is proposed for
1,462,885,227 bytes across 1,157 files, with 2,334 protected assets; no deletion
was performed in this follow-up.
