# MOSS fixed edit steps

The existing `img2img_fix_steps` request was accepted and saved but ignored by
MOSS. All active edits previously truncated the requested native schedule by
strength. MOSS img2img/inpaint/outpaint now honor the default-true setting:
fixed edits perform exactly the requested number of outer denoising steps.
Disabling it retains the previous native grid and truncation bit for bit.
Txt2img and training previews without source latents keep their native grids.

## Native time contract

Fixed edits use the shared virtual expansion formula
`expanded = int(steps / max(strength, .001))`, bounded below by `steps`.
The active suffix is constructed directly; no expanded-size tensor is needed.
Uniform follows the native shifted grid formula. Karras/exponential follow their
continuous virtual ramp with the native snapped lower endpoint. Each active
point is mapped to a distinct time on the native training grid, preserving the
nearest start/end points. Interior points use nearest indices within bounds
that leave enough strict-order points for the remaining steps.

If the native interval has fewer distinct points than requested, generation
returns HTTP 400 with its maximum available count and guidance to lower steps
or increase strength. The check occurs before adapter setup and latent-resize
codec work. Requests above the complete native training-grid count
also refuse. Times are never duplicated or silently dropped. This matters for
multistep solvers whose divided differences require distinct knots. Native
strength-one grids with no duplicate times remain exactly unchanged.

The same helper plans the text-adapter timeline and the runtime's actual solver
grid, so caption/LoRA windows, CFG/SLG, NAG, Control, Reference Guides, caches,
progress and cancellation share the effective outer-step count. Internal
solver evaluations can exceed that count, as before. Zero-strength and empty
repaint-mask edits record zero steps and an unapplied fixed policy. Existing
image/latent resize semantics still apply before returning these passthroughs.

`moss_image_actual.sampling.edit_schedule` records the requested fixed policy,
actual application, requested/effective counts, virtual expansion and omitted
prefix length, full-versus-active-suffix scope and bounded snapping policy when
used. The actual sigma array and model-evaluation count remain in the existing
sampling receipt. PNG JSON and DB metadata retain the request and actual result.
Earlier saved MOSS images whose fixed flag was ignored can be reproduced using
`img2img_fix_steps=false`; honoring true now intentionally changes their edit
trajectory and may increase compute to the requested count. Saved metadata is
not rewritten.

## API and frontend

OpenAPI documents all three edit requests, the finite-grid refusal and zero-work
boundary. Touched multipart defaults read `GENERATION_DEFAULTS`; no new default
is introduced. The three frontend transports preserve explicit false and omit
null/undefined, allowing the server to supply its default. A behavioral test
captures the actual FormData from all three exported functions for true, false,
undefined and null, with no network operation.

Existing controls, schema overlays, queue/loop reconstruction, global attention
selection, error handling and cancellation paths were reviewed. No new UI
control is needed. Frontend contracts, isolated type-check and production build
are executed with installed dependencies and the normal lint/type gates.
Browser operation and GPU work are not performed.

## CPU evidence

All twelve solvers and all three schedules execute exactly five outer steps
at strengths .25/.5/1, recover an independent clean-state oracle, protect masked
source cells and preserve global RNG. Separate NumPy schedule formulas, dense
500-point strict-order grids, legacy grid identity and infeasible boundaries
are checked. Real HTTP requests save matching text/solver counts and PNG
receipts; actual 400 requests recover on the next valid edit. Normalized VAE
resize and Color Flatten regressions remain included.

Independent LMS exponential ODE, DPM2 midpoint/VE noise-budget, DDPM VP posterior
and PNDM RK/variable-PLMS trajectory references cover fixed and nonfixed modes.
Only the grid input is obtained from the schedule planner; the integration,
posterior coefficients and stochastic draws remain independently calculated.
The production U-Net/Control/streaming test counts internal stages from the
actual sigma grid: ancestral DPM2 omits its first midpoint only at sigma one.
Fixed edit suffixes can start below one and therefore evaluate that midpoint.
The exponential DPM2 oracle additionally compares an independent FP64 product
of its exact discrete step factors, including terminal Euler. Legacy nonfixed
cases retain their original 0.4 error-ratio criterion. New fixed cases require
strict improvement over Euler and exact discrete-trajectory agreement; a fine
low-sigma suffix can hit the unchanged terminal Euler error floor, so a uniform
0.4 total-error ratio would be false even for the correct solver. The DPM2 vector tolerance remains 5e-7 absolute / 3e-6 relative, and its
production numerical implementation is unchanged.
The original mask/cancellation legacy checks explicitly select nonfixed mode.

Final verification reports **1154 passed / 42 skipped** in the solver/Control/
preview/offload command and **191 passed** in the edit/metadata/LMS/text command.
The union has **1345 passing unique cases**, including **147 new fixed-step
cases**. The 42 skips are existing actual-CUDA preview/mutable-training gates;
no skip was added. Frontend contracts report **19 passed**; isolated no-emit
type-check and production build both exit 0. A separate static check verifies
all three edit schemas' SSOT defaults, examples and effective-receipt paths.
Early runs exposed two legacy LMS start-sigma assumptions, nine fixed model-call
counts and the terminal-Euler error-ratio condition; the retained logs and final
passing checks distinguish these oracle updates from production solver changes.

Python compilation and real API/trainer imports run under CUDA guards and
assert CUDA remains uninitialized. No model weights, production gallery, server
lifecycle or packages are changed. Training's 410-default / 450-row option census
remains byte-identical. Official-weight GPU quality/performance and remaining
cross-products stay pending. Commands, counts and hashes are retained in
the CPU receipt（非公開証跡）.

After all verification handles became terminal, five existing literal owned
pytest roots were checked for reparse points and removed (9,389,257,176 bytes).
The unused ODE basetemp was absent. Logs/XML, receipts and isolated frontend
reports remain; no deployed model or original gallery was removed.
