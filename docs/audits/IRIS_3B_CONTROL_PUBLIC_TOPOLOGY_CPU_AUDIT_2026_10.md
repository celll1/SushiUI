# Iris public Control topology and editor (2026-10-12)

## Behavior

Iris Standard/LLLite Control now has the common topology inspector, inherited
structure graph and resolution preview in the training panel. Explicit matching
residual/hybrid assertions can pass public request validation, saved-run editing,
YAML preparation and actual construction. The first new run exposed a stale
API Full/LoRA-only method gate; the Control inherit exception now matches the
runner's capability. Other architectures and methods retain their gates.

Control's frozen base must be a saved checkpoint with the intended structure.
The UI offers inherited viewing and explicit assertion validation, with a
"Use checkpoint topology" action that clears a draft. It does not silently
rewrite the run. Creating a different frozen hybrid base inside Control would
not retain its newly initialized base weights in the Control-only artifact;
request, raw YAML and direct Control construction therefore refuse configure.
Create and save the Full base first. This is an explicit artifact boundary,
not a claim that arbitrary new Control base structures have been accepted.

## Frontend static review

The common inspector now reports loading/ready/error and offers header retry.
Control summary details use the same request instead of a duplicate fetch.
Cancelled responses cannot publish info, status or validated specs; parent
records model path and method. Save/run/preset admission checks explicit
Control assertions and configured drafts; method changes invalidate previous
validation. Failed header inspection has a retry action, while a topology
preview failure requires correcting the draft or using checkpoint topology.
Existing Full/LoRA configuration and initializer paths remain available;
Control hides the initializer and topology creation controls. Summary settings
still preserve region/DiT ownership and clear only summary aliases.

Both changed TSX files pass syntax parsing. API types, schema defaults,
resolution/preview calls, model and method changes, cancellation, errors,
retry and explicit actions were reviewed statically. Owner build/type-check
and actual browser acceptance remain pending.

## CPU acceptance

Fourteen new cases cover Standard/LLLite × residual/hybrid × implicit/explicit
inheritance (eight actual update/save/latest-resume cases), four mismatched
inherited structures and two configure refusals through request/raw YAML/direct
construction. Actual updates preserve all frozen RGB-base bytes and gradients,
change Control weights, restore complete Control payloads exactly, and continue
to step2. Public edit restoration retains explicit/null topology and ownership.
The first lifecycle assertions used the wrong filename prefix; the fixture was
corrected to the actual public runner's `public_step_...` output.

The main scoped run passed 215 cases; its one failure was an obsolete region +
stochastic-depth refusal left behind after region support shipped. That case was
removed, with the existing 32 region mask/gradient/lifecycle cases run as positive
coverage. The final corrected run passed **51 tests in 51.97s**: all 14 new cases,
five retained stochastic pre-load refusals and 32 region stochastic-depth cases.
Across the two runs, **14 new and 233 distinct existing cases** passed, including
Control global settings, stochastic-depth and folded BlockSkip regressions.
Compilation, real imports, exact OpenAPI description and untouched CUDA passed.
CPU fixtures do not prove official-weight GPU quality/performance, every
packed/reference/region composition or worker interruption. Backend compilation,
real API-first imports, exact OpenAPI description parity and untouched CUDA
are checked. No server was started or restarted; main remains untouched.
