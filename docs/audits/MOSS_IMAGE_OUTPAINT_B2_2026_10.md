# MOSS B2/RePaint sampling

MOSS now executes the existing `outpaint_resample_count` and
`outpaint_jump_length` controls. Defaults remain 1 (disabled) and 4. All twelve
native solvers are supported, including history-based solvers. This is native
flow time travel, not reuse of SD's VE/VP scheduler formulas.

## Visit and noise contract

For N active logical steps, candidate landing anchors begin at ceil(0.15*N)
and advance by jump length through floor(0.70*N). Anchors shorter than one full
jump are skipped; later eligible anchors remain available. This avoids the
common SD helper's early-loop termination when its first anchor is shorter than
the jump. The shared SD helper is unchanged. Every eligible segment is traversed
`count` times, with count-1 whole-latent re-noise operations. Short schedules
with no eligible anchors perform no jump and retain ordinary seed behavior.

At a jump from low native sigma l to higher sigma h:

```
a = (1-h)/(1-l)
b = sqrt(h*h - a*a*l*l)
x_h = a*x_l + b*fresh_noise
```

This preserves the flow marginal's clean mean coefficient (1-h) and variance
h*h. The entire composite, including known cells, shares the transition;
there is no independent keep-side overwrite. A jump to sigma 1 has a=0 and
b=1. Fresh noise uses the resolved per-image ancestral generator, including for
otherwise deterministic samplers. Count one or an anchor-free request performs
no additional random draws, changes no solver calls and preserves prior pixels.
B1 still supplies clean constraints and one final latent anchor.

## State ownership and progress

Logical index controls CFG/SLG/NAG, DiT/text-adapter windows, pre-encoded Qwen
profiles, Control windows, Style/Reference Guide, SSC/B1/BDR and in-loop Flatten.
Actual visit ordinal controls displayed progress, which remains monotone.
Captions are not re-encoded merely because the schedule revisits a profile.

Each jump resets the native scheduler index, constructs fresh solver history,
and clears active Spectrum/FBCache banks before another prediction. History
and cache resets are recorded separately. Revisited PNDM segments bootstrap
again; extra solver stages contribute to actual model-evaluation counts. BDR
noise and mean-freedom dose are divided by the total number of visits to each
logical step, while retaining the same immutable init noise and source state.
Per-image seeds, planned/completed visits, logical visit sequence, jump
coefficients, resets and model-evaluation counts survive HTTP/PNG/database
storage. Gallery receipts show actual B2 status and completed/planned visits.

## Verification and remaining work

The CPU receipt（非公開証跡） records counts, initial
failures and log/XML hashes. Independent segment enumeration and native-flow
mean/variance identities cover schedule edges. Independent NumPy whole-trajectory
oracles cover Euler/Euler-A/DDIM, with exact-clean recovery across 12 solvers,
3 sigma grids and full/partial/fixed-step edits. Additional checks cover fresh
history, nonlinear replay and per-image RNG prefix, actual Qwen/Control windows,
all three cache modes, BDR dose, LoRA/Control and native Parent/U-Net/INT8 ConvRot
CPU streaming, cancellation/recovery, defaults and persisted receipts.

Backend changed files pass py_compile and real API/trainer imports with CUDA
triggers stubbed; CUDA remains uninitialized. Frontend contracts, type-check and
isolated production build are recorded separately; source review covers omitted
server defaults, explicit counts, capability refusals, effective receipts,
logical scheduling versus monotone progress, cancellation and error handling.
Browser operation is pending. The training census remains 410 top-level defaults
and 450 expanded rows with unchanged semantic assessments.

CPU streaming simulates transfer ownership and does not verify CUDA execution.
Official MOSS GPU memory/speed/quality and perceptual seam acceptance remain
pending. B3 masked self-attention injection and commit-front remain pending.
This audit does not establish completion of the full integration objective.

Final evidence contains 955 distinct latest passing CPU cases and 24 deliberate
CUDA-only skips across the recorded runs, including 268 B2 cases. The combined
run passed 943 cases while twelve history tests failed before execution because
the spy targeted the wrong module; all twelve pass after correcting the target.
An earlier pair of dose tests read a neighboring boolean argument; correcting
the spy preserves the numerical assertions. Production behavior was unchanged
by either instrumentation repair. Frontend contracts pass 42 cases; isolated
type-check and production build exit 0. New probe payload cleanup is proposed
for 1,791,311,662 bytes with 2,534 source/configuration/log assets protected in
the local manifest; no deletion was performed during this follow-up.
