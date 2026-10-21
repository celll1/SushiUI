# Run184 native-channel regression audit

2026-10-21. The owner identified a conflict between the standing C_after64 /
R-free requirement and the actual run184 checkpoint. The conflict is confirmed.
Run184 stays stopped153785. This investigation performs no new conversion,
promotion, model/config change or restart.

## Confirmed timeline, JST

| Commit | Date | Verified change |
|---|---|---|
|`918447f86`|10-19 01:14|Introduce native target-channel Anima IO, folding codec maps into trainable target-width projections and spatial halos. New paired Anima auto/target selects this path; saved layouts remain restorable.|
|`990eb0069`|10-19 13:41|Add the native64 clean head, independent sigma-dependent head coefficients and physical removal of output R.|
|`5933cd0e8`|10-19 14:33|Record actual GPU acceptance and run184 deployment of the native64/R-free clean candidate. The production start was accepted at14:24 JST; subsequent134134/new finite clean loss confirmed updates.|
|`3aea3aff7`|10-19 15:17|Generalize C_after native channel initialization to declared architecture codec ports.|
|`b8ad56633`|10-20 00:15|Record deployment of the pre-clean velocity133852 checkpoint with parent6F16C6F+SDXL-like, restoring its internal80ch and separate bridge/R. The API request occurred at00:08:07 JST.|
|`31d89e2e4`|10-20 00:39|Confirm new production progress from that80ch velocity source, not just request acceptance.|
|`d2fada360`|10-21 08:22|Set the public new-swap default to target, reject fresh legacy initialization, and initialize fresh Anima swaps as R-free clean. Preserve old artifact readers/resume semantics. This did not migrate the already-restored run184.|

The native64 source commits, including990eb0069 andd2fada360, are ancestors of
current HEAD. There is no evidence that these implementations were reverted.
The regression is in the selected artifact and persisted run configuration.
Formal restore-only deprecation on10-21 and the earlier C_after migration must
not be presented as one single change at one date.

## Direct operational evidence

The retained private files under
`outputs/audits/run184_parent_velocity_20261019/` include
`params_before.json`, `params_after_rollback.json`, `rollback_promotion.json`
and `promote_rollback.py`. Their comparison establishes:

```text
Before: native64 clean branch, stopped146001, resume latest, channel_policy auto
After:  pre-clean velocity133852, channel_policy legacy, N-preserved hybrid
```

The promotion helper explicitly constructs
`new_params=dict(old_params,...,vae_swap_channel_policy='legacy',...)` before
PUTting run184 and requesting start. Its allowed-change set also permits that
channel-policy change. Its dry-run wording describes topology/resume updates
but understates this architectural rollback. The receipt records the original
clean146001 family backed up and the old velocity-family model/optimizer/state
installed at133852. The old source model hash is
`ea268d004cfcf2afb475d70e1a77bcd5ab3825ccb0d9f2d710334ba733a7a52b`;
the converted80ch parent model is
`d971e6a81373d043c7762730fe17a75783ffdf5e78cbf4c450f14eff75fa9302`.

The subsequent actual134000 checkpoint and134005/new finite loss confirm that
the old architecture really trained. The later153785 source still has:

* `final_layer.linear.weight`:320x2048, four80ch patch phases;
* `vae_latent_bridge.output.projection.weight`:64x80x3x3;
* declaration `passthrough=full`, `noise_output=estimated_residual_v1`;
* no `channel_io=target_channels_v1` or clean-output marker;
* saved run config `vae_swap_channel_policy=legacy`.

The external diffusion canvas remains the correct native Qwen64ch/stride16
space. That does not establish internal C_after64 compliance. N preservation,
valid external latent geometry and preserved generation likewise do not imply
that the obsolete internal channel branch was removed.

The owner requested recovery of velocity prediction from a backup. That must
not be treated as a waiver of the earlier64ch requirement. The agent selected
and deployed an80ch architecture while prioritizing velocity-source output
preservation. Relative to the standing requirement, this was an unintended
architectural rollback caused by the agent's recovery decision. Earlier notes
saying the owner selected the backup record the recovery trigger, not explicit
owner approval of reintroducing80ch/R.

## Why the existing guards did not catch it

Fresh-initialization defaults do not override the architecture declared inside
an existing checkpoint. The loader deliberately restores saved structures to
avoid corrupting trained weights. The legacy reader remains for compatibility,
and the rollback helper explicitly selected that saved layout. The transition
acceptance checked output preservation and common optimizer restoration for
the80ch function, without an independent persisted requirement that this run
must stay at C_after64 and have no output R.

Thus new-swap deprecation and64ch implementation were insufficient enforcement
for rollback/resume. A durable per-run channel/head/noise contract checked
against actual tensor geometry BEFORE promotion/start would have rejected this
candidate. A failed64ch velocity conversion should have left production stopped
and reported the conflict, rather than widening recovery to the retired layout.
This investigation records that missing guard; no new runtime guard is claimed
to have been implemented or tested here.

## Bridge and R trainability: corrected explanation

In native target-channel IO, the composed bridge center/spatial halo coefficients
belong to target-width trainable input/output projections. In the R-free clean
format, output R is absent. There is no independent80ch output to convert.

In the actual historical run184 model, the final linear and3x3 bridge are
distinct trainable Parameters. Full-parameter setup enables them and includes
the bridge in the `vae_swap_bridge` optimizer group. Its configured factor is1,
while the newly split target IO has factor10. The prior calibration experiment
froze the bridge deliberately; that is different from production training.

The old R is NOT a learned part of that head. `GaussianNoiseAlignment`
registers incoming/outgoing/white coefficients as buffers. The radial noise
prior is also stored as buffers. R is computed from the current noisy-state
estimate using those frozen coefficients. Removing an explicit state-dependent
R function is not generally accomplished by multiplying two constant matrices;
the native clean initializer approximates the complete function offline and
then physically removes the output R path.

A CPU comparison between the pristine converted133852 model and153785 confirms:

| Tensor | RMS change | Maximum absolute change |
|---|---|---|
|Output bridge weight,64x80x3x3|1.30597e-4|1.14933e-3|
|Output bridge bias,64|1.29021e-5|3.76701e-5|
|R incoming coefficients|0|0|
|R outgoing coefficients|0|0|
|R white coefficients|0|0|

This confirms changed bridge weights and elementwise-identical R coefficients at the
two saved states, not a live instantaneous gradient measurement. No CUDA
context was initialized. Private aggregate evidence is
`local/run184_legacy_restore_weight_check_20261021.json`.

## Scope of the preceding head results

The General64/12/16 multi-image calibration used153785's actual80ch velocity
layout, keeping its independent bridge/R fixed. Its negative fine-detail result
must not be used as a negative result for the deprecated branch's replacement,
the native64/R-free clean head. The earlier one-image success used that other
head contract and a different training history; it also fitted the additional
sigma-dependent head coefficient. The experiments do not isolate a universal
head-capacity failure or one-image memorization.

The fresh Original-Anima->target64 capacity controls remain separate valid
observations. The regression means they cannot be described as the architecture
run184 was actually training after the rollback.

The owner was notified of the confirmed regression, the explicit legacy
promotion setting and the bridge/R distinction. Production stays stopped and
all source/optimizer backups are preserved. No80ch continuation or silent
metadata relabeling is performed. A real64ch repair needs its own conversion,
saved reload, held-out generation and training acceptance while retaining the
intended prediction contract; merely setting the selector to target is not a fix.
