# Iris RGB diagnostics and evaluation cadence, October 2026

Evidence: `backend/tests/iris_3b_diagnostics_test.py`.

Two pre-fix native CPU tests reproduce the missing single-step PNG, with and
without a reference image. Iris already supplies predicted x0, but the shared
consumer required a VAE to decode it. The consumer now converts normalized RGB
directly and builds the GT channel-statistics tensor in the same [-1,1] domain.
Legacy diag_latent_* metric names are retained; their Iris domain is RGB.
Predicted channel statistics use unclamped RGB, while display PNGs are clamped.
Known channel values independently verify pixel bytes and mean/std errors.
No fake VAE or latent encoding is introduced.

A second wiring defect left convergence_diagnostics_interval stored/logged but
unused by both evaluation call sites. The shared due predicate now respects
positive intervals at matching scheduled-sample boundaries, including step0;
zero disables evaluation while normal samples/timestep metrics continue. Actual
four-update Iris runs check intervals0,2,3 against independently expected rollout
steps [],[0,2,4],[0,3]. The form exposes this previously missing interval control.
This changes enabled-diagnostics cadence across shared architectures, not loss
math or ordinary sample cadence. Capture can still retain one detached prediction
when diagnostics are enabled with interval0; zero is not a zero-overhead claim.

Two otherwise identical actual native full runs with diagnostics/debug/tracking
off versus on have exactly equal losses and every parameter tensor after two
updates. The enabled run saves single-step/rollout/GT companions, six finite
metrics, CPU tracking snapshots with measured nonzero updates, and native RGB
clean/noisy/predicted/velocity debug tensors. Debug folders are pre-update indices
0/1; resumed update3 writes debug index2 and diagnostic step3. All optimizer
counters reach3. Tracking references restart at resume as in the shared subsystem;
this does not prove cumulative-drift continuity from the original run start.
LoRA/full request-YAML-edit roundtrips preserve all six settings with diagnostic
intervals0/1/2/5. GPU, LoRA numerical tracking, offload and varied datasets remain
separate unverified gates.

Compilation and production imports pass with CUDA uninitialized.45 distinct
executed cases pass across the final related run and targeted cadence rerun.
Three existing regression checks are excluded explicitly: two require baseline
commit032cf97722eaae4b10ad4b6866baaa9afd065902, which git cat-file confirms is
absent; one requires every handler to redeclare a class flag, while Ming/YuE2
inherit the false default. No full shared-suite pass is claimed. The producer
source audit now recognizes gated native RGB capture, import aliases and YuE2's
NotImplemented token-native dispatch, preserving the registry/source check.
No Ming/YuE2 production code is edited.

OpenAPI/runtime descriptions distinguish RGB/no-VAE metrics and evaluation
cadence. Frontend static review covers central defaults, interval zero, optional
numeric state, request payload and restored recipes. UI diagnostics need a GT
reference on the first sample prompt and run at sample boundaries; the8px
periodicity metric remains an8px measurement, not an Iris16px artifact detector.
Owner build/typecheck/browser and live REST/GPU acceptance remain pending.
