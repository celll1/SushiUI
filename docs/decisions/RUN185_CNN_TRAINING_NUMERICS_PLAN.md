# run185 CNN training numerics plan

2026-10-25. Status: implemented; bounded CUDA numerics and original production restoration verified. Fresh-backward bitwise reproducibility and long-run image quality are not achieved/accepted by this audit.

## Problem and evidence

The read-only run185 step62000 audit compared all 49,510,404 added U-Net/CNN
parameters against the accepted calibrated step0 initializer. 236/252 tensors
changed; all 252 have finite, nonzero first/second optimizer moments at step62000.
Sixteen CNN `norm1.weight` tensors remain exactly one. CNN `conv1` and timestep
`condition` changed far less than `conv2` and coarse feedback. These findings
establish uneven updates, not an improvement or failure in image quality.

The first CPU estimate finds sqrt(second moment) below AdamW eps=1e-8 for all
CNN input-convolution and timestep-condition elements. The resulting norm-scale
updates fall below half an FP32 ULP at one. The zero-output initialization of
conv2/feedback also attenuates upstream gradients; the relative contribution of
epsilon, architecture, clipping, autocast and spatial loss averaging must be
measured, not inferred from weight norms alone.

## Work and adoption boundaries

1. Commit this plan before implementation on `codex/run185-cnn-training-numerics`,
   based on current main. Keep run185 running during all CPU work.
2. Preserve selected step62000 rewiring weights and named optimizer states only;
   register their storage before writing. Inspect installed bitsandbytes0.49.1
   and PyTorch2.10 source and compare exact FP32 arithmetic with float64 estimates.
3. Run CPU epsilon sweeps (1e-8,1e-10,1e-12), including actual parameter-step
   rounding, all-zero moments, small/large gradients and weight-decay controls.
   Use real saved weights in bounded FineResNet forward/backward ablations to
   separate zero/small conv2 effects and BF16 autocast. Synthetic CPU inputs are
   a mechanism experiment, not production-gradient or quality evidence.
4. Implement opt-in `multiscale_optimizer_epsilon` (default null) for FP32
   trainable multiscale CNN parameters in Anima/MOSS full training. Split only
   groups containing `rewiring_multiscale` parameters, preserve component/LR/
   scheduler ownership and all parameter names, and reuse existing named
   optimizer restoration. Refuse unsupported methods, models, storage dtypes,
   opaque fused-group rebuilding and missing trainable CNNs. No default changes.
5. Thread the option through defaults, OpenAPI, REST validation, YAML, frontend
   typing/editing/restore, and actual optimizer construction. Verify old runs
   retain identical group structure and existing global epsilon. Shared logic
   belongs with training numerics; architecture forward code and checkpoint
   schema remain unchanged. Do not duplicate BF16 stochastic rounding or add a
   LayerNorm reparameterization that would change native checkpoint keys.
6. CPU tests: scope/ownership, invalid values, unsupported combinations,
   ordinary and named-state resume with changed group layout, parameter/gradient
   names, exact default behavior, and actual small-gradient optimizer updates.
   Compile plus real imports with CUDA initialization blocked. Frontend contract
   tests, type-check and isolated build use installed dependencies.
7. Freeze a bounded GPU matrix before stopping run185 once. Save exact original
   API params/sample/YAML and the normal-stop model/optimizer/state hashes. Do
   not use probe weights or epsilon in production. Require all training children
   to exit and the existing backend generation to be idle before probing.
8. In one GPU owner process: verify installed bitsandbytes update behavior from
   saved moments; capture full-width CNN inputs from an ordinary loaded run185
   forward using preserved fixed conditioning; compare baseline, scoped eps
   1e-10 and 1e-12 on identical states/RNG and short fixed-input updates. Record
   per-layer gradients, parameter changes, loss, activation contribution,
   elapsed time, allocated/reserved VRAM, checkpoint continuation and cleanup.
   Bound the experiment: no search over prompts, topology or unrelated speed knobs.
   A CPU FP32-forward diagnostic may be measured as a separate ablation; it is
   not a shipped option without evidence. Short finite losses do not prove
   long-term convergence or improved images.
9. Finish all owned GPU children and release resources, then send exactly one
   resume for run185 with original params/sample/YAML/model/optimizer. Verify at
   least two new finite-loss steps, exact stop-step optimizer, 942 named states
   restored and zero fresh. Keep backend/frontend running; no restart is needed
   because the experimental branch is not deployed.
10. Publish a Japanese audit, sanitized machine-readable results, option guide,
    updated indexes and limits. Commit implementation and final results with
    Co-Authored-By. Main merge is outside this request. Retain config/source/logs/
    checkpoints needed for evidence and resume; propose disposable artifacts
    only after measured inventory refresh, without deleting anything.

## Success and rejection criteria

- Explain why small upstream gradients are suppressed, with exact measured
  magnitudes and controls, distinguishing raw gradient suppression from rounding.
- A candidate must produce finite actual updates in previously unchanged norms
  and input layers on CUDA, preserve ownership and checkpoint continuation, and
  leave all non-target optimizer hyperparameters and frozen tensors unchanged.
- Default null remains unchanged even if a candidate passes. No automatic
  production epsilon change, optimizer reset, LR increase or topology migration.
- Report overhead and the bounded loss trajectory. Reject broken continuation,
  non-finite states or unintended scope changes. Do not equate more parameter
  movement with better learning. Long-run quality acceptance stays separate.

## Primary references

- Installed PyTorch2.10 AdamW and bitsandbytes0.49.1 optimizer/CUDA implementation.
- [PyTorch AdamW](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html)
- [bitsandbytes0.49.1 kernels](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.1/csrc/kernels.cu)
- Existing `core/rewiring/multiscale.py`, `training/base_trainer.py`, named-state
  loader and BF16 stochastic-rounding module. The latter does not preserve
  sub-ULP updates already lost in FP32 and is not reimplemented here.

Final scope and measured outcomes: [2026-10-25 audit](../audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md).
