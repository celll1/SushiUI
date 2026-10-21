# Fresh swap capacity: setup and calibration audit, 2026-10-21

Scope: current C_after64/R-free Anima-to-Qwen2.1 swap at fullN4096 versus lowN1024,
using the matched original-Anima one-image protocol. Production remains stopped;
no experimental weight/configuration is promoted. See
`docs/decisions/ANIMA_FRESH_SWAP_CAPACITY_PROTOCOL.md` for acceptance and continuation.

## Completed implementation checks

The probe now creates the current production swap from the same original Anima
source instead of relying on an old80ch checkpoint. It uses actual FP32 parameters
after loading, BF16 compute, frozen TE/LLM adapter/VAE, and correctly labels native
clean-head training loss. Metadata carries the target IO, topology and head for
ordinary native reload. Final native weights share the last snapshot's storage;
optimizer/RNG states remain private. Pure-T2I generations are evaluated at0/300/
600/1000, with separate full/face/clothing metrics against the target VAE.

The real full-N GPU preflight completed one raw update with finite forward/backward,
100% parameter-count gradient presence, all28 blocks atN4096, no outputR, and normal
native-reload prediction MSE/maxabs0. Frozen conditioner hash before/after:
`0337ac043ace81e421172e70c72d9260a83d3f9d5ed4a96e094c7588e1a03726`.
The warmup LR at that first update was0: this is a path/save/gradient check, not
evidence of actual optimizer learning or memorization. The full arms exercise
nonzero updates. The initialization uses one private audited image at five noise
levels,5120 patch rows; this is separate from1000 optimizer updates.

Output-calibration audit found that disabling U-Net pooling cannot undo deleted
layers or replaced attention. The shared independent-source route now explicitly
declares physical output coordinates/head, refuses writable source aliases, caches
references offline and rolls candidate weights back on rejection. The existing
depth/operator fitting paths already retain the original teacher. Their boundaries
and all13 rewiring port checks are documented in
`docs/guides/ARCHITECTURE_OUTPUT_CALIBRATION.md`.

An additional integration gap prevented generic parent-grid IO from running narrow
high-N CNN regions. The residual runtime now transports timestep conditioning and
detail checkpoint flags through the parent recursion; image-only2D parent regions
are accepted, while temporal-only grids remain refused. Small-model tests check
initial output equality, actual coarse/fine grids, fine-path gradients and
checkpoint execution. This does not establish GPU quality after compression.

Validation: syntax and real imports completed with CUDA creation stubbed. A combined
calibration/native/depth/analytic-fold/operator run passed116 CPU tests,6 GPU-only
conditions skipped. Parent/hybrid/multiscale coverage passed73 tests. The final
fresh-probe/renderer/structure/multiscale selection passed37 tests. Suites overlap;
these counts must not be summed as unique coverage. An earlier snapshot test failed
because safetensors could not write the sandbox's default temporary location;
rerunning inside the registered private output root passed. Source/frontend API
fields were not added; the shared calibration entry is a Python primitive. Existing
frontend package-hash changes are outside this audit and remain untouched.

## GPU capacity acceptance remains pending

One supervisor owns the two1000-update arms, firstN4096 thenN1024. The300-update
N4096 full/face/clothing matrices have been viewed: only blurred color masses and
repeated local artifacts are present, so this intermediate state does NOT pass.
BothCFG1 seeds have full PSNR11.09/11.33dB and SSIM0.567/0.542. It is not a final
capacity conclusion. Initial output is also visibly poor; changed initialization
and the clean-versus-original-velocity objective are material confounders to
investigate if1000 updates fail. Loss decrease alone cannot pass this study.

The1000-update generation gate, unchanged conditioner/VAE, native reload, matched
inputs between arms and any subsequent U-Net/CNN capacity tests are still pending.
Do not describe GPU capacity or all-architecture real-weight image retention as
verified by the CPU fixtures or preflight.

## Artifact boundary

Fresh dry runs and process/path checks preceded owner-authorized deletion of15
completed isolated `.next` payloads, measured4.291269GiB. All source/configuration,
success reports/logs, live serving build and shared dependencies were preserved.
One historical payload without local success evidence was left for separate review.
No other session's artifacts were removed. The ignored shared ledger records
cleaned states and residual evidence. Current probe finals/optimizer/RNG and the
production recovery source remain required for acceptance and later comparisons.
No teacher images or reproductions, generated images, matrices, latent, weights,
optimizer states or inventory data are included in Git.
