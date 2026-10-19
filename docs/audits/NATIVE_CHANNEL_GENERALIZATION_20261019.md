# Native target-channel initialization across codec ports

Date: 2026-10-19. Scope: fresh paired VAE/codec swaps, independent of the
replacement codec's name and channel count. The running run 184 is not stopped,
reconfigured or implicitly converted by this change.

## Implementation

`vae_swap_channel_policy=auto|target` uses C_after native IO on every declared
training codec port; `legacy` retains the prior initialization. Saved artifacts
choose their saved layout. Defaults remain owned by `api/param_defaults.py`;
the enum and default value have not changed. OpenAPI describes the expanded
semantics, and the frontend selector is available to all swap-capable models.

| Ports | Native initialization |
| --- | --- |
| Anima | Established folded spatial target-channel IO; existing R-free clean-head migration preserved |
| SD1.5, SDXL, Chimera | Common channel basis on convolutional IO; Chimera source means rotated |
| Z-Image, Flux2, Lens, Krea2, MiniT2I | Common basis on declared packed/convolutional IO |
| Qwen-Image 2.1, Ming-Image 0.1 | Common basis plus global K/V/Q input coefficients |
| Ideogram4 | Both conditional and unconditional native IO transformed |
| SenseNova U1.5 | Generation patch embedding, shuffled head and optional native FM refiner transformed |
| LTX-2.3, MiniMax-H3 | Video IO transformed; replacement spatial and temporal codec contracts retained |
| ACE-Step 1.5 | Native C_after temporal IO, version-4 artifact, saved conditioning basis, uniform mask group preserved |

YuE2 planner training and generation-only architectures have no trainable codec
swap port. The registry continues to reject them explicitly. Codec pixel rank,
normalization, frame policy and supported architecture-specific modes still
apply; accepting an arbitrary channel count does not bypass codec compatibility.

The [design](../decisions/VAE_SWAP_TARGET_CHANNEL_IO.md) gives the basis algebra.
The C_after complement has an identity output path at initialization so fresh
readout directions receive gradients immediately. No separately parameterized
C_before readout branch remains. D and shared block parameter identities stay
unchanged. Increasing/equal channels preserve the calibrated linear boundary
function; decreasing channels and changed patch geometry approximate it.

Other ports retain their existing prediction/noise corrections, including R
where present. They are **not** silently converted to Anima's R-free clean
prediction. Nonlinear preconditioned/polar paths need separate sampler quality
acceptance even when their linear IO is preserved. A saved common parent-token
IO is rejected before replacement; attach a fresh topology after initialization.

`components/native_io_calibration.py` additionally shares native image geometry,
phase packing and offline clean-readout regression. It converts source sample,
epsilon, VP-v or either flow-velocity convention using the actual alpha/sigma.
It never accepts exposure noise or teacher clean as a runtime input. Singular
epsilon conversion at alpha=0 is rejected. The Anima migration example obtains
C, scale and normalization packing from metadata, rather than assuming 64ch/16x.

Calibration updates allocated parameters in place and synchronizes fresh EMA;
started EMA is refused. Reparameterized IO optimizer moments are not claimed to
be transformable. The already validated Anima offline continuation still copies
the common body/conditioner optimizer state by stable parameter name.

## Verification and boundaries

CPU verification uses real imports with CUDA initialization stubbed, followed
by numerical and architecture integration tests. It covers native grids,
normalization packing, channel increase/decrease/equality, patch order, padding,
repeated inputs, side-adapter coordinates, complementary gradients, fresh EMA,
checkpoint restoration and target-grid training. Legacy fixtures exercise saved
formats separately. Backend syntax and real imports, including trainer/API, are
checked without allocating GPU memory.

The final CPU run passes **833 tests**, with the six opt-in CUDA cases skipped
and no CUDA context initialized. A focused follow-up passes **37 tests** after
the final Ideogram fix, including fresh EMA shadows for both complete DiTs and
both calibrated boundaries. The frontend contract suite passes 12 tests.

The LTX normal pipeline assembly also exposed an image-codec compatibility bug:
the raw ModelMixin handed to the diffusers constructor lacked video compression
attributes. Assembly now supplies the declared compression ratios before
installing the normalized video facade. Image/video checkpoint round trips test
this path.

Frontend source review covers the enum type, server default, existing parameter
copy/restore/submit paths and the selector's fresh-swap boundary. Isolated
TypeScript verification passed with zero diagnostics; the isolated Next
production build passed (both exit 0). No dependencies were installed and the
serving `.next` was untouched. Browser operation is not tested in this change.

GPU acceptance for the generalized code is deferred until the GPU is idle. The
opt-in `native_channel_gpu_test.py` checks FP32/BF16 forward/backward and saved
native boundaries; it is skipped by ordinary CPU suites. Anima's official-weight
baseline is the earlier verified native clean-head candidate; follow-up checks
must use separate artifacts and must not stop run 184 or promote another model.
Do not infer image-quality improvement from these initialization/finite-gradient
checks. Full official-weight quality acceptance of every codec combination is
not established by small CPU integration models.

An idle-GPU heartbeat is registered on the working chat. It remains quiet while
training is active and requires at least 30 GiB free before running separate
CUDA tests and the saved-candidate replay. Its gate was exercised during this
work and returned before importing Torch or creating a CUDA context. Production
status was independently confirmed running at step 135132 with finite loss
.0470128 and LR 7.5e-7; the observed phase was the normal latent-cache refill.

All synthetic probe files and private production evidence remain outside Git.
No teacher image, reconstructed teacher, generated reproduction, latent,
checkpoint or optimizer payload is included in this commit.

## GPU follow-up on 2026-10-19

The owner paused the idle-GPU heartbeat, then authorized one bundled training
pause for the native-depth implementation. The heartbeat remains paused. During
that window, all six native-channel CUDA cases passed in a separate, unstubbed
process. FP32 acceptance explicitly disables both matmul and cuDNN TF32. With
the cuDNN default, one case measured relative squared error 1.32e-7 against its
1e-9 FP32 criterion; full FP32 kernels pass without relaxing that criterion.

The saved step133852 native clean-head candidate was loaded normally and replayed
at the original portrait conditions. FP32 and BF16 generated latent MSE against
their saved baselines was **0.0** in both cases. Head backward was finite and
nonzero; the output R path remained absent; the checkpoint hash was unchanged.
Evidence is private under
`outputs/audits/anima_direct64_migration_20261019/native_clean_v1/generalized_gpu/`.
No new candidate was promoted to a run. These checks establish numerical parity
for this Anima candidate, not official-weight quality for all other ports.
