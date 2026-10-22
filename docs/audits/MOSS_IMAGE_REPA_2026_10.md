# MOSS REPA acceptance

Correction 2026-10-18: the shared MOSS dispatcher omitted the prepared REPA pixels from `TrainStepContext`. Direct loss/gradient tests were valid, but saved-projector/continuation equality alone did not prove shared training updated it. The [pixel transport and refiner-combination audit](MOSS_IMAGE_REFINER_REPA_NAG_2026_10.md) records the repair, actual updates in all four methods and the new strict runtime marker.

Updated 2026-10-17 on `codex/moss-image`. This ports the existing shared
REPA implementation; no new training defaults or public parameters are added.
The implementation verdict is **viable with caveats**: MOSS has a spatial image
stream and can train an alignment projector, but there is no measured MOSS
fine-tuning convergence/quality improvement. Teacher work, FP32 projector state
and the retained tapped activation add memory and compute. No pretraining-paper
speed/quality number is transferred to this single-GPU fine-tuning integration.

## Existing option implementation table

Defaults below come from `backend/api/param_defaults.py`. All eleven fields
already traverse request/config/YAML/preset transport. Backend capability metadata
now offers the existing REPA UI for MOSS; pixel targets remain the shipped bound.

| Option | SSOT default | MOSS implementation / acceptance boundary |
|---|---|---|
| `repa_enable` | `false` | Enable the additive training-only alignment objective; default remains off. |
| `repa_encoder_source` | `"tagger"` | Fixed-square frozen tagger or off-the-shelf SigLIP2 teacher; existing shared loader. |
| `repa_tagger_model_dir` | `""` | Existing local teacher checkpoint, including supported merged/LoRA/ONNX forms; exact materialized content binds continuation. |
| `repa_siglip2_repo` | `"google/siglip2-so400m-patch14-384"` | Existing shared SigLIP2 repository/local source; exact materialized content binds continuation. |
| `repa_align_depth` | `-1` | -1 resolves to one-third native joint depth; nonnegative indices clamp to depth-1. Tap the first live physical invocation, at its actual grid. |
| `repa_weight` | `0.5` | Finite nonnegative cosine-loss coefficient; zero is retained. |
| `repa_proj_lr_factor` | `1.0` | Finite nonnegative multiplier of unet_lr for the separate FP32 projector optimizer group; zero is retained. |
| `repa_encoder_resolution` | `0` | Zero selects declared native teacher size; positive override must be supported by the fixed-square teacher. Overrides are not exhaustively accepted. |
| `repa_target_source` | `"pixel"` | pixel supported. Existing latent_stem artifacts are bound to SDXL codecs; MOSS stems require separate distillation/acceptance. |
| `repa_latent_stem_path` | `""` | Inactive for MOSS pixel targets; not a compatible substitute for MOSS teacher pixels. |
| `repa_profile_steps` | `0` | Existing component profiler; zero disables. CPU reports the shared CUDA-only timing gate. Actual CUDA profiling remains a GPU acceptance item. |

## Tensor and loss contract

`MossImageArchHandler.repa_tap` exposes native joint block count and configured
hidden width. `core/models/moss_image/repa.py` captures the selected block's
image-first prefix `[1, height*width, dim]` outside its checkpoint invocation,
then concatenates per-item image features in batch order. The geometry comes
from each actual block call, including parent/coarse grids and inherited codecs;
no fixed pixel stride or joint/text-token count is guessed.

A capture context surrounds only the main training forward. Guidance null
forwards and inference/previews are outside it. The first physical call at the
chosen depth wins; preservation teacher and hybrid saved-skip replay cannot
replace it. Under output-preserving gates this deliberately aligns the live
coarse stream even when the denoising output's coarse gate is zero. Text rows
are excluded. Unsupported TREAD/BlockSkip/stochastic-depth combinations retain
their existing pre-load refusals. Other architectures' rewiring/REPA refusals
are unchanged.

A missing item tap fails rather than silently dropping its objective. The
context resets on error; graph references leave the model immediately after
forward, before crop/regularization/diagnostic work. Checkpoint backward replay
therefore cannot overwrite the consumed training tap.

The loss adds `repa_weight * (1 - mean cosine(projector(image_tokens), teacher))`
to the existing diffusion/reconstruction/crop/regularization objective. The
shared frozen encoder consumes the same clean RGB region prepared for that
training item, resizes to its square teacher input, and bilinearly resamples
patch features to the actual tapped grid in row-major order. Antialiased pixel resizing executes in FP32 before casting to the teacher dtype,
including FP16/BF16 student training; the previous half-kernel failure is covered.
No teacher parameter receives gradients; student blocks through the tap and the separate
FP32 master projector do. Diffusion-only prediction/reconstruction values keep
their existing reporting convention. Injected items without pixels retain the
shared explicit skip-notice contract.

## Optimizer, checkpoint and continuation

LoRA/LoHa/LoKr, floating-base DoRA, Full and conditional FP32 ReLoRA use the
common appended projector group. Native Control now appends the same group and
saves its training-only projector. The projector never enters inference weights.
The common LoRA save template owns projector saving once; MOSS's post-save hook
adds its existing ReLoRA companion afterward.

MOSS sidecars bind materialized frozen teacher content/configuration, effective size, resolved
tap, weight/LR factor, native model/topology and checkpoint entry. Continuation
requires matching metadata and exact finite FP32 projector tensor shapes. A
missing sidecar, changed teacher/tap/recipe, disabled trained projector, wrong
entry or nonfinite payload is refused before optimization. Full restores after
checkpoint-as-base setup; LoRA and post-merge ReLoRA restore after adapter load;
Control restores after its native module load. Optimizer/runtime/RNG continuation
keeps the existing shared batch-boundary contract.

Projector writes use a temporary sibling and atomic replacement; failed required
MOSS saves raise and preserve prior sidecar bytes. Shared checkpoint discovery
and retention exclude `.repa.safetensors` as standalone models and keep them
attached to single/sharded entries. Control discovery/rotation does the same.
This fixes the observed premature deletion of live checkpoint/optimizer files
when projector siblings were previously counted as separate checkpoints.

## Verification scope

CPU tests use a small deterministic frozen image teacher for isolation. They
include independent native loss/all-parameter gradient oracles, variable text
lengths, six native/packed/gated/parent/hybrid checkpoint comparisons, explicit
image/text ordering, replay/null isolation, missing-tap errors, no-pixel steps,
public LoRA/Full/ReLoRA/Control create/edit/YAML, ordinary and MNT2/GAS4
continuation, parent and post-merge ReLoRA continuation, LoHa/LoKr/DoRA
continuation, strict constructor/sidecar refusals, atomic failure and shared
single/sharded/Control retention. Shared REPA teacher-region/domain/profiling
and adapter/checkpoint regressions are included separately from GPU acceptance.

The historical Git-source comparison in `repa_danbooru_injection_test.py` is
skipped when its old `c6292216` object is absent; the live-source mirror assertion
and current injected-pixel behavior remain tested. Old Anima/Qwen cheap-test
fixtures now provide the real trainer surface consumed by current topology code.

Twelve frontend helper tests pass, including all eleven REPA fields, zeros and
preset transport. Static review verifies the capability gate, pixel-only latent
stem choice, defaults/edit/submit paths, error handling and existing cancellation
flow. TSX syntax transpilation passes. Owner frontend build/type-check and live
branch UI acceptance remain pending.

## GPU acceptance gate

`tools/probe_moss_image_repa_gpu.py` provides ten CUDA math/grid/precision cases
and eight mutable Full/LoRA/ReLoRA/Control preview/save/resume cases. The official
training probe also accepts the existing REPA controls and records projector
sidecars and REPA/profile metrics. A fixed-square SigLIP2 checkpoint is available
locally; no new teacher download is required for that planned official probe.

The first standalone GPU attempt stopped at its pre-CUDA idle guard: owner
backend run184 reports `is_running=true`. CPU checks use CUDA-init stubs and
assert no initialized CUDA context. GPU execution, CUDA profiling and official
MOSS+real-teacher acceptance are **pending**. The owner subsequently instructed
CPU/static verification while the GPU remains occupied; there is no GPU polling
or wait required for further implementation. In particular,
none are implied by tiny CPU or source/wiring tests. No server was started,
stopped or restarted.

REPA/teacher domain choice and dataset convergence remain experimental. Reference
conditioning, latent refiner and the remaining model/option acceptance still
belong to the overall integration objective.

## Real local teacher CPU boundary

The real-teacher CPU receipt（非公開証跡）
uses the locally cached `google/siglip2-so400m-patch14-384` snapshot
`e8e487298228002f3d8a82e0cd5c8ea9c567f57f`. The materialized encoder is
`SiglipVisionModel`, 428,225,600 frozen BF16 parameters, hidden width1152 and
384px input. A checkpointed tiny MOSS tap `[1,6,32]` on a2x3 grid receives a
finite alignment term (raw REPA loss1.01729238; weighted loss0.17293970).
The first student block and FP32 projector receive gradients, the later student
block does not receive this alignment-only gradient, and teacher gradients
remain absent. CUDA remains uninitialized. The complete bounded probe takes
8.94 seconds including teacher load/identity work; this is not a GPU benchmark.

This verifies the real shared teacher/feature/projector boundary using a tiny
student. It does not verify official MOSS weights, paired-dataset training,
CUDA behavior, convergence or image quality. Reproduce with the repository venv:

```text
<REPO_VENV_PYTHON> tools/probe_moss_image_repa_teacher_cpu.py --teacher <LOCAL_SIGLIP2_SNAPSHOT> --image <IMAGE> --output <FRESH_OUTPUT>
```

## Final CPU/static acceptance (2026-10-17)

- Broad regression: **2,560 passed, 161 skipped, 6 subtests passed**, 605.10s.
- Latest affected REPA/checkpoint suite after the FP32 antialias fix: **489 passed,
  13 skipped**, 50.45s. This also covers BF16 CPU student execution. These suites
  overlap; their pass counts are not additive.
- Frontend helper tests: **12 passed**; syntax transpilation included.
- Changed Python files compile; real API/trainer imports pass with CUDA-init
  triggers stubbed, and CUDA remains uninitialized.
- GPU cases remain unexecuted; owner frontend build/type-check remains pending.

The broad run began before the final half-precision resize correction; the latest
affected suite covers that correction. Skipped cases include unavailable CUDA
execution, optional dependencies and the absent historical Git object, and are
not counted as acceptance. The CPU receipt（非公開証跡）
records bounded log fingerprints and scope.
