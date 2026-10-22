# MOSS staged training acceptance, 2026-10-17

Public training remains gated. These bounded checks do not accept all training
options or declare the overall integration complete.

| Path | Evidence | Remaining boundary |
|---|---|---|
| Shared Full/LoRA CPU | Real image datasets, unequal caption lengths and padded masks; update/save across on-the-fly, swap, pre-encoded and CPU-prefetch combinations | Extra caption/data augmentation and all option combinations need individual evaluation |
| Native objective | Independent FP32 flow/reconstruction formulas and gradients; model time1000*sigma; common MNT noise and x0 helper | Full loss/regularization/REPA/guidance/crop feature integration pending |
| Full export | Single and forced-sharded reload with complete local TE/tokenizer/VAE resolution | Official-weight Full GPU training pending |
| Mid-epoch CPU resume | Ordinary and MNT2/GAS4: same latent/noise/timestep tensors as uninterrupted runs; final model and AdamW moments within1e-6, same scheduler/applied-update counts | CUDA restoration, epoch transitions, other optimizers, concurrent prefetch/augmentation and altered run settings not accepted |
| Refusals | Malformed runtime schema, changed GAS with pending gradients, invalid gradient shape, invalid RNG dtype and missing optimizer refused; source checkpoint hashes unchanged | Further malformed-state cases can be added as features open |
| Official Base GPU LoRA | Complete packed DiT/Qwen/FLUX.2 VAE,512px image dataset, rank4, two actual AdamW updates with checkpoints; frozen DiT SHA unchanged | No quality, long-run, CUDA-resume, live training REST/UI or SFT-training acceptance claim |

## Runtime checkpoint contract

`core.training.checkpoint_runtime` is opt-in through the handler's
`training_runtime_contract`; currently only MOSS opts in. Existing architectures
keep their existing checkpoint behavior. The shared payload stores CPU/CUDA,
NumPy and Python RNG, pending named gradients, scaler state and the pre-encoded
latent swap buffer with its next refill position. The architecture owns geometry
validation. Completed accumulation windows do not copy stale gradients.

RNG alone was insufficient: resume initially re-sampled the VAE posterior while
prefilling the latent buffer. Preserving that buffer and its absolute refill
position fixes the exercised mid-epoch trajectories. Runtime validation happens
before restoring gradients/RNG; pending restoration prevents emergency saves
from overwriting the source checkpoint. A resumed run requires its optimizer
snapshot. Encoding modes and the pending-gradient precision/ownership must match.
This does not make epoch transitions or every sampler/cache policy accepted.

## Official image-dataset GPU probe

Receipt（非公開証跡）. Inputs are the two
previously inspected [Base/SFT generation images](MOSS_IMAGE_GPU_GENERATION_2026_10.md),
resized/cropped by the normal trainer to512px. The model is the pinned Base
artifact; the same fox prompt is used for both images. Public capability gates
are opened only inside the isolated probe process, never in the server or the
checked-in capability table. See `tools/probe_moss_image_trainer_gpu.py`.

- Actual applied updates:2, ordinary rank4 LoRA across263 main/refinement targets.
- FP32 adapter masters, BF16 activations, native SDPA, non-reentrant joint-block
  checkpointing, frozen fused ConvRot forward and swap encoding.
- Losses:1.182782, 0.761031; different images, not a quality comparison.
- Elapsed:41.328s, including encoders/cache fill/updates/checkpoint saves;
  excludes trainer construction and before/after hash scans.
- Peak allocated:15.382GiB; reserved:16.709GiB. These are whole-probe
  PyTorch peaks, not isolated backward memory or total system VRAM.
- RTX6000 Ada /torch2.10.0+cu130. Other spot activity and warm caches are possible.
- Final adapter:39,035,324bytes; optimizer/runtime and JSON state saved.
- All frozen DiT bytes hash identically before/after; owner generation/training
  status stayed idle. No server start/restart/model switch occurred.

Current verification: **121 Python cases plus54 capability/CFG-null cases pass**;
11 Node control/static-review cases run inside the contract suite. Backend
compilation and actual imports pass with CUDA untouched in CPU harnesses. The
pre-existing broad velocity AST parser limitations are recorded in the design
status. Frontend build/type-check remains owner-run.
