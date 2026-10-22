# MOSS Full partition/refiner composition (2026-10-18)

Full training now supports complete-coverage partitions and an optional global
summary together with the existing local latent refiner. Native and calibrated
codecs retain their existing prediction/clock and artifact contracts. No API
default or parameter is added.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| DiT execution | Checkpoint each tile's base prediction and restored image features; stitch only the loss cores on their physical grids | Attention remains tile-local; dense full-frame equality is not promised |
| Refiner | Apply one refiner to the complete external prediction/state and assembled feature canvas | Its convolutions cross tile seams; full feature canvases and refiner activations stay resident, so there is no measured GPU memory/speed claim |
| Native and U-Net | Native/residual/gated/parent/hybrid and parent-hybrid, full fine/coarse rotary positions, global summary absent/present | Existing aligned core/halo rules remain; refiner convolution halo is unnecessary because refinement is whole-canvas |
| Target codec | Real calibrated scale-2/scale-16 packages, parent/hybrid IO, original full-canvas noise estimation and output boundary | Source and target identities/normalization remain bound; no exposure-noise or tile-local noise estimate |
| Gradients | Independent padded-core graphs feed the same full refiner; every model/refiner/summary/codec parameter plus states/time/text is compared | FP32 output/all-gradient tolerances are 3e-6 absolute and 2e-4 relative for gradients; BF16 uses 2e-3 absolute and 3e-2 gradient relative |
| Update ownership | Joint/refiner_only/base_only; refiner-only preserves live Qwen gradients through a frozen checkpointed DiT; branch masters remain FP32 | Full only; adapter/Control payloads and other methods still refuse equipped refiners |
| Continuation | Actual MNT/GAS pending-gradient runs compare inputs/noise, final weights and optimizer moments; Qwen/EMA cases compare owned weights, moments and shadows/cadence | Original native recipes are unchanged; equipped partition recipes add `local_refiner` with a versioned application/tap contract |
| Boundary changes | Attach/remove/width/mode changes keep shared named moments and EMA cadence; explicit refiner removal may accompany structure flattening | Common saved-manifest and optimizer-boundary guards still run; unrelated partition settings remain exact |
| REPA | Joint/base_only projector updates and continuation retain the actual tapped physical grid separately from the restored refiner grid | A parent ratio and coarse tap can cancel, making the two grid sizes equal; refiner_only REPA remains refused |
| Persistence/generation | Full save/load restores both FP32 branches, dense native txt2img and PNG previews; packed source materialization and separate ConvRot inference export retain refiner/global weights | Packed gradient execution still requires explicit Full materialization; bundled Qwen keeps its saved precision; official-weight quality is not established |
| Public API/UI | Native/calibrated ASGI create/read/edit/YAML, official packed-SFT header example, default consistency, preset/request mode transport and static UI review | Owner semantic frontend build/type-check and interactive acceptance remain pending |

The numerical oracle reads features from the pre-normalization image stream,
independently pads each output/feature core and evaluates a nonzero refiner on
the assembled tensors. It does not call the production stitching helper. A
separate real-package oracle checks calibrated codec packages. Actual trainers
assert that multiple regions were executed; continuation checks include pending
accumulated gradients and original named optimizer moments at load time.

Runtime validation reconstructs only the authorized source topology/alignment
and refiner presence from the converter receipt or validated detach manifest.
A newly attached branch is absent in that source view. All other source recipe
fields still compare exactly. Width/mode state is owned by the common refiner
lifecycle; the partition tag deliberately does not duplicate those controls.
Ordinary models without a refiner retain their previous recipe bytes.

The internal tile forward exports base features only to the partition driver;
a direct tile/refiner call without full-canvas assembly refuses. Dense previews
and generation retain the normal public refiner forward. The native Full summary
branch is now compatible with refiners at load/forward time; source-bound LoRA
summary payload installation remains refused on equipped refiners.

Final evidence is recorded in
the CPU receipt（非公開証跡）. Exploratory
failures and repeated cases are not counted twice. No GPU was queried or used;
no server was started/restarted and no semantic frontend build/type-check ran.

Depth transforms and Block Swap combined with partitions remain required work.
Official-weight GPU/quality, full feature-canvas memory, other solver/operation
cross-products and remaining shared controls are unaccepted. The broader MOSS
integration goal remains open.

## CPU reproduction

Use the repository virtualenv interpreter with the worktree as cwd. The same
CUDA initialization stubs as AGENTS.md keep GPU ownership untouched:

```python
import sys
sys.path[:0] = ['backend', 'backend/tests']
import torch
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.cuda.is_available = lambda: False
torch.set_num_threads(1)
import pytest
result = pytest.main(['-q', 'backend/tests/moss_image_partition_refiner_test.py'])
assert not torch.cuda.is_initialized()
raise SystemExit(result)
```

The receipt lists the separate nonoverlapping regression files. CUDA-specific
cases are intentionally skipped under this harness.

Final evidence: **1,030 distinct CPU cases passed** (85 new composition/lifecycle,
646 existing partitions, 249 refiner/REPA/NAG/export and 50 structure transitions);
ten CUDA-only cases were skipped. Node contracts passed 47 cases and syntax
transpiles passed 13 files. Changed Python compiled and imported with CUDA
untouched; all 39 checked SSOT/API/OpenAPI defaults agree, with no default change.
The census remains 406 top-level defaults /446 nested-inclusive rows.

Follow-up: native flat partition/depth composition is now CPU-audited separately in [MOSS_IMAGE_PARTITION_DEPTH_2026_10.md](MOSS_IMAGE_PARTITION_DEPTH_2026_10.md). U-Net/refiner depth transforms and partition Block Swap remain required work. The measurements above are unchanged.

Follow-up: Full local refiners now compose with native flat depth plans in all update modes; see [the refiner/depth audit](MOSS_IMAGE_REFINER_DEPTH_2026_10.md). Earlier results above retain their original acceptance scope.
