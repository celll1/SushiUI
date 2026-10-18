# MOSS explicit ConvRot training acceptance

This follow-up wires three existing `qwen_convrot_*` options into MOSS. It does not add API fields or defaults. The option census contains 406 top-level defaults and 446 rows: three rows become `conditional_convrot_training`, leaving 11 `pending_or_refused` and 89 `shared_unexhausted` rows. These categories do not imply complete architecture parity.

| Option / behavior | Implemented boundary | Acceptance |
|---|---|---|
| `auto` | Preserve existing native MOSS flags and base function; no new artifact marker | CPU policy/regression |
| `dequant` | Explicit decoded-base differentiable forward; dense sources allowed | CPU training, resume, generation |
| `transient_bf16` | Native packed forward; reconstruct BF16 frozen weight per backward | CPU real autograd with substituted forward kernel; CUDA pending |
| `cached_bf16` | Native packed forward; nonpersistent BF16 backward weights | CPU wiring/retention; CUDA allocation/performance pending |
| `prefetch_bf16` | Bounded shared cache over caption blocks, then joint blocks; cache blocks 1..8, depth below block count | CPU real autograd with substitute cache/stream; real asynchronous CUDA pending |
| Method / precision | Explicit overrides require LoRA, including shared additive adapter families; optimized modes require packed DiT, CUDA, BF16 weights/training/activations | Invalid methods, dtypes and artifacts refuse before training |
| Block Swap | Transient composes with frozen H2D-only streaming; cached modes refuse | Full-frame and tiled U-Net/depth CPU continuation |
| U-Net / partition / depth | Native/gated/hybrid-recompute, caption/body/joint/TE scopes, stochastic/TREAD/folded combinations covered by selected cases | CPU; not every cross-product |
| Artifact / resume | Exact base-function and canonical packed-target set saved; mismatches refuse; equivalent optimized backward policies may resume | CPU optimizer/EMA/pending-gradient continuation |
| Generation | Validate before mutation; apply declared function while that file is active; zero/window/unload restores source; rollback on failure | CPU equations and session tests |
| Factor precision | Preserve saved FP32 factors in new-marker artifacts; ordinary LoRA still casts them to activation dtype for each call | Independent BF16 matmul oracle |
| Cache lifecycle | Nonpersistent tensors; evict on model `_apply` and train `finally`; lazily rewarm before differentiable forward; no-grad previews do not rewarm | CPU move/exit/error tests |
| Receipt / public API / UI | Declare configured training/cache policy and adapter base function; create/edit/YAML and existing field restoration; stale non-LoRA override can reset to Auto | CPU ASGI and Node contracts; owner semantic build pending |

`moss_convrot_base_forward` stores the forward equation and exact target set; it intentionally excludes backward cache geometry. Explicit decoded vs native packed equations cannot be mixed or silently resumed. Older/auto artifacts have no marker and cannot resume an explicit run. Native optimized adapters also refuse a materialized ReLoRA decoded-base request. Generation receipts describe declared adapter policies, not per-evaluation activity.

CPU fixtures replace CUDA dispatch, kernels, transfers and cache scheduling. They execute the actual shared custom autograd Functions, test independent input-gradient equations and saved-tensor retention, and add a known forward offset to distinguish packed execution from decoded execution. This proves wiring, artifact lifecycle and tested numerical contracts; it does not validate physical CUDA kernels, overlap, VRAM peaks, speed, dataset convergence or image quality. No GPU was queried or used.

## Verification

Final accepted suites: **116 MOSS ConvRot CPU cases + 102 shared/MOSS/ReLoRA CPU regressions = 218 passed**. The latter suite skips 52 physical CUDA cases. Frontend Node contracts: **48 passed**, including three new tests and TSX syntax transpilation. Changed Python passed `-m py_compile` and real imports with CUDA uninitialized. **56 defaults** agree across SSOT/API/OpenAPI; four ConvRot modes pass official packed-SFT header/schema preflight without loading model weights.

Exploratory cross-architecture regression found `training_adapter_composite_awareness_test.py::test_anima_skips_an_occupied_target` failing because its fixture trainer lacks `config`. It reproduces with HEAD's shared ConvRot implementation and byte-identical HEAD Anima adapter/test sources. This existing test-fixture issue is excluded from accepted counts and remains unresolved.

Machine-readable source/log hashes and exact summaries: CPU receipt（非公開証跡）. Exploratory failures and repeated runs are excluded from accepted totals.

Test sources: `backend/tests/moss_image_convrot_training_test.py`, `moss_image_convrot_generation_test.py`, `moss_image_convrot_integration_test.py`, `moss_image_convrot_boundaries_test.py`; shared fixture `moss_image_convrot_cpu_backend.py`. Frontend contracts: `frontend/tests/moss-image-training.test.cjs`.
