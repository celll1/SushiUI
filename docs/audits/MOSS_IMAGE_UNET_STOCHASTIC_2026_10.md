# MOSS U-Net stochastic depth (2026-10-18)

Resident U-Net training now supports the existing stochastic-depth controls in
Full, LoRA and FP32 ReLoRA. There are no new API fields or defaults. TREAD and
folded BlockSkip with U-Net, Control/depth and Block Swap/depth remain refused.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| Mask | One shared-batch decision per native block index; protected span never dropped | Fine/coarse and gated-teacher calls reuse that index's decision; only joint blocks are dropped, not structural transports |
| Residual scaling | Skipped blocks are identity; eligible retained blocks use inverted residual scaling | This is training regularization, not dense-forward equivalence or quality acceptance |
| Topologies | Plain/gated residual, learned hybrid, CPU/recomputed skips, nested and anisotropic regions, integer/rational parent grids | Geometry/rotary transport still belongs to the existing U-Net runtime; no sparse grid is introduced |
| Replay | Capture masks before body checkpoints; partition plans still sample each tile outside outer checkpoint replay | Native block indices share decisions across resolutions within a tile; overlapping tiles may differ |
| Frozen conditioning | Capture the initial per-block checkpoint decisions in the execute closure | Hybrid encoder replay outlives refiner-only conditioning and partition checkpoint-limit contexts; recomputing that policy later changes checkpoint graph metadata |
| Refiner | Complete restored prediction/features feed the existing full-canvas refiner in every update mode | Refiner-only keeps its DiT frozen/evaluated while allowing owned Qwen conditioning gradients |
| Codecs | Existing calibrated U-Net codecs and fresh preserve-N/D Full swaps compose with stochastic depth | Masks are count-independent; codec resampling must not reinterpret the cached external token count as the body grid |
| REPA | Compatible protected taps keep their physical coarse/fine grid; actual Full/LoRA/ReLoRA projector sidecars and moments continue | Refiner-only REPA remains refused by the existing independent objective contract |
| Continuation | Actual MNT2/GAS3 pending Full/LoRA/ReLoRA runs, packed/floating sources, live Qwen, Full EMA and generation reload | `moss-unet-stochastic-v1` binds topology, shared native-index mask policy and replay policy; corrupt recipes refuse before updates |
| API/UI | Inherited-source public create/read/edit/YAML; official packed-SFT default-U-Net/refiner example header preflight; preset/request transport | Existing shared rewiring refusal remains for other architectures; Control/Block Swap still refuse |
| ReLoRA UI | Show the already-supported native folded BlockSkip toggle for ReLoRA | U-Net folded BlockSkip remains refused; this visibility fix adds no backend capability or default |
| Inference | Ordinary loaded Full and original-source plus DiT/TE adapter execution visits all native block indices; PNG preview/Full quantized export exercised through refiner cases | No training mask is installed for generation; official-weight GPU quality/memory/performance remain pending |

Independent layer wrappers manually draw the mask, apply identity/inverted
residual arithmetic and assemble physical cores with padding. They do not invoke
the production mask builder or U-Net stochastic execution helper. Partition
geometry and U-Net/parent structural transports use the existing runtime. Hybrid
encoder-recompute and CPU-skip cases compare against identical-weight resident
skip storage, so the oracle does not depend on replayed mutable wrapper state.

The main matrix compares predictions, protected REPA features, every input and
model/summary gradient, forward RNG draw order and unchanged RNG after backward.
It covers nine topology profiles, FP32/BF16, block checkpoint on/off, summary
on/off and full-frame/partition execution. Body dropout is installed in protected
block 2. Rational parent ratios 2, 3, 3/2, 1/2 and 3/4 extend the physical-grid
checks; compatible restored-grid refiner modes compare every base/refiner/input
gradient with frozen or live caption tensors.

Bounds are atol 4e-6 / rtol 3e-4 for FP32 and atol 3e-3 / rtol 4e-2 for BF16.
Actual pending model/optimizer/EMA/projector continuation retains atol/rtol 1e-6.
Generation reload uses 2e-5 for floating sources or the existing packed endpoint
bound of atol 4e-4 / rtol 1e-3. These fixtures do not establish official-weight
image quality, speed or memory savings.

The frozen-refiner/encoder-replay failure originally changed nested checkpoint
calls during recomputation after `_moss_refiner_conditioning_grad` reset. Saving
the original per-block checkpoint booleans fixes this without retaining that
mutable model flag through backward. A zero-depth regression also exercises the
same frozen/evaluated encoder path without stochastic depth.

Final distinct counts and changed-Python source hashes are recorded in
the CPU receipt（非公開証跡）. Exploratory failures
and repeated cases are excluded. Tests use the repo venv, CUDA initialization
stubs, disabled CUDA availability and a final uninitialized assertion. No GPU is
queried or used; no server is started/restarted. Frontend semantic build/type-check
and interactive acceptance remain owner-run.

U-Net TREAD/folded BlockSkip, partition plus Block Swap, remaining option
cross-products and GPU/owner UI acceptance remain work for the overall MOSS goal.

Accepted CPU evidence: **971 passed, 6 CUDA cases skipped** across new stochastic/existing partition-refiner (331), compatibility (634) and actual REPA (6). The affected existing U-Net suite was repeated after the checkpoint-policy repair (98 passed); that repeat is excluded from the distinct total. Node request/UI contracts pass 50 cases and 13 TS/TSX syntax transpiles pass. All changed Python files compile and all seven changed production modules plus API routes import with CUDA untouched. All 49 checked SSOT/API/OpenAPI defaults agree; no default changed. The finite option inventory remains 406 top-level defaults / 446 rows, with unexercised cross-products still pending.

Follow-up: U-Net TREAD and combined stochastic depth now use fixed per-grid plans and dense structural transport; see [the routing audit](MOSS_IMAGE_UNET_ROUTING_2026_10.md). U-Net folded BlockSkip remains required work; preceding counts retain their original scope.

Follow-up: resident U-Net folded BlockSkip is now supported; the historical refusal above is superseded by [the folded CPU audit](MOSS_IMAGE_UNET_FOLDED_2026_10.md). Original acceptance counts remain historical.
