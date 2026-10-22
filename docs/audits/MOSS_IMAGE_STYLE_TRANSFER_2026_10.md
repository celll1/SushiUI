# MOSS joint-attention Style Transfer

## Plan and boundary

Use the existing ordered Style Transfer transport, config parser and shared
K/V combiner. Keep Reference Guides and native Control entries separate.
Validate images, numeric values, block/window bounds and unsupported advanced
requests before adapters/residency changes. Encode RGB reference images with
the active codec's deterministic mode; use independent per-image/style-domain
noise, preserving batch-prefix replay. Native learned reference tokens remain
unimplemented.

MOSS rotates the entire head's first/second halves: add a global rotate-half
frequency-vector layout without changing existing axis-local layouts. Capture
post-RoPE image Q/K/V only; target Q/K AdaIN touches image rows only. Caption
queries retain the native joint-attention semantics and can see appended
reference K/V. NAG captures/injects only its positive row; mask added columns
from the negative row. Preserve the original caption padding mask.

Request-scoped contexts carry sample, block, image count, caption-prefix count
and visit ordinal, so fine/coarse parent/hybrid and preservation-replay calls
cannot overwrite one another. All scopes and stores must clear on failure.
References use actual sampler-stage sigma and the current positive prompt and
LoRA; target Control is not applied to the reference capture. Positive CFG and
SLG branches receive style; the ordinary CFG negative branch does not.

Suspend inference reuse for active positive style calls, including reference
captures. Keep unguided/ordinary negative caches available, invalidate banks at
style-window transitions, and report bypass/capture counts. This preserves
exact capture/injection despite U-Net replay and block forecasts. Nonzero
RoPE offset, late-release and independent style-guidance requests require
separate semantics/tests and must refuse explicitly for now.

CPU gates: independent frequency/SDPA oracles, NAG masking and unequal captions,
per-visit U-Net geometry, one/multi-reference combinations, every sampler,
full/partial edits, native/ConvRot and swapped codecs, LoRA/Control/Guide
composition, cache/no-op equality, cancellation/failure restoration, public
ASGI/PNG metadata, frontend types/build. GPU and official-weight visual-quality
acceptance remain pending.


## CPU acceptance (2026-10-19)

**661 tests passed, 26 CUDA-dependent cases skipped; 13 unittest subtests
also passed** in the final nine-module regression. The 156 dedicated MOSS
style cases overlap that total. Exact IDs and hashes are recorded in
the receipt（非公開証跡）.

| Surface | Accepted scope | Remaining |
|---|---|---|
| RoPE / injection | Independent NumPy frequency curves and native rotation commutation, independent Q/K AdaIN + SDPA oracle, image-only Q/K changes, caption-tail preservation and NAG-negative column masks | Official GPU kernels and visual fidelity |
| Samplers | Twelve IDs × three grids × two multi-reference modes; deterministic repeatability, distinct references and real effect; actual Heun/PNDM stage sigma with positive/SLG NAG | Official-weight quality/speed ranking |
| Geometry | Native, gated, parent, hybrid, parent-hybrid and ConvRot capture/inject; unequal caption lengths, sample/grid/prefix/visit identity and state restoration | More source/precision combinations |
| Composition | Four operations × native/parent-hybrid/packed bases with LoRA, paired native Control and Reference Guide, resident/streaming replay within one byte | CPU transfer stand-ins do not prove CUDA DMA |
| Active codec/refiner | Floating/ConvRot hybrid global-summary checkpoints with swapped 3-channel /16 codec, batch2 preparation; native and parent-hybrid local refiner | Official target codec/refiner convergence |
| Seeds/no-op | Per-image single-versus-batch replay, independent initial/Guide/Style domains, deterministic VAE mode, zero-style no-encode and zero/inactive native-output identity | No GPU reproducibility claim |
| Cache | Active positive captures/injection bypass Spectrum output/block and FBCache; active-style CFG1 results equal exact uncached trajectories, including partial starts; window transitions invalidate banks | Positive style acceleration is intentionally not claimed |
| Cleanup | Capture error, injection error and mid-capture cancellation empty stores/contexts and restore adapter hooks/residency; following streamed generation matches resident output | Physical device/transfer fault handling |
| Public API / metadata | All four real ASGI handlers save two Styles plus a Guide in one ordered request; PNG records domain seeds, codec geometry, config, combine mode, captures and all-reference block/visit lists. Missing reference images and nonzero unsupported offsets return 400 without files/gallery records | Owner live REST/browser interaction |
| Existing paths | Native/gated/parent training attention values and parameter gradients with/without checkpointing, NAG, Reference Guide, caches, API persistence and related Ming style contracts | Full precision/compile/kernel cross-product |

Style refs use the current positive conditioning and active LoRA but omit target
Control. The positive NAG row receives image K/V injection; its negative row
retains its original Q/K/V and cannot attend appended columns. Caption queries
keep native joint-attention semantics and can attend appended reference K/V.
Reference windows/frequency progression use local remaining-trajectory steps;
reference noising uses the actual native sigma at every solver substage.

Request stores are cleared after each positive/SLG prediction, including all
failure paths. Capture storage scales with batch, selected blocks, reference
count, U-Net replay visits and image-token count; official-weight VRAM is not
measured. The default mid/late block selection is inherited from the shared
style config. Character transfer selects the same explicit controls; no
unmeasured identity-preservation guarantee is implied.

Eleven changed Python files passed explicit `-m py_compile`, and ten production
modules passed real imports with the CUDA initialization triggers stubbed.
Successful verification processes assert CUDA remains uninitialized. OpenAPI
parses and MOSS advertises Style Transfer capability; normal native attention
is required. Existing API defaults are reused, with no new parameter defaults.
The re-generated training option census remains unchanged: 407 top-level
members, 447 rows, seven pending/refused native reference/vision options.

Common Node contracts passed 12 tests and MOSS UI contracts passed 62.
Isolated frontend type-check and production build both exited 0 in
`<PRIVATE_PATH>`.
Source review covered existing image upload/storage/restore, all four API
transports, queue/loop paths, errors/cancellation, MOSS normal-attention note
and supported style controls. Browser interaction was not performed. No server
was operated, dependency installed, compiler setting relaxed, GPU query/job
performed, official weights edited, or main source modified in this milestone.

The initial 12 failures were direct-call test fixtures using 16 text features
against packages declaring 256; the fixture now reads the model config.
A later regression exposed an older attention-test fixture without
`trainer.config`, required by the existing query-chunk setup. That fixture now
supplies an empty config; all six legacy value/gradient comparisons still pass.
The focused refiner/preflight run passed three cases and overlaps the final
suite; the earlier 160-case run also overlaps and is not added to the total.

## Remaining option assessment

| Option | Feasibility / current boundary |
|---|---|
| style_rope_offset | Feasible with explicit spatial-axis re-rotation and coarse-grid conventions; nonzero requests currently refuse |
| style_late_release | Feasible with a specified fade schedule, effective strength receipts and exact-zero/cache tests; nonzero currently refuses |
| style_guidance_scale | Feasible with a third unstyled positive prediction and an explicit interaction with per-image CFG/SNR, SLG and clipping; nonzero currently refuses |
| Learned native image/vision conditioning and training | Requires a learned tower/projection, data/token/ownership/save/resume contracts; remains pending, not enabled by this training-free feature |

Main was re-read at `7ca04af2` (explicit output R retirement in native Anima IO),
following `5e8a055a` (opt-in native Anima IO migration controls). Its common
native-codec declaration/geometry/identity helpers and migration controls are
not merged by this milestone. MOSS already has its separate aligned-output
correction retirement; reconciling the main native-IO migration remains active
work, as do the advanced style controls, learned reference training and owner
GPU/official-weight/live-UI gates. This does not complete the full integration.
