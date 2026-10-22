# MOSS Reference Guide port

## Implementation plan and boundary

Port the existing post-scheduler latent Reference Guide mechanism used by
SD and Ming to MOSS's normalized channel-outer packed flow grid. Ordered
`controlnets[]` entries with `is_reference_guide=true` remain separate from
native Control artifacts, Style Transfer K/V injection and learned reference
image-token conditioning. There is no trained image/vision encoder in the
native MOSS checkpoint, so this does not enable those training flags.

Normalize all guide requests before adapters/residency changes. Reference
Guide defaults come from REFERENCE_GUIDE_DEFAULTS, including when the shared
API image decoder has filled ordinary Control defaults. Missing images,
malformed windows/strengths and incompatible Control/style-only flags must
refuse rather than disappearing. Separate real Control records before automatic
Qwen-adapter header inspection and Control loading. Preserve original ordering.

Encode an RGB reference with the active VAE's deterministic posterior mode,
using existing MOSS normalization/2x2 packing and actual target-canvas geometry.
Prepare one clean latent and independent per-guide/per-image domain-seeded
noise. Zero-strength guides do not encode or consume RNG. Save decoded image
identity, latent shape/identity, actual seeds and codec facts in metadata.

At each accepted outer step, blend both state and preview x0 sequentially
by `(1-w)*current+w*reference`, with the next state noised at its actual next
native sigma. Strength 0..2 permits extrapolation. Windows use inclusive
0..1000 local trajectory progress `index/max(total-1,1)` as the existing Ming
Guide; img2img's skipped prefix is excluded. Apply protected-source masks after
the guide and retain final outpaint paste protection. Solver failures must be
checked before blending so a full-strength guide cannot hide them.

An active post-step blend invalidates multistep history; rebuild the solver
at the next absolute native index. Add a guide revision to trajectory-cache
context so Spectrum/FBCache cannot reuse a pre-blend path. No-op/inactive guides
must retain the native output. Receipts must expose active guides, actual next
sigma, solver resets/cache revisions and the local-window convention.

CPU gates: independent ordered blending/window oracles; VAE/seed/batch-prefix
contracts; all twelve samplers; masks/short/partial paths; Control/LoRA/U-Net,
packed and aligned codecs; cache resets, cancellation/error cleanup and public
ASGI/PNG metadata. Frontend source/type/build checks remain separate. Physical
GPU and official-weight reference fidelity/quality remain pending.

## Training/conditioning feasibility

| Existing option/mechanism | Assessment |
|---|---|
| Reference Guide generation | Feasible without learned weights; port above |
| Style Transfer K/V injection | Joint attention has hook points, but requires separate capture/injection, RoPE, NAG and grid tests; remains pending |
| use_reference_images training / native ref_images generation | No native image-token stream; requires new learned conditioning/artifact and paired-data contracts, not this guide |
| train_image_encoder / image_encoder_lr | No native image encoder parameter owner; remains refused until that extension exists |
| vision_encoder_path / train_vision_encoder / vision_encoder_lr / gradient_routing_ve | Requires a new external vision tower, projection, ownership/save/resume and gradient contracts; feasible extension research, currently unimplemented/refused |
| Training preview reference_image_path | Current field denotes native reference conditioning elsewhere; not silently reinterpreted as a latent guide |


## CPU acceptance (2026-10-19)

Two successful runs cover **993 distinct passing cases and 60 GPU skips**:
939 passed / 60 skipped in the eight-module MOSS regression, then 212 passed
in the final Reference Guide/Ming compatibility run; 158 IDs overlap.
The final run contains 162 MOSS guide cases and 50 related Ming cases.
Exact test IDs, source hashes and log hashes are in
the receipt（非公開証跡）.

| Surface | Verified scope | Remaining |
|---|---|---|
| Guide math | Independent NumPy ordered blending, inclusive local windows, extrapolation, actual next native sigma and deterministic posterior/noise preparation | Official-weight reference fidelity and visual quality |
| Samplers | All twelve shared IDs × three grids × full/partial paths; independent constant-field final/preview targets, masks and history-reset counts | Additional nonlinear accuracy comparisons and GPU execution |
| Composition | All twelve IDs × four operations with native LoRA/Control and parent-hybrid U-Net, resident/streaming comparison and restoration | CPU transfer stand-ins do not prove physical GPU transfers |
| Codec | Native codec and actual floating/ConvRot hybrid checkpoints with swapped 3-channel /16 target codec and global-summary payload; batch2 guide preparation | Official target-VAE quality and wider codec combinations |
| Cache | Actual Spectrum output/block and FBCache invalidation, PNDM restart, cleanup of the active context; zero/inactive paths preserve native tensors exactly | Approximate-cache quality/speed |
| Failure/cancellation | Encode failure, cancellation during encode and after a denoising step restore adapters/hooks/CPU residency; next streamed generation matches resident pixels within one byte | Physical transfer failures |
| Public transport | Real ASGI txt2img/img2img/inpaint/outpaint save guide identities/defaults/steps in PNG metadata; missing decoded images return 400 without files/gallery rows | Owner live REST/browser operation |
| Frontend | Shared types and four-operation image transport, SSOT guide creation, local storage restoration, queue/loop references, existing cancellation/error path reviewed; MOSS strength range is 0..2 and Style Transfer is disabled | Browser interaction not performed |

The editing routes now retain original conditioning configs as txt2img already
does. This preserves omitted-guide defaults and detects dropped invalid images.
The common decoder's ordinary Control defaults remain unchanged. Ming's existing
strict conditioning/default checks receive that same original transport; its
related 50 CPU cases pass. One stale source-string assertion was updated to
recognize the new MOSS-only Style Transfer disable condition.

Seven changed Python files passed explicit `-m py_compile`; six production
modules passed real imports with the CUDA initialization triggers stubbed.
Every successful backend verification process asserted CUDA was uninitialized.
OpenAPI parsed and guide defaults remain sourced from REFERENCE_GUIDE_DEFAULTS.
Re-generated training census is unchanged: 407 top-level defaults / 447 rows,
including seven pending/refused native reference/vision options. Generation-time
Guide support does not claim to implement those training options.

Common Node contracts passed 12 tests; MOSS UI contracts passed 62 tests.
The first standalone MOSS UI invocation lacked its required TypeScript-path
environment variable; the corrected invocation using installed dependencies
passed. Isolated type-check and production build both exited 0 in
`outputs/frontend-verification/moss-image/check-VG9mmF` on the main drive.
No dependency was installed or compiler check relaxed. No server was operated,
no GPU job/query was run, and no main-branch source or model weights changed
in this milestone. The earlier sampler milestone's accidental CUDA import
remains separately documented in its audit; this acceptance does not erase it.

Style Transfer, learned vision/reference training, migration of the owner's
main native-IO improvements, official-weight GPU quality/VRAM/speed acceptance
and live owner UI acceptance remain active integration work.
