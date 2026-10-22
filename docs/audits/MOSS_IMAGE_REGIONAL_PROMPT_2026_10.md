# MOSS regional Spatial CFG

MOSS inpaint/outpaint now consume the existing regional positive/negative prompts,
strength, method and mask-feather options. No defaults or API fields were added.
The API spec, architecture capabilities, controls, transport and effective metadata
now describe the shipped MOSS boundary.

## Conditioning and guidance

Each nonempty regional side is encoded separately with the native Qwen thinking
chat template, then appended to that side's main hidden caption context and boolean
token mask. It is not a raw-string prompt rewrite. The existing conditioner timeline
pre-encodes each distinct text-adapter window for every needed role; regional
contexts refresh with those same profiles. Source references remain on the main
positive role, while regional additions are language-only. Per-context true token
counts are recorded; the combined context can exceed the individual Qwen budget,
so this feature increases both sequence length and model calls.

The main branch computes its existing per-image CFG curve/SNR scales first.
Regional sides use those exact scales at each predictor, midpoint, corrector or PRK
stage, with the same Control, unconditional skip, SLG, NAG and style policies.
The unchanged positive or negative side reuses its main prediction. Negative-only
conditioning at CFG=1 has no influence and adds no text/model work when the whole
schedule is unit CFG; positive regional conditioning remains meaningful at CFG=1.
Independent ordered style marginals have their own regional base/prefix predictions.
Each branch is thresholded before spatial blending, following the shared SD CFG
method's order:

`prediction = main + strength * feathered_mask * (regional - main)`.

The mask is the prepared repaint mask on the active packed latent grid, captured
before optional outpaint pin relaxation. Feathering reuses the shared replicate-
padded Gaussian and `mask * Gaussian(mask)` formula, so exact keep-mask zeros stay
zero. MOSS bounds sigma to the longest grid dimension to avoid unbounded kernels;
requested/effective sigma and cap status are recorded. Original source pins,
solver histories, Reference Guides and final paste retain their existing order.
Caches distinguish main/regional positive, null and SLG trajectories; adapter-window
revisions invalidate them together. Generation compilation covers only block math.

Parameters validate before codec/text work: strings for captions, finite strength
in [0,2], finite nonnegative feather, and cfg/attention method names. Inactive,
source-free and passthrough paths add no regional encodes/model calls. Invalid
caption/mask geometry and nonfinite predictions refuse rather than silently mix.
Cancellation is checked before extra calls; normal request cleanup restores
adapters, compiled forwards, residency, cache and style contexts after errors.

## Attention boundary

MOSS currently implements **Spatial CFG**. An attention request uses CFG with a
`region_prompt_method_fallback` warning, and preserves the requested method beside
`effective_method: cfg`. This is not MOSS regional Attention acceptance. SD/SDXL's
shipped attention method operates on separate cross-attention processors. MOSS has
joint caption/image attention, caption refinement, grouped NAG/style frames and
structural visits; an attention port needs an explicit joint-query/key masking and
caption-feedback design with additional acceptance. That work remains outstanding.
The earlier OpenAPI claim that SD attention was unavailable was stale and is fixed.

## Metadata and frontend

`moss_image_actual.regional_prompt` records request/effective method, whether a mask
was supplied, strength/feather, effective sigma, packed mask shape/basis, caption
lengths, actual extra evaluations and per-stage sigma/CFG scales. It distinguishes
requested but unapplied cases. PNG JSON and DB/gallery parameters retain this
receipt and the original request. Historical files without a receipt remain
unknown. Older MOSS files that stored ignored regional prompts replay their old
behavior by clearing those prompts or using zero regional strength.

Both editing transports preserve explicit empty strings and zero values and omit
unspecified fields so the server owns defaults. Controls use existing schema
overlays and explain MOSS Attention fallback/cost. Gallery displays requested to
effective method and an explicit `(not applied)` status. Types, defaults, preset/
queue/loop propagation, cancellation, error paths and result operations were
reviewed. Browser interaction remains pending.

## CPU acceptance

Two baseline capability/pixel checks fail on the parent and pass after wiring.
The first focused matrix reports **164 passed**. Independent NumPy oracles cover
all twelve solvers and three grids, masked clean-target guidance, per-image CFG/
SLG composition, replicate Gaussian feathering including extreme sigma, exact keep
pixels and context padding. Tests check unchanged-side call counts, CFG0/1,
schedule/SNR scales at each stage, invalid options before work, disabled identity,
API PNG/DB receipts, warned method fallback, cache lifetimes, real CPU AOT and
selected U-Net/LoRA/Control/NAG/offload/postprocessing composition. An expanded
regression adds ordered independent styles/Guides, Qwen window encoder oracles,
forward failure/cancellation recovery, FP32/BF16 normalized codec swaps and seeded
batch replay. Final regression reports **1307 passed / 25 skipped**, including
**177 new regional cases**. The skips cover physical-GPU and opt-in Inductor
checks; no GPU was used. Changed Python compiles and real API/trainer imports
complete with CUDA guarded and uninitialized. This is scoped acceptance, not
whole-repository acceptance. The corrected initial wiring run has 2 passes;
a guarded spec-edit attempt had stopped before production edits and merely
reran the duplicate baseline. Final source hashes and test XML/log receipts are
retained below.

Frontend type-check and isolated production build both exit 0; the new contracts
pass **33** cases. Contract tests were added after the build; production TS/TSX
sources remain the verified build sources. Training-option defaults remain
byte-identical at **410** top-level / **450** expanded entries.

Probe paths were registered in the shared ignored inventory before subsequent
weight/build creation; the pre-rule baseline was registered retrospectively.
Measurements were refreshed after save batches and at completion. Generated
synthetic weights/optimizer payloads and isolated Next output are marked
`cleanup_proposed`; source/configuration/input/evidence files stay protected.
The machine-local proposal contains full paths and file hashes for **1684**
candidates totaling **2136576930 logical bytes**, preserving **2821** other
entries. No deletion has occurred. Owner authorization and a fresh recheck/dry
run are required before cleanup; the shared ledger and reports remain untracked.
Absolute local paths are confined to that ledger/report.

GPU execution,
full official-weight quality/speed/memory, MOSS regional Attention, browser operation
and untested feature cross-products remain pending. CPU transfer simulation proves
neither CUDA execution nor GPU performance. See
hashed evidence（非公開証跡）.
