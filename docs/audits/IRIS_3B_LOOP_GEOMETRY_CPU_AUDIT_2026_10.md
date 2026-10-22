# Iris loaded loop geometry CPU audit (2026-10-11)

Dedicated `codex/iris-3b` worktree. Main remains read-only at `7d24f293`;
its pre-existing untracked cache is untouched. Owner active-training GET reports
run176 running. Verification installed CUDA trigger stubs before API imports
and asserted CUDA uninitialized. No servers or frontend build/type-check were run.

## Implementation

`generation_dimension_multiples` in LoadedModelInfo exposes exact width/height
divisibility from the loaded Iris transformer. Native models use patch stride;
rewired models multiply down factors along each nested parent path and take an
LCM separately on each axis across main and pixel streams. Both streams own the
same native patch grid. Validated topology orders parents before children.
`dit_rewiring_token_stride` continues to describe the native preview grid.
There is no assumed official patch16 fallback in the loop enqueue path.

Iris generation preflight checks positive integer dimensions against this grid
before encoding or generation state mutation. Bad dimensions produce HTTP422
`iris_geometry_invalid`. This also prevents delayed downsample failures after
model staging. Existing full/cheap/none and RGB cache contracts remain intact.

The shared loop editor uses separate width/height slider steps, aspect linkage,
size-mode conversion and scale rounding. Txt2Img/Img2Img/Inpaint enqueue normalize
loop dimensions and freeze a copy of loaded multiples. Missing Iris metadata
refuses enqueue with a model reload message. Queue compounding rounds prior
cached RGB or decoded-image dimensions on each frozen axis. Dispatch compares
the frozen grid to current loaded model metadata and refuses a changed grid
with a requeue message. Iris weights/adapters may still change on matching grids;
cached RGB is model independent. Legacy queue rounding remains integer rounding.

## Verification

Changed backend files/tests passed py_compile and real API/pipeline/model
imports with CUDA stubs. Targeted tests: **68 passed**, one existing pytest
plugin-rewrite warning, 11.27 seconds; CUDA initialized False. This includes all
RGB-loop cases, six new actual geometry API cases and quantized-GEMM tests.
The frontend wrapper runs actual Node helper contracts, not only text matching.


Broader regression initially reported **506 passed / 44 failed**, 165.11 seconds.
All failures belonged to the older training-Guidance public tests: numerical
fixtures left their stub encoder trainable without the live encoding method,
and one rejection case assumed train_text_encoder was still unsupported. The
frozen-teacher fixture now freezes its encoder explicitly; live encoder Guidance
is accepted publicly and tested through the real Full/LoRA lifecycle suites.
No production Guidance logic changed.

Final recheck: **155 passed**, 143.41 seconds, Guidance public, Full text training,
LoRA text training and quantized-GEMM/Node wrapper. CUDA initialized False.
The actual Node contract reports **13 passed, zero skipped**, including separate
axis rounding, frozen-grid changes and TSX parsing. Final enqueue avoids integer
pre-rounding before grid rounding (23.6 pixels on a16 grid stays16); legacy scale
enqueue retains its previous integer rounding. The training census remains385
options with unchanged classifications. OpenAPI parsed and the new field's
required axes/example were verified. `git diff --check` is clean.

Real GET current-model metadata and Txt2Img none followed by three scaled
Img2Img cache steps cover native patch4, native patch16, residual and hybrid
models. Width scale1.4 and height scale1.3 exercise grid-aligned resize; intermediate
steps create no files/gallery rows and the final image has requested dimensions
and one gallery row. These are tiny CPU fixtures, not official-weight GPU runs.

Nested residual main regions reduce [2,1] then [4,2]; a separate pixel region
reduces [1,4]. The resulting minimal grid is width16/height32. Independent shared
preview rejects either halved axis, and actual API generation at exactly16x32
succeeds. A nested hybrid uses supported [2,2] boundaries and accepts its minimal
16x16 grid. Unsupported anisotropic learned hybrid boundaries remain refused by
the shared contract; the implementation does not loosen that restriction.
Invalid dimension requests leave text-encoder move history empty and gallery
row count zero before the valid request.

Frontend static review covered model-info types, OpenAPI field/example, copied
frozen metadata, callback dependencies, separate axis rounding, both queue
handoff branches, model-change errors and existing cancellation/error handling.
TSX parsing and actual helper tests cover these paths. This is distinct from
owner-run build/type-check and browser acceptance, which remain pending.

## Remaining acceptance

Official-weight GPU generation, physical cache-transfer/memory performance,
actual browser loop execution and owner build/type-check remain pending.
Reference/vision training options remain refused; generation loop support does
not enable them. The broader Iris integration goal remains active.
