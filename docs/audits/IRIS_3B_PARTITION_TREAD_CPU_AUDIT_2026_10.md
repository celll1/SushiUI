# Iris local TREAD in sequential regions (2026-10-12)

## Behavior

Native region Full/LoRA and Standard/LLLite Control now support TREAD. Each
region chooses a sorted retained subset from its own input patch grid once per
pair; the batch, base and Standard branch share that local selection. Crop,
regularization and seam canvas preparation/replay reuse the same indices.
The full patch grid is restored before pixel refinement, so every core pixel
still contributes to the region objective. This is local routing under local
attention, not a claim of equivalence to full-frame routing.

Stochastic depth draws one base mask. A region with active routing excludes its
TREAD span from eligible/drop indices. A region whose token count rounds to no
drop retains the ordinary mask and does not draw token indices. This handles
mixed routed/non-routed regions without resampling dropout during replay.
The fixed null teacher and sampling retain their original unmodified execution.
Folded BlockSkip, residual/hybrid routing, region REPA/Block Swap and fused
backward remain subject to existing refusals. No new parameter/default exists.

The explicit-index guard in the vendored forward also activates Standard routing
during no-grad canvas preparation. Without it, frozen eval bases could use routed
image tokens while the Standard branch executed dense. Ordinary eval without an
explicit route keeps all tokens. UPSTREAM records the namespace-owned change.

## CPU scope

New cases compare area-weighted model/image/text gradients and independent stitched
Control/condition/branch objectives for two/four regions, reconstruction0/.35/1,
checkpoint on/off, seam on/off and crop/regularization compositions. Selector spies
prove that region routing is sampled once for primary + auxiliary replay and is
shared with Standard branches. RNG/scaler/failure restoration remains checked.
Mixed/no-op local routing compares independently filtered stochastic masks.

Actual Full/LoRA and Standard/LLLite cases cover updates, sampling, optimizer and
RNG save/latest continuation, MNT/GAS and guidance/seam. Actual trainable summaries
compose routing/dropout with full-image crop and SNR/Energy. Public canonical and
legacy region flags retain TREAD settings through request/YAML/edit restoration.

The first run passed36 new cases; two mixed/no-op fixture cases used grids below
the public partition minimum. Correcting their grids and ratio exercises genuine
valid no-op/mixed plans. The next scoped run passed **136 tests in68.86s**:
38 new, 54 region folded and44 existing Control routing tests. The old Control
region-routing refusal was removed because positive region lifecycle/gradient
coverage now exists. The final composed run passed **42 tests in44.15s**: eight
Control routing/dropout lifecycles, two Full/LoRA summary + dropout + crop +
regularization lifecycles, and32 existing shared region stochastic-depth cases.
Across both runs, **42 new and130 distinct existing cases** passed.

API/OpenAPI TREAD and region descriptions, both training-panel help locations
and default/type wiring are synchronized. Backend compilation, real API-first
imports and exact field descriptions are checked with CUDA untouched. Changed
TSX passes syntax parsing and static option-interaction review. Owner
build/type-check/browser and official-weight GPU memory/quality/performance
acceptance remain pending. Tiny fixtures do not accept every packed, reference,
compiled or public-worker composition. Main is untouched; no server was started
or restarted.
