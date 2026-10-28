# Concept exposure priority and caption matching

Status: implementation, CPU/frontend and bounded GPU acceptance complete; implementation merged to main, 2026-10-28. Production training remains stopped on owner hold.

## Purpose

Prefer underexposed concepts and samples when a dataset or epoch changes, without
adding or dropping training examples. Improve deterministic natural-language
classification while retaining the existing classifier and default plan digests.

## Implementation sequence

1. Commit this plan before changing product code.
2. Extend the OpenAPI concept recipe, its authoritative defaults, API validation,
   frontend types and training form. Defaults preserve current behavior.
3. Record successful sample passes using hashed dataset/source identities in the
   existing checkpoint exposure state. Legacy history remains explicitly partial;
   unavailable historical image counts must never be presented as proof of no
   previous training. Preserve aggregate concept counters and optimizer state.
4. Add a shared CPU priority stage after the ordinary concept plan. Select total
   or current-image-normalized cumulative concept exposure, with per-image observed
   passes as a secondary priority. Keep full batches, captions, background slots,
   occurrence population and each source's occurrence order. Repeated-source batch
   components move together. Save the epoch permutation and bind it to the original
   plan digest so a mid-epoch resume uses its original decision rather than newer
   exposure counts. Disposable startup caches continue to store history-independent
   plans; epoch lengths and preview counts remain unchanged.
5. Exercise fixed/uniform multipliers, replay, packed batches, crop/resolution and
   ledger boundaries. Keep ledger and online ownership authoritative. Integrate the
   shared stage into MOSS's journal owner where journaled order is established;
   refuse a composition explicitly if its continuation proof cannot be established.
6. Keep legacy word matching available. Add an opt-in script-aware literal matcher
   and opt-in canonical-name discovery from the selected Character/Artist tag
   category and include list. Support case/width/underscore/space normalization,
   typographic hyphens/apostrophes and Japanese particle adjacency, without fuzzy,
   semantic or automatic transliteration matching. Explicit aliases handle naming
   order, translations and alternate identities. Avoid scanning every alias for
   every caption in the new shared matcher.
7. Add CPU behavioral, restoration, cache, public API/YAML and frontend contract
   tests. Compile and really import all changed backend modules without CUDA.
   Run frontend contracts, type-check and isolated production build using installed
   dependencies. Record benchmark scope and any remaining GPU/browser acceptance.
8. Update implementation documentation and commit the reviewable branch. Do not
   merge, restart servers, change run185 settings or resume training in this task.

## Ownership and shared components

| Component | Ownership and reason |
| --- | --- |
| Concept matching and normalization | Shared CPU module; identical tag/caption identity rules for image architectures. |
| Exposure history and epoch priority | Shared training modules; no architecture-specific tensor or optimizer logic. |
| Checkpoint state and final plan wiring | Shared BaseTrainer; successful-backward accounting and continuation already live here. |
| MOSS online plan hook | Small owner-specific call to the shared priority stage; its immutable journal owns online execution order. |
| API/defaults/UI | Shared concept recipe; existing unsupported architecture/method guards remain authoritative. |

## Acceptance boundaries

- Off-mode golden plans, RNG state and existing continuation stay unchanged.
- Priority changes order, not batches, occurrences, replay count or epoch length.
- Fresh/resumed suffixes match; malformed permutations and incompatible histories
  fail before applying an old batch cursor. Dataset changes follow existing policy.
- Multi-label exposure is counted for every eligible concept; scheduling one image
  must not duplicate that image. Removed images do not disappear from historical
  aggregate counters. Normalized cumulative scores use the current population and
  are not a claim of exact historical exposure for each current image.
- Caption matching does not rewrite training captions or silently filter datasets.
  Match examples must cover Latin partial-name refusals, Japanese adjacency,
  alias ambiguity, auxiliary captions, mixed caption formats and rare concepts.
- CPU evidence does not establish improved convergence, quality or official-model
  GPU performance. List a small combined GPU acceptance matrix for a later request.
- Real dataset images and generated examples are unnecessary and will not be
  inspected or committed. Keep local paths and raw production evidence untracked.

Implementation: [guide](../guides/CONCEPT_HISTORY_PRIORITY.md) and [CPU audit](../audits/CONCEPT_HISTORY_PRIORITY_CPU_2026_10_28.md).

## Authorized grouped GPU follow-up (completed 2026-10-28)

The subsequent owner request authorized one grouped CUDA window, safe main integration
and deletion of the two measured completed frontend builds; it explicitly retained
run185's stopped state. No production resume or server restart was performed.
Official Anima native/hybrid direct training and four tiny real MOSS trainer methods
passed the bounded matrix. Hybrid fixed-seed math-attention continuation and MOSS
actual runtime/pending-gradient restoration have different, documented scopes.
See the [GPU audit](../audits/CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md) for timings,
VRAM, exact equivalence, source hashes and remaining quality/architecture boundaries.
Shared CPU components and the individual MOSS journal ownership are unchanged.
