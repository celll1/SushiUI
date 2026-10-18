# MOSS online caption controls and candidate budgets

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `5ddb92ee`.

Twelve existing online caption/collection options now have bounded CPU acceptance. This is an extension of the existing public training API, with no new field or default.

| Surface | Implemented behavior | Evidence / boundary |
|---|---|---|
| Candidate cap | Count actual returned candidates per query/download cycle; partial pages no longer use a fixed 200-post estimate | Limits 1/7/199/200/201/257 with page sizes 1/7/200; invalid/duplicate posts consume budget. This is an upper bound, not a guarantee of accepted downloads; buffering and filters may reduce output |
| Cycle reset | Reject old in-flight fetch/download results after reset | Reset during fetch and download leaves the new cycle counters and buffer untouched. Already queued items retain the previous behavior |
| Protected prefix | `keep_tokens` and `tag_dropout_keep_first_n` protect the larger category-ordered tag prefix | Drop-all-tag oracle, person-count exception and whole-caption dropout tested; comma-separated tags are the unit, not tokenizer tokens |
| Caption randomness | MOSS whole-caption dropout uses a source/epoch/run RNG; shared shuffle/tag-drop occurrence semantics stay intact | Independent seed/draw oracle and Python/NumPy/Torch state checks; legacy implicit whole-caption RNG unchanged |
| Journals and continuation | Active changed caption semantics bind runtime and crop/concept journal policy; replay reuses resolved captions | Missing/changed active contracts refuse; unaffected default recipes stay compatible. Future unrecorded online arrivals remain fresh |
| Actual training | Advanced captions reach Full/LoRA/FP32 ReLoRA/native Control with live Qwen and packed parent-hybrid crop training | MNT2/GAS3 pending-gradient continuation, model/optimizer equality and artifact generation; tiny CPU fixtures, not official-weight quality acceptance |
| Noncrop concept | Advanced caption options compose with random-resolution concept ordering and owned latent windows | Four-method moved-folder MNT2/GAS3 pending continuation, tensor/model/optimizer/gradient/exposure equality and artifact generation on CPU |
| Public API | Create/edit/YAML/real worker dispatch consumes active dropout/prefix controls | All four training methods, production collector thread with mocked HTTP client/monitor; volatile noncrop injection keeps its existing nonjournal semantics |
| Rating, quality and cap | Rating inclusion, score thresholds, optional negative quality, max-caption truncation | Quality tag is appended after truncation and outside shuffle groups; ordinary tag dropout can still remove it |
| Defaults and errors | Online setup fallback values come from API SSOT; MOSS caption-processing errors propagate | Shared non-MOSS fallback behavior stays intact; active invalid MOSS booleans/rates/integer ranges refuse before loading |
| Frontend | Four existing TrainingConfig type errors fixed; schema-unavailable numeric values guarded without copied defaults; candidate-cap/tag-prefix labels and help match actual semantics | Semantic type-check and isolated production build both exit 0; 79 focused Node tests plus 12 shared contracts pass. Interactive browser acceptance remains pending |

The frontend verification script accepts `SUSHIUI_FRONTEND_VERIFY_OUTPUT_ROOT` so a C-drive worktree can use a D-drive isolated project beside reused installed dependencies. The initial run identified four source diagnostics plus a separate Next/Webpack cross-drive entry-path failure. The corrected run used the current worktree source and reused dependencies without installation or changes to the serving `.next`. The accepted report is `check-uJYYpC/report.json`, copied into the CPU receipt with source/log hashes.

The first public advanced-caption test attempt completed training but failed its observation assertion because its inherited priority fixture disabled online collection. Explicit online enablement fixed the test; no production change was needed for that failure. Failed exploratory runs are excluded from accepted counts.

Validation: **56 focused CPU cases passed** plus **292 existing regression cases passed**, for **348 CPU passes**, zero failures. One existing historical-source REPA mirror case skips because its pinned Git object is absent; the live-source mirror passes. **79 focused Node cases and 12 shared frontend contracts pass**. Semantic type-check has zero diagnostics and production build exits 0. Changed Python passes explicit `-m py_compile` and seven real production-module imports; all **31 online API/OpenAPI/SSOT defaults** agree and SSOT is unchanged. CUDA remains uninitialized. A final comment-only cleanup preserves the Python AST and repeats compile/import validation. See the CPU receipt（非公開証跡）.

The census remains **407 top-level defaults /447 rows**. Twelve options become `conditional_online_caption`; `shared_unexhausted` decreases from 39 to 27, with seven pending/refused fields unchanged. These are bounded acceptance classifications, not all-combination parity.

Limits: no CUDA use, GPU query, server restart, live remote Danbooru access or browser operation. Other concept-resolution advanced-caption combinations, all option cross-products, official weights, memory/throughput and image quality remain unaccepted here. FP8 Full/ReLoRA and other outstanding implementation-table boundaries remain active work.

Main was inspected read-only at `73eee65b`. It has no newer runtime U-Net change beyond merged `47ab26d1`; its subsequent change is documentation.
