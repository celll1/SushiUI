# MOSS Schedule-Free evaluation export — 2026-10

Schedule-Free now saves two distinct artifacts without changing the existing
resumable checkpoint path or optimizer runtime contract.

| Surface | Implementation and CPU evidence |
|---|---|
| Training y | Original checkpoint name and save path retain the live training sequence. Files are tagged `training_y`; existing pending-gradient continuation remains exact. |
| Evaluation x | Each ordinary save also writes `inference/<checkpoint-stem>/`. Full, LoRA and native Control use their existing serializers under the exact evaluation/rollback context. Tagged `evaluation_x` files, all shards and component sidecars publish as one staged directory. |
| Recovery | Retry atomically replaces an owned prior bundle; failed writing or publication preserves the prior published bundle and restores weights/RNG. Unowned directories or extra user files cannot be overwritten or pruned. |
| Discovery / retention | Top-level `latest` and fallback scans never enumerate inference bundles. Retention prunes the owned evaluation directory with its training checkpoint. Locked-file cleanup logs a warning and retains the bundle instead of aborting training. Quarantined partial weights do not receive inference exports. |
| Resume | Full, LoRA and Control explicitly refuse evaluation-x as continuation. Evaluation weights may still be loaded for generation or as a fresh model. Saving while a preview is active refuses instead of mislabeling x as y. |
| Metadata | Versioned artifact JSON records mode, policy and the training filename. Full model load and PNG generation provenance retain the mode, including INT8 exports. |
| INT8 ConvRot | The existing Full conversion resolves a tagged training-y source to its complete evaluation-x bundle, retaining both floating sources. Missing/incomplete x refuses rather than converting y. Actual CPU conversion, reload and image generation are verified. |
| REST | Checkpoint list has optional `evaluation` bundle information. Download accepts `variant=training` (SSOT default) or `evaluation`; evaluation returns a ZIP of all declared artifact files and sidecars. Corrupt/incomplete/unlisted bundles are hidden and return 404. Prefix-sibling traversal returns 403. |
| UI | Existing checkpoint rows offer separate Training weights / Inference weights downloads. Metadata fetch supports abort, run-change isolation, visible failure and retry. Other models retain ordinary download behavior. |

Artifacts keep ordinary MOSS dependencies: component locators may refer to shared
external codecs, text encoders or tokenizers. The ZIP is the complete evaluation
artifact package; it does not embed external dependencies that the ordinary
serializer leaves external. Evaluation adds storage proportional to the saved
artifact; checkpoint retention removes its paired generated bundle. GPU state
transfer, official-weight quality, broad dtype/residency combinations and
EMA/ReLoRA trajectory composition remain pending.

## Verification

- 229 distinct CPU cases in the main regression, plus 4 disjoint cases for real
  INT8 evaluation conversion/generation, save-mode isolation and nonfatal locked
  cleanup: **233 passed**. The new export/API/quant suites contribute 29 cases. There are no CUDA tests
  in this accepted selection; every harness asserts CUDA remains uninitialized.
- **36 Node cases pass**, including 8 new tests that execute the actual JSX
  handlers/effects for downloads, abort, stale run responses, failures and retry.
- Offline ASGI requests exercise listing, default training bytes, evaluation ZIP,
  invalid variant, invalid bundle and sibling traversal. No server is started.
- Explicit `-m py_compile` and real imports cover all changed production Python
  modules, including API routes. OpenAPI variant defaults match the new
  `CHECKPOINT_DOWNLOAD_DEFAULTS`; the full training-default dictionary is unchanged.
- Final frontend type-check and isolated production build exit 0. Browser
  interaction was not performed. Source review includes API/types, defaults,
  ordinary downloads, error/retry/cancellation and run switching.

The first artifact test treated the common `(state, metadata)` reader result as
a bare dict; the corrected fixture uses the real API. The installed Starlette
TestClient and httpx are incompatible, and no async pytest plugin is enabled.
HTTP tests therefore use ASGITransport with `asyncio.run`, without installing or
upgrading dependencies. Those exploratory failures are excluded from accepted
totals. Accepted case IDs, source/log hashes and build receipt are recorded in
`data/moss_schedule_free_export_cpu_2026-10.json`.

The census keeps 407 top-level defaults / 447 rows. Four Schedule-Free/RAdam
controls and stochastic rounding now have bounded conditional acceptance;
`optimizer_cautious` and `optimizer_state_host_resident` remain
`shared_unexhausted` because their actual GPU update/allocation paths cannot be
verified on CPU.
