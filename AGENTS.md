# AGENTS.md

SushiUI is a Stable-Diffusion-style web UI: a FastAPI backend (`backend/`)
driving 20 generation architectures — 14 image (SD1.5, SDXL, Z-Image, Flux2,
Anima, Lens, Krea2, Qwen-Image 2.1, Ideogram4, MiniT2I, SenseNova U1.5, Ming-Image 0.1, Iris-3B, MOSS-Image), 2 video (LTX-2.3,
MiniMax-H3, both of which also generate audio jointly) and 4 audio (ACE-Step
1.5, MiniMax Music 3, YuE2, ACE Music V1 Flash) — plus LoRA / full-parameter / tagger / VAE-decoder
training, and a Next.js frontend (`frontend/`). The authoritative *generation*
list is `ModelType` in `backend/core/model_loader.py`; the authoritative
*training-capable* list is `ARCH_REGISTRY` in
`backend/core/training/arch/__init__.py` (19 entries — MiniMax Music 3 is
generation-only; YuE2 trains Phase-A ABC-planner LoRA and conditional dense-BF16 Full;
ACE Music V1 Flash trains plan-stage language-model LoRA and Full). SenseNova U1.5 trains LoRA and either
MoT half by full parameter, refuses `relora` and `controlnet`, and carries a
per-run contract enforced before the model loads — the contract itself lives in
`docs/guides/SENSENOVA_TRAINING_DESIGN.md`, and a copy here has already drifted
once. `docs/guides/MINIMAX_MUSIC3_DESIGN.md` covers MiniMax Music 3's
generation-only boundary; YuE2's shipped boundary is recorded in
`docs/guides/MODEL_FACTS.md`.
Iris-3B has native RGB generation, Style/Guide/Control, float RGB loops and
public Full/LoRA/ReLoRA/native Control training, including text-decoder training.
Packed checkpoints and residual/hybrid U-net paths have bounded CPU evidence.
Generation block compilation is request-scoped; physical CUDA/Inductor and owner
UI acceptance for new compositions remain separate gates. See
`docs/guides/IRIS_3B_DESIGN.md` and the training option census for current boundaries.
Per-architecture facts are
in `docs/guides/MODEL_FACTS.md`. **Adapters are an architecture-neutral
subsystem**, `backend/core/adapters/`, which architectures install
through. Which `(algorithm, weight_decompose)` pairs an architecture accepts is
decided by the two tables in `backend/core/adapters/capability.py` — one for
generation, one for training — and nowhere else. See
`docs/guides/LYCORIS_ADAPTER_DESIGN.md`. Every capability is reachable through the
versioned REST API under `/api/v1` (see `openapi.yaml`), so agents can drive
and verify most changes without touching the UI. This file is the durable,
checked-in subset of repo conventions for coding agents; read it before making
changes.
Ming-Image 0.1 has native Design/Layer generation, package inspection and
public DiT/caption-bridge LoRA and full-parameter training. CPU integration,
checkpoint restoration and batch-boundary continuation are verified;
source/wiring parity is audited; owner UI/build and official-weight GPU acceptance
remain pending. See `docs/audits/MING_IMAGE_01_PARITY_AUDIT.md` and
`docs/guides/MING_IMAGE_01_DESIGN.md`. Layer's frame axis denotes ordered
RGBA image layers, not video; the training registry has 19 handlers.

## Non-negotiable rules

- **`backend/api/param_defaults.py` is the single source of truth for every
  API default value.** `GENERATION_DEFAULTS`, `TRAINING_DEFAULTS`,
  `TAGGER_TRAINING_DEFAULTS`, `STYLE_TRAINING_DEFAULTS`, and
  `VAE_TRAINING_DEFAULTS` back the Pydantic/`Form()` defaults in
  `backend/api/routes.py` (style runs: `backend/api/style_training_routes.py`)
  and are exposed to the frontend via the `/schema/generation-defaults`,
  `/schema/training-defaults`, `/schema/tagger-training-defaults`,
  `/schema/style-training-defaults`, and `/schema/vae-training-defaults`
  endpoints. Never hardcode a default anywhere else.
- **API changes are openapi-first.** `openapi.yaml` is kept in full sync with
  `backend/api/routes.py`; update the spec (paths, schemas under
  `components/schemas`, examples) as part of any endpoint or parameter
  change, not as an afterthought. See `docs/guides/ADD_A_PARAMETER.md` for
  the full parameter checklist.
- **Never start, stop, or restart backend/frontend servers directly.** The
  backend restarts itself via `POST /api/v1/system/restart-backend`. If the
  backend does not appear to be running, ask the repo owner to start it —
  do not run `python main.py`, `npm run dev`, or similar yourself.
  **Backend restarts through this API need no additional owner confirmation.**
  Check training activity first; if a run is active, wait for its normal
  completion and verify that outcome before restarting. Do not stop a run just
  to restart the backend without separate authorization.
- **Always use the repo's virtualenv Python**, resolved relative to the repo
  root: `venv/Scripts/python.exe` on Windows, `venv/bin/python` on POSIX.
  Never invoke a bare `python`/`python3` or a system interpreter.
  On this Windows checkout the venv launcher names its base Python 3.11 in an
  `Unable to create process` message when sandbox execution is denied. That is
  not evidence of global-Python use; rerun the same venv command with the
  required execution permission instead of re-diagnosing the interpreter.
- **After any backend edit, verify with both `python -m py_compile` on the
  changed files and a real import** (e.g.
  `venv/Scripts/python.exe -c "import backend.api.routes"`) — `py_compile`
  alone misses module-load-time `NameError`s and similar failures.

  Importing the trainer or pipeline stack creates a CUDA context, which is
  unwelcome while the owner's run holds the GPU — but that is not a reason to
  skip the import. Stub the one trigger and it completes with the GPU
  untouched. `CUDA_VISIBLE_DEVICES=""` does not work: diffusers raises
  `Invalid device id`.

  ```python
  import torch
  torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
  torch.cuda._lazy_init = lambda *a, **k: None
  torch._C._cuda_init = lambda *a, **k: None
  import core.training.base_trainer  # cwd backend/, or PYTHONPATH=backend
  assert not torch.cuda.is_initialized()
  ```
- **Agents run frontend type-checks and, when practical, production builds.**
  Use installed local dependencies; do not install or upgrade packages just to
  make a check pass. `npm run verify` in `frontend/` checks an isolated working
  copy; add `-- --build` for a full Next build without touching the serving
  `.next` directory. See `docs/guides/FRONTEND_VERIFICATION.md`.
  Retry sandbox-denied execution with the required permission. Distinguish
  infrastructure failures from source errors, fix regressions within scope,
  and report existing failures honestly. Never suppress lint/type checks or
  relax compiler settings to claim success. Server lifecycle rules still apply.
- **API-centered verification does not replace frontend/UI static review.**
  For UI-facing changes, agents must review frontend types and API contracts,
  defaults, state transitions, cancellation, error handling, and operation
  paths. Report source review, type-check, build and browser results separately.
  A build or type-check is successful only on exit code 0. Existing unrelated
  failures must be recorded, but need not stop implementation or API verification
  unless they are a concrete critical blocker.
- **Commit style:** a concise, imperative summary line, optional body
  explaining the "why", and a `Co-Authored-By:` trailer identifying the
  agent. Follow the existing history (`git log --oneline`) for tone.
- **Keep comments short.** Reading one is a cost paid by every future reader.
  A comment earns its place by stating a constraint, a measured number, or a
  trap a plausible simplification walks into — not by restating the code,
  narrating the investigation, or reproducing what a design doc owns. Link to
  the durable note instead. Prefer one sentence; re-read and cut before you
  finish. Trim older over-written comments when you are editing that file
  anyway, not in a separate sweep.
- **Account for probe disk usage throughout its lifecycle.** Before creating
  probe weights, optimizer state, converted models, large temporary clones or
  build outputs, register their absolute paths in the main checkout's ignored
  `local/probe_inventory.json` with `tools/probe_inventory.py`. All worktrees
  share this ledger. Keep the ledger, companion CSV, locks and local reports
  untracked under `local/*`; never force-add them. Refresh after
  checkpoint/save/conversion batches, before a handoff or final report, and
  after cleanup. Record the owning session,
  purpose, state and concrete retention reason; never infer that an idle
  process or an old timestamp means an artifact is disposable. When resume,
  comparison and acceptance no longer require the artifacts, mark
  `cleanup_proposed` and proactively propose deletion with measured capacity.
  Future deletion requires owner authorization and a fresh dry run; preserve
  active artifacts, unmerged worktrees, shared caches and source code. See
  `docs/guides/PROBE_ARTIFACT_LIFECYCLE.md` for the procedure.
- **Keep recognizable character/work generations out of Git.** Never commit
  generated media depicting recognizable third-party characters or identifiable
  existing works, even when generated from text alone or rated general. This
  includes thumbnails, crops, comparison grids, screenshots, embedded/base64
  data and decodable latent/tensor equivalents. Keep them in ignored probe
  output directories; track methods, hashes and aggregate measurements instead.
  If identification is uncertain, keep the media local. Inspect staged content,
  not just paths or ignore rules. See `docs/README.md` for the publication rule;
  it does not restrict the owner's generation or training workflows.
- **Publish verification evidence without individual content.** Keep all
  per-item dataset/generated images, screenshots/grids, actual character/work/
  artist tags, exact prompts/captions, item/gallery IDs and image paths in ignored
  evidence. Public reports use synthetic case labels and measurements. Raw
  audit JSON stays private; reviewed source-derived contracts belong in
  `docs/reference/validation/`. Run `tools/doc_publication.py` with the repo venv
  on the working tree and with `--staged`; review prose and figure sources too.
- **Use synthetic fixtures in tracked tests and benchmarks.** Preserve the
  formats, shapes, encodings and edge cases the test needs with invented
  values. For checks that require real data, keep the fixtures, reference
  manifests, paths, IDs and exact text under ignored `local/` and use
  synthetic case labels in tracked code. Review tests, benchmarks and their
  fixtures in staged blobs and in every commit being pushed, including
  examples later replaced or deleted.
- **Agent inspection of real dataset images is rating:general only.** Verify
  current DB/API metadata and the exact source path before opening an image for
  an agent-operated acceptance probe or visual inspection. Reject absent or
  conflicting ratings; a filename or caption guess is insufficient. Preserve
  rating/item/path proof in ignored local evidence. This does not restrict the
  owner's ordinary training data or silently add a runtime rating filter.
  See `docs/guides/HYBRID_UNET_SSDIT.md` and
  `docs/decisions/VAE_SWAP_SAMPLING_METHOD.md`.
- **Use a minimal representative dataset for restart-path verification.** When
  initialization/restart checks need data, prefer a dedicated verification run
  or temporary derived config with the smallest sufficient subset. Preserve
  architecture, topology, source weights and named optimizer state. Record the
  original config and selected items; do not silently reset moments or weaken
  admission. Restore the full original dataset/config before production resume,
  and verify real production updates there. A subset-only update is not proof
  that the original production run was restored.
- **Keep one GPU validation window across implementation iterations.** If more
  GPU checks are likely after a change, keep the authorized production run
  stopped while iterating implementation -> validation. Resume only when the
  batch is complete; avoid repeated stop/restart initialization. Preserve the
  promised original-setting resume and verify actual finite updates afterward.
- **Yield long waits to a scheduled follow-up.** When a durable background job
  needs several minutes and no useful work remains, avoid repeated short
  polling and progress-only messages. If scheduling is available and authorized,
  save the process/output identifiers, completion criteria, recovery steps and
  remaining permissions; register and verify a follow-up near the expected
  completion time, then return the turn. Estimate that time from the current
  phase, observed progress/rate and comparable job history; do not default to a
  fixed five-minute check. Update the estimate or back off when evidence changes,
  and minimize checks that cannot lead to action. Report completion, failure or required
  input, and stop the follow-up when finished. Preserve any promised production
  resume and never describe scheduled work as already completed.

## Where to look for a given task

| Task | Read first |
|---|---|
| Add/change an API parameter | `docs/guides/ADD_A_PARAMETER.md` |
| Check frontend types/build without disrupting the running UI | `docs/guides/FRONTEND_VERIFICATION.md` |
| Understand a generation request end-to-end | `docs/guides/REQUEST_LIFECYCLE.md` |
| Find which file owns which responsibility | `docs/guides/ARCHITECTURE_MAP.md` |
| Add a new model architecture (incl. the extra surface a video arch needs) | `docs/guides/ADD_A_MODEL_ARCHITECTURE.md` |
| Per-architecture facts (CFG convention, VAE, attention, weight formats, measured performance) | `docs/guides/MODEL_FACTS.md` |
| SenseNova img2txt inference or caption/tag/mixed-objective training | `docs/decisions/SENSENOVA_TEXT_OUTPUT_DESIGN.md`, then `docs/guides/SENSENOVA_TRAINING_DESIGN.md` for the shipped boundary |
| Qwen-Image 2.1 generation or training | `docs/reference/architectures/qwen_image_21.md`, then `docs/guides/QWEN_IMAGE_21_DESIGN.md` for artifact and acceptance details |
| MiniMax Music 3 integration (vendoring rationale, capability refusals, frame-code state contract, weight formats) | `docs/guides/MINIMAX_MUSIC3_DESIGN.md` |
| Call the API directly (scripts, smoke tests) | `docs/guides/API_TESTING.md`, `examples/api/` |
| Create, retain, inventory or clean up probe artifacts | `docs/guides/PROBE_ARTIFACT_LIFECYCLE.md`, `tools/probe_inventory.py` |
| WebSocket progress messages | `backend/api/WS_PROTOCOL.md` |
| Training parameters / config | `backend/core/training/TRAINING_PARAMS_GUIDE.md`, `backend/core/training/API_REFERENCE.md` |
| Tagger inference, sidecar editing, or training | `docs/guides/TAGGER.md` |
| Anything adapter-related: LoRA variants, `backend/core/adapters/`, `adapter_type`, execution backends | `docs/guides/LYCORIS_ADAPTER_DESIGN.md` |
| Fine-tune a VAE (`training_method: vae_decoder`; decoder by default, encoder behind a double gate) | `docs/guides/VAE_TRAINING.md` |
| VAE decode behavior: tiling options, decoder non-locality, measured artifact facts | `docs/guides/VAE_DECODE_BEHAVIOR.md` |
| VAE-swap hidden capacity or common local latent refiner | `docs/decisions/LOCAL_LATENT_REFINER_DESIGN.md` (Anima application: `docs/decisions/ANIMA_LOCAL_LATENT_REFINER_DESIGN.md`; verification: `docs/audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md`) |
| Understand what a VAE fine-tune's crop policy and `resolution` feed the decoder, and how its memory/time scale (measured; checkpointing / activation offload / tiling are analysed, not all of them config keys) | `docs/guides/VAE_TRAINING_RESOLUTION.md` |
| Model architecture internals (SD1.5/SDXL/etc.) | `backend/core/training/MODEL_ARCHITECTURES.md` |
| Attention backend selection | `backend/core/docs/ATTENTION_PROCESSORS.md`, `backend/core/attention/registry.py` |
| Block swap / CPU offload during training | `backend/core/memory_management/BLOCK_SWAP.md` |
| Find any other doc in the repo | `docs/README.md`, `docs/guides/DOC_MAP.md` |
| Assess a paper/technique before integrating it | `.claude/agents/research-integrator.md` |

## Reusable subagents

**When the main agent is GPT-6 Astra (`gpt-6-astra`), it must not use any
subagents.** The main agent performs all implementation, review, verification,
and commit work itself. This rule takes precedence over the delegation,
independent-subagent audit, and consultant requirements below and in
`.claude/agents/*.md`.

Repo-specific subagent definitions live in `.claude/agents/*.md` (tracked in
git — see the negated `.gitignore` entries for `.claude/agents/`). Check there
before writing a one-off agent prompt from scratch. Each definition sets both
its model and its reasoning effort in frontmatter (`model:` accepts `opus`,
`sonnet`, `haiku`, `fable`; `effort:` accepts `low`, `medium`, `high`, `xhigh`,
`max`, subject to what the chosen model supports). A dispatcher may override
`model` per call, but not `effort`.

| Agent | Model / effort | Use for |
|---|---|---|
| `orchestrator` | opus / high | Planning and supervising multi-agent work; the only agent that commits |
| `arch-maintainer` | opus / high | Changes scoped to one architecture's backend, loader, or training adapter |
| `feature-worker` | opus / high | A scoped feature, parameter, or bug fix across backend/frontend layers |
| `code-auditor` | opus / high | Independent read-only adversarial review of a diff before commit |
| `research-integrator` | opus / high | Assessing a paper or technique before any implementation starts |
| `consultant` | fable / low | A second opinion on a decision — a different model, read-only, judgment not edits |
| `docs-maintainer` | opus / low | Keeping tracked docs in sync with actual code |
| `api-tester` | opus / low | Driving the running backend over HTTP to verify real behavior |

Implementation work defaults to opus at high effort: the repo's failure mode is
a plausible-looking edit to numerically sensitive code, which a cheaper reader
does not catch. Bounded verification-and-sync work runs at low effort. When a
decision is contested rather than unknown, ask `consultant` before spending an
implementation pass on it — a second opinion from the same model as the caller
is worth little, which is why that one agent is deliberately a different model.

## Checking generated audio

An agent cannot listen. `GET /api/v1/images/{id}/audio/report` (JSON) and
`.../report.png` (read the image) give a gallery song's estimated key over time
and chords, measurements at every edit seam, noise ranges and how it starts and
ends, onsets per second, with its edit spans and inputs; for a song written from
an ABC score, each score section and key region measured on the audio (written
vs estimated key, chord match). Use them to screen API test output before
asking the owner to listen; what they can and cannot judge, and their measured
accuracy, are in `docs/plans/MEDIA_PLAYER_DESIGN_2026-12.md` §9. Acceptance stays
the owner's listening.

## About CLAUDE.md

`CLAUDE.md` at the repo root is the repo owner's personal, gitignored
development log and convention set (Japanese-language, includes local paths
and historical narrative). It is **not** checked into git and may be absent
in a fresh clone. This file (`AGENTS.md`) mirrors the durable, path-free
subset of those conventions that every agent needs regardless of clone.
