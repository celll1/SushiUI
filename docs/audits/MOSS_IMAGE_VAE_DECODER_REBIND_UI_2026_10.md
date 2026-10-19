# MOSS decoder rebind monitor controls

2026-10-19, `codex/moss-image`. CPU/static verification only; no server restart,
GPU use or deployed-weight write.

## Delivered flow

`MossDecoderRebindControls` appears in completed/stopped VAE run monitors and
completed/stopped MOSS Full monitors. It offers saved Full checkpoints (the SF
evaluation-x path is labelled and selected when available), raw VAE export
candidates, manual source/decoder paths and a required new output directory.
Suggested VAE exports require `encoder_trained === false`; unknown/encoder-trained
entries are not presented as frozen. EMA/live/unknown-EMA labels preserve the
sidecar's tri-state meaning. Empty draft fields are incomplete inputs, not new
API defaults. Existing three-field required requests remain unchanged.

The global job status now includes canonical `request` paths for every non-idle
state. That response field was added OpenAPI-first; nested snapshots and worker
arguments remain isolated. The card displays the observed source, decoder,
output directory and job ID. Cancellation targets that ID, including when a
job was started from another monitor. A changed job is refreshed after 409;
it is not automatically cancelled. Completed paths are readonly/selectable and
do not load a GPU pipeline.

The monitor holds start/delete/export only while a related job uses a path
within the current run's output directory (including output paths). Windows
slashes/case and whole directory boundaries are handled; unrelated jobs still
block a second global conversion but leave unrelated run controls operable.
Unknown status holds mutations until refresh. This UI path check is not a
filesystem ownership/security boundary; backend source snapshots and atomic
publication remain authoritative.

## Async behavior

- Status reads carry epoch/sequence tickets; a late GET cannot overwrite a
  newer start/cancel result. Forced refresh aborts a stuck read.
- Candidate requests are independently abortable; late lists never replace
  typed paths. Partial listing failures leave manual input available.
- Synchronous action refs prevent double submission before React rerenders.
  Lost POST responses hold retry until a verified status read reconciles them.
- Run changes/unmount abort readonly requests, clear polling and ignore late
  action responses. They do not cancel backend jobs implicitly.
- StrictMode effect replay leaves one timer. Error/success/result states remain
  separate; failed requests preserve draft values.
- A cancel arriving between the worker's initial check and running publication
  keeps `cancelling` instead of reverting to `running`.

## Verification

`frontend/tests/moss-decoder-rebind.test.cjs` exercises the actual component's
hooks using the repository's transpile/VM test pattern. It covers candidates,
manual paths, stale results, retries, cancellation, run changes, unmount,
StrictMode and run-directory boundaries. The existing MOSS/edit-preservation
contracts run alongside it. Type-check and production build use an isolated
copy and existing dependencies; no serving `.next` or compiler gates change.

Source review also covers runtime/API types, no new defaults, stopped/completed
method/architecture gates, readonly output use and native/export mutual gating.
Browser interaction against the owner's running branch is not claimed.

Final UI contracts: **89 passed** (18 new hook cases plus 71 existing MOSS/edit
contracts), exit 0 (`tmp/moss_decoder_rebind_ui_contracts.log`). Final backend
CPU acceptance: **28 passed**, exit 0 (`tmp/moss_decoder_rebind_ui_backend.xml`),
including canonical request/snapshot separation and the initial cancellation
race. Changed backend files compile and guarded real imports pass; CUDA stays
uninitialized. OpenAPI's response reference matches the unchanged required
three-field request contract; no new API defaults exist.

TypeScript and isolated production build both exit 0:
`outputs/frontend-verification/moss-decoder-rebind-ui-final/check-OPtKtx/report.json`
on the owner's verification volume. Machine-readable evidence（非公開証跡）
records scopes and remaining acceptance. Source review, hook tests, type-check,
build and live-browser acceptance are separate claims; the last remains pending.

## Boundaries

The underlying rebind remains a new artifact/new-run operation: optimizer/RNG
and old source-bound structural-adapter histories are not migrated. Job status
is backend-session scoped; restart/crash recovery is absent. Official-weight
quality, physical GPU behavior and live-browser acceptance remain pending.
