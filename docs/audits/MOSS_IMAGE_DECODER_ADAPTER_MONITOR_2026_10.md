# MOSS decoder-adapter monitor controls

2026-10-20, `codex/moss-image`, after `7557e69f4`. Frontend integration with
CPU/static verification; no server lifecycle, GPU or deployed-weight changes.

## Delivered flow

Stopped/completed MOSS training monitors, and VAE monitors with explicit MOSS
paths, now offer decoder-bound LoRA/Control conversion. The form collects the
source model, decoder-rebound target, original adapter and new output directory.
It uses the existing required-path API; no endpoint/default/training option was
added. Full-run checkpoint candidates fill the source model; LoRA/ReLoRA/Control
run candidates fill the adapter. Both prefer Schedule-Free evaluation-x entries.
VAE runs do not mistake decoder checkpoints for adapter candidates.

The candidate refresh also reads the latest global decoder replacement result.
After decoder publication, use **候補を更新**, then **このモデルの組を使う** to
adopt its displayed source/target paths. This is an explicit selection, not an
automatic overwrite. Manual input, adapter selection and output directory remain
unchanged by late candidate replies. Listing failures preserve manual entry.

The form starts the CPU conversion, polls its global status, shows all four
canonical job paths and progress, cancels only the observed job ID, and exposes
the completed output path for selection/copy. It loads no generation pipeline
and starts no training. Copy and result labels identify the displayed job.
Pending/uncertain actions and failed status refreshes hide stale completion.

## State and conflict handling

Each component lifetime has an epoch, each status read a sequence ticket, and
reads have abort controllers. Old reads/actions cannot overwrite a newer run or
an accepted job. StrictMode replay leaves one poller. Unknown submission results
hold resubmission until status reconciliation; double clicks do not create two
requests. A stale cancel refreshes the replacement job without cancelling it.

An active job blocks the new conversion form globally. Its four paths determine
whether it also protects this monitor's run. Windows separators/case, UNC paths
and directory boundaries are handled by the same helper used by decoder
replacement. A sibling prefix such as `run10` does not belong to `run1`.
Incomplete requests or unknown status protect the run conservatively.
Unrelated global jobs remain visible without unnecessarily blocking this run.

Related conversion state disables start/delete/INT8-export buttons and guards
their handlers. Existing native-IO and decoder operations receive the competing
adapter state; the new form receives their state and INT8-export state. External
busy state is not reflected back as its own job state. These are monitor guards,
not a server-wide lock against other clients or a filesystem alias resolver.
The backend retains pair verification, input-change detection and atomic output.

## Verification and boundaries

- 137 frontend cases pass, including 24 new monitor cases and 113 existing
  API/helper, decoder, native-IO and training cases. Coverage includes selection,
  four-path transport, SF candidates, manual fallback, errors, polling, obsolete
  replies, uncertain POST, strict replay, cancellation identity, path boundaries,
  completion/copy, stale-result hiding and monitor handler wiring.
- The real CPU REST completion/conflict/cancel/schema case passes with guarded
  imports and CUDA uninitialized. Backend implementation is unchanged in this
  commit; converter arithmetic/training evidence remains in the prior audit.
- Source review includes required types/defaults, status/candidate lifetimes,
  cancellation/error paths, related-run protection, responsive grid/labels and
  competing monitor actions. Isolated type-check/build results are recorded in
  machine evidence（非公開証跡）: both exit0,
  with zero type diagnostics.
- Browser/layout interaction is not claimed. Backend-session crash recovery,
  official-weight GPU/quality, additional converter cross-products and training
  initialization/continuation remain separate pending acceptance.

The UI states the weights-only boundary: optimizer/runtime/cache state and
ReLoRA continuation files are not transferred. It neither resumes training from
the output nor silently selects/replaces an adapter in generation.

Main remains `31d89e2e4` (Anima Parent continuation documentation); no new shared
production code required porting during this change.

## Control new-run follow-up (2026-10-20)

Selected converted Control now enters new learning through the existing pretrained
field, saves initialization provenance and continues its own checkpoint without
the seed. See [acceptance](MOSS_IMAGE_CONTROL_INITIALIZATION_2026_10.md). This does
not transfer the original optimizer/runtime state or establish LoRA/ReLoRA
initialization.
