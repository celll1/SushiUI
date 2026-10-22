# MOSS decoder CPU-job recovery

2026-10-20, `codex/moss-image`, after `ce23c2d7d`.

## Delivered behavior

The existing decoder-only model rebind and decoder-bound adapter rebind remain
cancellable CPU threads. Their latest accepted job is now recorded under the
configured outputs directory at `moss_offline_jobs/decoder.json` or `adapter.json`.
The journal contains its canonical request, UUID, phase/progress, terminal
result/report and private owner process creation time plus thread name. Only the
latest job of each kind is retained; model tensors and optimizer state are not
stored here.

Records use atomic replacement and a per-kind cross-process file lock. Starting
a second manager cannot replace a verified live or unresolved owner's job.
Progress/result memory is committed after its journal write succeeds, so an
invalid terminal report can still become a valid failed receipt. Failed queued
persistence does not leave an unstarted job as the manager's active memory state.
Stale writers cannot overwrite a newer job UUID.

A fresh manager restores completed/failed/cancelled receipts, including request
and output/report, with `recovered=true`. A nonterminal receipt becomes failed
only after confirming process exit/PID reuse or absence of the matching local
thread. A live foreign process, access denial or another manager's active thread
returns `unknown`. It is not inferred complete or automatically restarted.

Journal reads are bounded to4 MiB plus one detection byte. The schema validates
owner identity, absolute request paths, UUID, state, response text/counter/report
and recovery types. Duplicate keys, excessive nesting, nonfinite values and
linked journal paths are refused. Unreadable journals return unknown without
old cached requests, paths or reports, so UI run guards cannot rely on stale
ownership. A completed receipt records historical publication; it is not a
fresh verification that a user has retained every artifact file afterward.

The existing REST paths and request bodies remain unchanged. OpenAPI and
frontend job types include `unknown` and optional `recovered`. GET returns the
recoverable state. DELETE returns409 for an unreadable journal, unresolved owner
or changed UUID. POST refuses unresolved owners or invalid journals and does not
replace their evidence. Existing idle/start/stop behavior remains unchanged.
No request default is added.

Both monitor controls explicitly label unknown ownership as unverified instead
of a running phase. They display restored state, keep new conversion and related
run operations blocked for unknown ownership, and prevent unknown-job cancel
handlers from sending a request even if invoked directly. Completed results
remain selectable; interrupted jobs show their error and require an explicit
new request. No conversion is automatically relaunched.

## CPU and UI evidence

`moss_image_offline_job_recovery_test.py` covers58 cases across both job kinds:

- All terminal states recover UUID, request and report in a fresh module manager;
  returned objects cannot mutate the canonical stored request.
- Missing local thread, absent PID and reused PID become interrupted failures.
  Denied ownership, a live foreign owner and an unowned local live thread stay
  unknown without journal replacement or cancellation.
- Two actual short-lived venv Python child processes verify that foreign process
  liveness stays unknown until authoritative exit. These are not backend-server
  restarts and execute no model/GPU code.
- Invalid JSON, excessive size/nesting, duplicate keys, bad format/request/owner,
  list-valued state, object-valued errors, boolean counters and nonboolean
  recovery flags are refused without overwriting evidence.
- A fresh manager observes a real active thread conservatively, then reads its
  persisted completion. Two simultaneous managers accept exactly one worker.
- Storage failure before worker launch preserves idle memory. Invalid result
  metadata does not poison the later failure receipt. Stale writers cannot
  replace a newer UUID.
- Existing published bytes without a terminal receipt are preserved and are not
  inferred complete. Corrupt REST status returns unknown; cancellation is409.

The existing28 decoder-only and49 adapter-conversion cases also run, including
actual tiny-model exports, calibrated/swapped codecs, completion, conflict,
cancellation and the cancel-between-check/status race. Their job fixtures now
isolate journals in test-owned temporary directories. The synchronous race unit
supplies the live-worker handle that normal `start` establishes; its cancellation
ordering assertions remain active.

Eight added frontend cases execute the real components' handlers for restored
completion/failure, unknown live ownership and unreadable journals. They check
result display, explicit new submission, run busy propagation, disabled cancel
and direct-handler suppression. Existing race, stale-response, edit/path and
related-run tests remain enabled. Source review covers types/OpenAPI, defaults,
state transitions, cancellation, errors and operation guards.

Final CPU regression: **135 passed** (58 new recovery cases and77 existing
conversion cases), zero failed/skipped. Frontend: **200 passed** including eight
new recovery cases. Isolated type-check/build both exit0, with zero type
diagnostics. OpenAPI recovery schemas validate separately.

See machine evidence（非公開証跡） for final
CPU/frontend counts and isolated type-check/build results. Changed Python is
compiled and the real route/trainer imports run with the `AGENTS.md` CUDA guards;
CUDA remains uninitialized. Existing pytest and Diffusers deprecation warnings
are not suppressed.

## Remaining boundary

Backend exit still interrupts the daemon conversion thread. This feature restores
its durable result/status; it does not resume the computation or reconstruct a
missing terminal success receipt from output files. Interrupted staging folders
and already published output are not automatically deleted or adopted. Unknown
or corrupt ownership needs inspection, not a guessed idle/completed transition.

Verification uses fresh manager namespaces, actual worker threads, ASGI requests
and real child-process liveness. No running backend/frontend server was restarted.
Real application restart and live-browser acceptance remain pending, as do the
model's broader official-weight GPU quality/memory/speed gates. No deployed
weights are changed. Main remains `31d89e2e4`. The training option census stays
409 top-level defaults /449 rows because this adds no training option.
