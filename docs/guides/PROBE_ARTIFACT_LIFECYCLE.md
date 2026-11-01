# Probe artifact lifecycle

Agents keep the machine-local probe inventory current whenever they create or
change probe artifacts. The canonical ledger is `local/probe_inventory.json`
in the main checkout. `tools/probe_inventory.py` resolves the common Git
directory, so invoking it from another worktree updates the same ledger.
Absolute machine paths belong only in this ignored ledger and local reports.
Every ledger write also refreshes its adjacent `probe_inventory.csv` view.
The JSON, CSV, lock file and local reports are ignored by `local/*`; never
force-add them to Git. Only the maintenance tool and shared procedure are
version-controlled.

The ledger covers generated samples, debug previews, comparison sheets, latent
traces, probe checkpoints, optimizer/resume state, converted or downloaded model
copies, temporary reference clones and isolated build output.
Register separate artifact roots when their retention needs differ; avoid
registering an entire worktree or shared cache as disposable output. Shared
caches and unmerged worktrees remain protected unless the owner separately
authorizes a specific action.

Generated samples must respect the [documentation publication rules](../README.md#content-rules).
Recognizable third-party characters or identifiable existing works remain in
ignored output directories, including their screenshots, crops, grids, embedded
data and decodable latent/tensor equivalents. Registering an artifact does not
authorize committing it. Track methods, hashes and aggregate measurements;
inspect staged content before committing a report. This publication rule also
applies to text-only generations without a teacher image.

## Required updates

1. Register paths **before** a probe writes large artifacts. Record the owning
   chat/session, purpose, artifact kind, state, and a specific retention reason.
   A path that does not exist yet can be registered.
2. Refresh after each checkpoint/save/conversion batch and before the next
   expensive stage. A controlling agent owns these updates for a long-running
   probe; arrange refreshes at its save/progress boundaries while it runs.
3. Refresh before reporting results, handing work to another session, or
   ending a turn that creates or changes artifacts. Include newly used
   temporary locations outside the checkout. Do not leave an earlier disk
   report presented as current.
4. At completion, failure, cancellation or supersession, decide whether resume,
   comparisons or an outstanding acceptance gate still need each artifact.
   Keep artifacts with an explicit reason and a concrete release condition.
   Do not mark an artifact disposable merely because the process is idle,
   the file is old, or the probe failed.
5. As soon as those needs are satisfied, set `cleanup_proposed`, refresh its
   capacity, and proactively propose deletion to the owner in that turn or
   handoff. Identify full paths, measured size, the satisfied release
   condition, and any remaining dependencies. This state never authorizes
   deletion by itself.
6. After authorized cleanup, refresh, record `cleaned` with the deletion audit
   location, and report actual remaining bytes. Preserve source, configuration,
   useful evidence and Git metadata even when they share an artifact directory.

Each session updates its own entries and checks related entries before using
another probe's artifacts. Status writes are locked and atomic. Refresh merges
measurements without overwriting concurrent retention/status decisions. The
ledger is an agent-maintained inventory, not a background watcher or proof that
a path is unused.

## Commands

Use the repo virtualenv interpreter (`venv/Scripts/python.exe` on Windows;
`venv/bin/python` on POSIX). Run these examples from a checkout root, replacing
the conspicuously synthetic placeholders with actual values:

```powershell
venv/Scripts/python.exe tools/probe_inventory.py register --id "probe-example-checkpoints" --path "<ABSOLUTE_PROBE_OUTPUT>" --owner "<CHAT_OR_SESSION_ID>" --purpose "<MEASURED_QUESTION>" --kind "weights-and-optimizer" --state running --reason "Required until checkpoint restoration and sample parity pass"
venv/Scripts/python.exe tools/probe_inventory.py refresh --id "probe-example-checkpoints"
venv/Scripts/python.exe tools/probe_inventory.py status --id "probe-example-checkpoints" --state retained --reason "Keep until the pending resume acceptance completes"
venv/Scripts/python.exe tools/probe_inventory.py status --id "probe-example-checkpoints" --state cleanup_proposed --reason "Resume and sample acceptance passed; results retained in the audit; awaiting owner authorization"
venv/Scripts/python.exe tools/probe_inventory.py refresh --id "probe-example-checkpoints"
venv/Scripts/python.exe tools/probe_inventory.py list --csv local/probe_inventory.csv
```

Use a stable ID for each artifact root; do not create another entry for the
same path on every refresh. `refresh` without `--id` measures all registered
paths. `protected` denotes source, shared assets, or explicitly excluded
worktree material. `cleaned` means the approved artifacts were removed; small
source/configuration remnants can still exist. Register a new probe separately
if it reuses a cleaned directory.

Measurement is metadata-only and never loads a model or touches CUDA. On
Windows it uses file allocation sizes and file IDs to count hardlinks once;
on POSIX it uses allocated blocks. Junctions and symlinks are not followed.
Rows can overlap and must not be added without checking containment and shared
hardlinks. Reclaimable estimates exclude links outside the measured root,
directory metadata and the effect of open handles. Measurement failures are
reported, not treated as zero usage. Check the measurement timestamp; live
training can grow output between measurements.

## Authorized cleanup

Every deletion requires a **fresh dry run before any file is removed**, even
when the owner has already approved the scope. Save an inspectable manifest
with full paths, reasons, expected metadata, per-drive size, and protected
entries. Report its result, then execute only that reviewed manifest within
the already authorized scope. A new approval is unnecessary for an unchanged
scope that the owner has explicitly authorized.

Recheck running processes, active model/training paths, resume/acceptance
dependencies and worktree integration. Resolve every target inside the named
approved directories. Do not traverse links, recurse into reference source
repositories, delete source/configuration or touch shared caches or unmerged
worktrees. If files or ownership changed after the dry run, skip them and
refresh the manifest rather than broadening deletion. Record what was removed,
what was preserved, and before/after free space. The inventory tool itself has
no delete command.
