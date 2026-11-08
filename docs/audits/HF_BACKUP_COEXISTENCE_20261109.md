# Hugging Face backup coexistence repair

## Cause and scope

Periodic uploads stopped because the owned repository contained a manually
added backup outside `sushiui-checkpoints.json`. Both publication and retained
member verification rejected every unmanaged path, blocking the entire upload.
The ordinary checkpoint was saved successfully. A previously uploaded larger
step was unrelated: retention already orders checkpoints by publication, not
numeric step.

The repair belongs to the architecture-neutral CPU upload worker. Training,
checkpoint serialization, defaults and request fields are unchanged. The
existing retry endpoint starts a fresh worker from the repaired source without
restarting the backend or training process.

## Retention contract

- Add and retire only files owned by the manifest. Existing backups and README
  stay outside checkpoint retention counts and are not re-uploaded.
- Compare unmanaged file names, sizes and Git/LFS hashes after publication and
  history compaction. Refuse a destination that collides with an unmanaged file
  or its parent/child path instead of overwriting it.
- Protect LFS objects referenced by every current file, including unmanaged
  backups. A backup sharing an evicted checkpoint's object keeps that object
  alive. Delete only recorded retired owned objects with no current reference.
- Preserve owner, parent-commit, hash, dedicated-main ref and retry checks.
  Repositories without an owned manifest are not adopted automatically.

Configured history compaction still replaces main's history. Keeping a backup
file's current content does not preserve its earlier commits.

## Verification

The complete upload regression module passed **73 CPU cases**, including a
larger-to-smaller step rollback, subsequent periodic retention, distinct/shared
backup objects, non-LFS backups, path collisions, changed-backup fault injection
and recovery from a lost commit response. Syntax compilation and a real backend
import passed without CUDA initialization. A worker subprocess test also proves
that the upload worker imports no torch.

Frontend upload settings, status refresh, retry and request cancellation were
reviewed; their contracts did not change. Direct type-checking encountered four
stale generated `.next` references to deleted local probe pages. The official
isolated type-check passed with zero diagnostics and exit code 0. No frontend
source or serving output was changed; a production build and browser acceptance
were not needed for this worker-only repair.

## Production acceptance

The official retry endpoint promoted the latest pending checkpoint, step
250000, over the blocked older job. The fresh CPU worker completed publication,
history compaction and LFS reclamation. The uploaded model was **9,070,612,392
bytes**; its remote LFS SHA-256 and size matched the receipt produced from the
pinned ordinary local checkpoint. The local source's identity, size and
modification time also remained unchanged.

The existing backup retained exactly the same path, size, Git blob and LFS
SHA-256. Remote LFS inventory contained exactly the current checkpoint object
and backup object. Only the retired owned checkpoint object was deleted under
the existing keep-one policy. Main had one commit; public visibility and manual
gating were preserved. The owned manifest contained only step250000, with the
backup still outside automatic checkpoint management.

Training continued in the same process with identical saved configuration,
advancing from step250142 at preparation to step250205 at acceptance; the loss
was finite. Neither training nor servers were stopped or restarted. The repaired
upload worker remained running for subsequent periodic jobs; the running
trainer's unchanged enqueue code starts the same repaired worker on future saves.
No architecture-specific publication exception was added.

Raw configuration, queue snapshots, fingerprints and upload receipts remain in
ignored local evidence. No model copies or GPU probes were created.
