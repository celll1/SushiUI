# Portable external text-encoder identity and reuse plan

## Objective and constraints

Record the text encoder actually used by Anima training in its Full and adapter
checkpoints. Export only a versioned identity and verified public HF locator;
never export local directories, usernames, cache paths or authentication data.
Generation and training continuation resolve that identity before legacy discovery.
run185 stays stopped; no backend restart, production config mutation or generated
examples in commits. Work on `codex/portable-te-provenance` in the already attached,
clean worktree. Commit this plan before implementation.

## Design

1. A shared, CPU-only component identity/index service records SHA-256 and size of
   an exact standalone artifact or a deterministic manifest of directory weights
   and required config/tokenizer assets. Hash files as streams without allocating
   model tensors. Cache only while physical file identity, size, mtime and ctime
   match. Use atomic writes and interprocess locking; detect changes during reads.
   Existing header-based catalog hashes remain catalog identifiers, not proof of
   exact weight equality.
2. Checkpoint metadata contains schema version, component kind, hash algorithm,
   content digest and an optional public `repo_id`/immutable revision/repo-relative
   path. Validate a strict allowlist and reject local paths, traversal, URLs,
   credentials and malformed declarations. Unknown provenance stays unknown.
   A known official Anima artifact can acquire its public locator only after its
   real digest matches the official published checksum. Do not infer origin from
   a filename or claim that another repack has identical bytes.
3. The user-local index stores physical locations separately. Resolve declared
   identity from indexed files, caller candidates, configured model/store roots
   and the existing HF cache; borrow in place without copying or deleting source
   files. Check headers before hashing unrelated large candidates. No repeated
   downloads, network probes or tensor loads during lookup. Metadata is untrusted
   and never authorizes a download. Missing/mismatching identity requires explicit
   selection; an explicit compatible replacement is deliberate and does not
   overwrite the checkpoint's declaration.
4. Anima owns Qwen geometry and companion layouts; shared modules own identity,
   hash/index reuse and portable validation. Capture actual component provenance
   on training load and export it from Full/LoRA/ReLoRA/Control save paths which
   use the Anima adapters. An existing declaration is not silently replaced on
   resume. Legacy checkpoints retain checked discovery because no historical
   training identity can be reconstructed with certainty.
5. Review `te_store` reuse before download. Reuse configured HF-style component
   directories by declared encoder config plus complete weight manifest; preserve
   PiD's optional-caption behavior. Expose Anima's explicit load-time TE selection
   through existing load contracts and UI, with openapi/default/type consistency
   and actionable resolution errors. Keep explicit selection possible even when
   the main model cannot finish loading.

## Verification and acceptance

- CPU: metadata round-trip/privacy/malformed and hostile locators; moved/renamed
  files; digest mismatch; identity-priority over filename; legacy behavior;
  borrow/no copy/no network/no model instantiation; HF cached snapshots; sharded
  manifests/missing shards; cache invalidation and concurrent writers.
- Training save/load and public API preflight: Full and adapter metadata,
  continued declaration, explicit replacement, no swallowed provenance errors.
- Compile every changed backend module and real API import with CUDA uninitialized.
  Run meaningful existing component/Anima/store tests. Review frontend state,
  load errors, persistence and cancellation; type-check and isolated build.
- Read-only actual local Qwen checksum/index hit demonstration without changing
  run185 or publishing machine paths. Keep local receipts ignored and inventoried.
- Document shared versus architecture-specific ownership, privacy, migration,
  missing-component recovery, guarantees and boundaries. Commit implementation and
  audit. Main integration/backend publication and real-weight GPU acceptance are
  separate later actions; this request does not require production restart.

## Public reference

Official Anima standalone Qwen artifact:
https://huggingface.co/circlestone-labs/Anima/blob/e26179e4b23bcb3a9e91b4ad2961a76ab9644d43/split_files/text_encoders/qwen_3_06b_base.safetensors

Published SHA-256: `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`.
The checksum identifies that artifact, not arbitrary Qwen3-compatible encoders.


## Implemented outcome

Implemented portable Anima Full/LoRA/ReLoRA references, exact local/HF-cache
reuse, explicit owner recovery before teardown, load-time API/UI selection,
checkpoint continuation and pinned-default shared TE borrowing. Gemma acquisition
now selects one sharded representation instead of downloading its monolithic
duplicate too. CPU, frontend and real-file hash evidence are recorded in
[the audit](../audits/PORTABLE_TE_PROVENANCE_2026_10_28.md) and
[implementation specification](../guides/PORTABLE_TE_PROVENANCE.md).
run185 remains stopped. Existing checkpoints, main and the serving backend are
unchanged; actual generated examples are excluded from Git.
