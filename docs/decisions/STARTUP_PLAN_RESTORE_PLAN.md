# Persist and restore derived concept planning state

Start from `5e79b1fdd` in the existing isolated `codex/production-prefill-analysis`
worktree. Keep run185 running and its weights/optimizer/config/sample/YAML
unchanged. No GPU execution, restart, main merge or scheduled continuation.

## Decision and boundaries

The current resume restores seed/cursor/RNG but recomputes count previews and
the complete epoch concept plan. Existing dataset fingerprints intentionally
omit captions, so they cannot key this memo. The last production logs have
100938 missing-tag-data items; tag-group lookup content must be included rather
than assuming explicit tag_data everywhere.

Persist only derived CPU results under a bounded run-local cache: exact count
previews for owner-proven fixed geometry, and non-packed complete epoch plans.
Store source indices, exposure descriptors and classification side effects;
rehydrate current item/dataset references and lazy captions. Do not serialize
model tensors, encoder output, live RNG or optimizer state. Original checkpoint
admission, plan-state comparison, cursor slicing, MNT/LR and RNG restoration
remain authoritative and unchanged. An epoch plan can serve multiple stop
positions; the original resume cursor is applied afterward.

## Implementation

1. Commit this plan before backend edits. Add one shared cache owner, with
   strict scalar schema, bounded gzip/JSON reads, integrity checks, atomic saves
   and bounded derived-only retention. Missing/corrupt/incompatible/unwritable
   caches fall back to the original planner. Computation errors/cancellation
   must propagate; no pickle or arbitrary object restoration.
2. Fingerprint ordered planner inputs including captions/tags/NL aliases,
   current geometry/references/native signatures, caption configuration,
   concept settings, seed/epoch/batch size and geometry context. Include the
   actual fallback tag-category mapping and Rating/Quality precedence when
   needed. Use running-code identities, not merely source-file hashes: agents
   may update main files while an older worker remains loaded.
3. Bind count caching only where preview geometry is deterministic and does
   not advance global RNG. Bypass dynamic crop/random geometry and native MOSS
   journal/curriculum ownership. Epoch caching consumes already prepared
   geometry, restores exposure groups and occurrence views, and bypasses packed
   provenance, duplicate identities and unsupported dynamic/object inputs.
4. Keep provisional random-seed preview behavior before checkpoint admission.
   Do not adopt an unverified sidecar seed. After normal seed restoration,
   reuse exact cached counts for that seed. Document this partial boundary;
   unchanged data alone does not imply a valid cache hit.
5. Explicitly suppress this new cache in the already prepared prefill
   comparison profiles so cold/warm planning cannot contaminate decode/key
   speed attribution. Keep its warm/cold restart GPU gates separate and
   grouped into a later authorized window.

## Acceptance

CPU tests must cover separate-process warm reuse, identical plan/state/group
side effects, caption/exposure/buffer-key identity, current dataset references,
global RNG and next AdamW update parity, all invalidation inputs, tag-map and
loaded-code changes, corrupt/truncated/oversized schemas, I/O failures,
cancellation, and unsupported-path fallback. Exercise the actual BaseTrainer
preview/build wiring and existing strict/rebase/packing/MOSS/other architecture
contracts. Run changed-file py_compile and CUDA-stubbed real imports, frontend
static checks, census and docs/link/source verification.

Benchmark hash/read/rehydration versus complete recomputation on declared
synthetic metadata in alternating cold/warm runs, including cold-write cost
and cache/RAM sizes. Register probes first. Do not extrapolate CPU timings into
GPU or full-production restart speed. Publish shared/native reasons and finite
future GPU warm/cold input/RNG/state/timing/recovery requirements, then commit.

## CPU implementation status

Implemented in `58351eda3`, with rebind allocations reduced in `70b6c330c`; [specification](../guides/STARTUP_PLAN_RESTORE.md),
[CPU acceptance](../audits/STARTUP_PLAN_RESTORE_CPU_2026_10_25.md) and
[finite physical queue](STARTUP_PLAN_RESTORE_GPU_QUEUE.md) separate completed
CPU work from future production adoption. The final key fingerprints the actual
fallback classifications of the relevant tags, including Rating/Quality
precedence, rather than sorting/hashing the entire unrelated category table.
The count path also bypasses custom instance bucket selectors. No GPU execution,
main integration or run185 lifecycle operation occurred in this stage.
