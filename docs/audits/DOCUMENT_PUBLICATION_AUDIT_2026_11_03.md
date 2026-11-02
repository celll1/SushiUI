# Verification-document publication audit

2026-11-03. This audit covers current documentation and reachable local Git
history. Its purpose is to remove individual image/tag evidence from published
verification documents while preserving methods and aggregate results.

## Findings

The starting tree contained 1,208 files under `docs/`, including 526 JSON files
and five PNG files. Two benchmark manifests contained 3,595 item records and
31,265 repeated tag entries. Other receipts and prose exposed actual tag names,
exact prompt/caption content, item identifiers and machine paths.

One PNG was a generated-image comparison grid containing four neutral animal
thumbnails. The other four current PNGs are numerical plots; their plotting
sources were reviewed and their exact hashes are pinned in the publication
checker. No recognizable-character pixels were identified in these current
documentation assets. This does not excuse the individual text disclosures.

The historical scan examined 7,062 selected document/media blob versions,
approximately 1.87 GB, reachable through the local branches, remote-tracking
refs, tag, stash and available recovery refs. A targeted private-name lexicon
matched 1,165 historical blob versions. These are detection counts rather than
a count of independent disclosures.

## Current-tree remediation

- Remove 520 raw audit JSON files and the generated-image grid from publication.
  Preserve exact originals, a path/operation manifest and SHA256 checks outside
  Git before removing the public copies.
- Move five reviewed test contracts and one generated inventory table to
  `docs/reference/validation/`. Retain only analytical schedule goldens and the
  synthetic topology graph from the two measurement-derived contracts. Keep
  runtime tests and the census generator pointing at these public references.
- Replace actual character/work/artist names with synthetic case labels.
  Keep exact prompts, captions, item tag lists, image identifiers and paths in
  private evidence. Preserve the measured method, counts and aggregate results.
- Replace real names in API documentation examples with synthetic names and
  synchronize the matching request-model example. API defaults, types and
  runtime behavior are unchanged.
- Extend the publication rules in `AGENTS.md` and `docs/README.md`; add
  `tools/doc_publication.py` and invoke it from the existing hygiene checker.
  Check actual staged blobs as well as working files.

The initial private backup contains 20,848,268 bytes. Additional text changes
remain recoverable from the starting commit. The backup is retained for owner
review and any separately scoped history migration; it is not a deletion
candidate.

## Verification

- Publication guard: current documents and actual staged content must report
  zero findings with the ignored audit lexicon. The lexicon itself is private.
- Fourteen guard tests cover unreviewed media, modified plot bytes, embedded
  image data, HTML/SVG and Markdown embeds, per-item JSON, identifiers, paths,
  private names adjacent to Japanese text and large numeric payloads.
- Five existing reference-contract tests pass, including regenerated training
  and model-option inventories. The source census reproducibility check passes.
- All nine changed/new Python modules compile and import with CUDA initialization
  stubbed; CUDA remains uninitialized. OpenAPI structural comparison confirms
  that its changes are confined to examples and prose.
- Markdown-link comparison introduces no new broken links. Five pre-existing
  broken links remain. The broader documentation hygiene suite already had
  5,704 findings before this change; publication acceptance is not a claim that
  the whole unrelated documentation baseline passes.

No production training, serving-model switch, server restart or GPU execution
is required for this correction. Owner changes remain outside the commit.

An examples review later found individual identifiers in three documents
immediately after Japanese text. The first checker used a Unicode word boundary
for IDs and missed that spelling. The identifiers are now private, the matcher uses ASCII boundaries,
and a regression test covers adjacent Japanese text. The isolated history
candidate must be updated and checked again with this amended guard; its earlier
zero-finding receipt alone does not establish acceptance of this follow-up.

## History boundary and limitations

A new correction commit does not erase earlier commits. The original refs and
other worktrees have not been rewritten. Any history-removal candidate must be
built and verified in an isolated copy; branch/tag/recovery-ref migration needs
an explicit scope because commit IDs and downstream ancestry change. No push
or original-object pruning is part of the current-tree correction.

The lexicon and dictionary-assisted review are detection aids, not exhaustive
semantic recognition of every possible character or work name. Publication
review must also inspect prose, structured fields and plotting sources. The
history scan does not cover unfetched remote refs, external clones, or objects
reachable only from reflogs/unreachable storage. The small API image fixture is
synthetic solid-color data and is allowed only by exact length and hash.
