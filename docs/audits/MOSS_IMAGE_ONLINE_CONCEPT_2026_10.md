# MOSS online concept ordering and exposure plans

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `52415266`.

MOSS online epoch-crop images now join the ordinary source pool before the final shared concept plan is built. Collection intervals count batches in the ordinary-only concept forecast; each available compressed source is captured once per post/content identity. Character/Artist classification, focus/background placement, replay and exposure multipliers then operate on the combined snapshot. This does not grow the text encoder vocabulary.

| Surface | Implemented behavior | Acceptance / boundary |
|---|---|---|
| Combined classification | Existing shared concept builder sees ordinary plus captured tag metadata | Online sources can introduce eligible labels or change ordinary membership at a frequency threshold |
| Exposure identity | Optional logical source identity is distinct from the owned media path | Concept hashes, multiplier/replay seeds, caption processing and text-buffer identities remain stable after moving the run folder; ordinary paths retain their old identity |
| Captions | Captured online caption controls remain separate from source-dataset controls; record construction is isolated from global caption RNG | Per-exposure caption RNG uses canonical identities; saved schedules bind resolved captions and occurrences |
| Durable replay | Journal stores the online source pool, final concept state and ordered per-batch source/caption/exposure rows | Rebuilding must match both shared state/digest and recorded rows; training-state JSON and optimizer reference must agree |
| Batch counts | Generic source-size guard remains separate from dynamic final batch counts | Existing strict signature/manifest checks remain active; final concept-state and cursor checks still cover the actual schedule |
| Curriculum / totals | Warmup uses actual final concept batches times MNT; future counts estimate ordinary-only concept plans | Effective batch delta can be signed because regrouping may merge partial batches; complete-epoch boundaries and explicit step limits remain the contract |
| Four training methods | LoRA, Full, conditional FP32 ReLoRA and native Control use production CPU model/trainer/optimizer paths | Packed parent/hybrid U-Net, live Qwen and MNT2/GAS3 pending-gradient continuation; independent pixel and saved artifact checks bound the tested matrix |
| Public options | Existing concept and online settings; no new REST parameter/default | MOSS requires epoch crops/bucketing for durable online concept plans; other architectures retain their online-concept refusal |

Keep `.moss-online` with training checkpoints. Recorded snapshots replay; unrecorded future external inputs remain fresh. Effective concept policy, seed, source plan, physical crop grids and final occurrence/caption order bind exact continuation. The final combined catalog may regroup ordinary sources; injected image count and effective training-batch delta are deliberately different quantities.

The noncrop online path has no source journal and still refuses this combination. Priority plus concept ordering, dataset rebase, schedule extension and arbitrary runtime-policy changes remain separate work. Live service, official-weight GPU quality/VRAM/speed and owner semantic frontend build/browser acceptance are pending. The full MOSS objective remains active. Earlier audits retain their historical cutoff; this audit supersedes their online-concept refusal only within the new epoch-crop contract.

Accepted source/log hashes are recorded in the receipt（非公開証跡）.

## CPU acceptance scope

Final acceptance: 260 cases across the 11-module regression plus five existing-contract cases, all passed with zero skips. The 10 frontend contracts and TSX syntax checks passed. Explicit `-m py_compile`, real imports, unchanged defaults and 46 crop/curriculum/online OpenAPI default checks passed with CUDA uninitialized. See the receipt for exact per-file counts and source/log hashes.

The two new test modules exercise four public create/edit/YAML/preflight methods and malformed training/optimizer/policy/seed/count proofs. Production trainer tests use tiny production components with frozen packed parent/hybrid DiT weights, explicit floating ownership for Full/ReLoRA, live Qwen, batch size one, MNT2/GAS3, outpaint Control, moved run folders and actual saved generation artifacts. Fixed multiplier, plain order and uniform multiplier with drawn seed plus a synthetic frozen REPA teacher are covered for all four methods. Traces compare exact clean latents, text/masks, times and applicable Control/loss-map tensors; weights, named pending gradients and optimizer moments use 1e-6 tolerances. REPA pixels are checked against an independent PIL crop/resize oracle and projector state is compared after continuation.

Epoch-based totals are checked against two complete recorded schedules; resume starts in the second epoch. A separate 15-ordinary-plus-one-online, batch-size-four oracle makes a fourth label eligible: six partial ordinary batches become four complete combined batches, producing a -2 effective delta per epoch. Two warmup epochs and -4 cumulative delta replay after old history is pruned. A transport-mocked real collector worker checks the combined LoRA path; remote service access is outside this acceptance.

Frontend static review covers existing request types and schema defaults, restored settings and late schema arrival, create/edit submission, existing error/cancellation paths, the MOSS-plus-crop journal hint and TSX syntax. No new control, default, operation or cancellation lifecycle is introduced. Owner-run semantic build/typecheck and browser acceptance remain pending. The generated census still covers 406 top-level defaults / 446 rows; 49 shared rows remain unexhausted and eight controls remain pending/refused.

Selected live text paths are accepted here. Frozen disk-cache/window/prefetch, other topology/dtype/codec combinations, generated Control preprocessing, dataset rebase, schedule extension and future-arrival equivalence need their own combined-path acceptance. Existing separate-feature audits are not evidence for these cross-products. Main remains at `4ca8280e`; no new common U-Net change has landed since the preceding inspection.
