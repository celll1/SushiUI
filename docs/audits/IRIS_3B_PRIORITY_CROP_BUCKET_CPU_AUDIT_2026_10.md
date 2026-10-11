# Iris priority bucket/crop accounting — bounded CPU receipt (2026-10-11)

The Iris priority path used to disable epoch-dynamic crops. Its normal tail
was reselected through another bucket manager, losing crop/reference metadata
and potentially choosing a different multi-resolution canvas. Setup counted
physical items instead of priority repetitions. The new Iris image planner uses
assigned canvases and keeps complete item metadata for the prefix and tail.
The preview counts the same partition without consuming shuffle RNG.

For ordinary bucketed Iris priority (without resolution curriculum), initial
canvases use a path-seeded selection reused by setup. Crop-enabled priority
instead applies CropPlanner's per-item/epoch windows before classification.
It counts every planned epoch exactly, including bucket rounding and repeated
priority groups, before scheduler/DB targets and saves. Explicit total_steps
remains the requested bound. A crop resume compares batches_per_epoch with
the saved epoch's count, not the first epoch's potentially different count.
Already-known unfittable canvases are excluded from preview and execution;
new OOM exclusions during a run need further accounting acceptance.

The variable-count test exposed a shared loop defect: batch_size was overwritten
by latents.shape[0]. A small bucket tail therefore changed the next epoch's
configured batch partition. Per-pass null-label/timestep consumers now use
current_batch_size while the configured planning size stays unchanged. This
fix also applies to other architectures; their GPU acceptance is not claimed.

| Surface | Implementation / observed evidence |
| --- | --- |
| Bucketed priority | Assigned target canvases, entry order, multiplier, normal shuffle and complete metadata retained. |
| Crop prefix and tail | Actual RGB encode uses the declared CropSpec window and LANCZOS resize; reference metadata is retained rather than recreated. |
| Full / LoRA epoch and step modes | Eight tiny CPU runs: two methods × crop on/off × epoch/step bound. Target repeats twice, normal tail once, MNT2/GAS2. Each processes12 passes; initial callback12. |
| Mid-epoch continuation | Fresh trainer restores step4 and processes exactly the remaining8 RGB inputs; Full final weights match continuous execution at atol3e-8, rtol0. LoRA input suffix/saving checked; numerical LoRA parity is not established by this receipt. |
| Variable crop counts, batch2 | Four images across3 epochs with different bucket-rounding counts; initial offsets and target agree with the actual plan. Checkpoint inside epoch2 stores that epoch's count. Full restored input suffix is identical and final weights match at atol3e-8. |
| Configured vs actual batch size | Small bucket tails no longer shrink subsequent epoch plans. Null/timestep draws still use the actual tensor batch dimension. |
| Public Control workers | Standard/LLLite, reference on/off, frozen decoder, public create/start/stop/latest with real manager/venv children and isolated DBs. This worker subset uses ordinary bucketing, batch1 and explicit step bounds, not crop or epoch mode. |
| Legacy missing configuration | Bucket/no-bucket preview preserves the existing normal-training fallback; rebase_remaining still rejects a missing ledger configuration. |
| Frontend | Priority help describes repeated batches and same-epoch crop reuse. Static review verifies bucketing-gated crop submission, serialized entries/multiplier, object-entry edit restoration and schema loading. TS/TSX syntax passes; owner build/type-check remains pending. |

Evidence is backend/tests/iris_3b_priority_crop_test.py and the expanded
iris_3b_priority_epoch_accounting_test.py. They execute real model forward,
backward, optimizer and checkpoint restore with a tiny synthetic text encoder.
The crop oracle checks RGB pixels independently of the batch-building helper.
The batch2 test selects a deterministic seed with varying bucket-rounding cost,
then tests actual tensors, saved metadata and restored weights.

Verification history: first4 cases found a missing priority_items binding in the
new exposure branch; it was fixed. The next4 reached training but the fixture
requested a checkpoint removed by normal retention; fixtures now retain their
continuation artifacts. One of12 cases then rejected a legal crop window rounded
to the full source size; pixel/window validation now accepts that geometry while
requiring actual non-full crops in the run. The variable-count test failed on
wrong saved epoch counts, revealing the shared batch_size overwrite above.
The post-fix regression passed93 tests in40.62s (Full/LoRA crop, priority,
shared alignment, ledger and no-bucket shuffle). A pre-batch-size-edit regression
passed92 tests in34.94s. Before that edit,4 Control worker scenarios passed in
151.55s, including12 actual worker launches. The same4 cases passed on final source in155.55s, with12 actual worker
launches after the shared batch-size fix. All parent/child CUDA checks remained
uninitialized. Final TS/TSX syntax parsing, OpenAPI YAML/default parsing,
387-row census --write/--check and git diff --check passed.

Changed backend files pass py_compile and real API-first imports with CUDA
triggers stubbed; CUDA stayed uninitialized. Frontend syntax parsing, OpenAPI
and generated census checks are separate from owner build/type-check. No server
is started, stopped or restarted.

Remaining: priority with resolution curriculum needs consistent per-phase
accounting; randomized-caption selection, online augmentation and changed
multiplier/dataset/crop configuration resume policies need broader acceptance.
Crop/reference/Vision compositions and Control/ReLoRA epoch workers, hybrid
U-net combinations, packed/offload/compiler combinations, physical GPU and
owner frontend acceptance remain separate gates. New ordinary path-seeded
multi-resolution selection is deterministic; older Iris priority checkpoints
that recorded the physical-item count may trigger the existing structure-change
restart policy when reopened with corrected counts.

The fixed-dataset native Full/LoRA priority curriculum accounting gap above is
superseded by [the curriculum receipt](IRIS_3B_PRIORITY_CURRICULUM_CPU_AUDIT_2026_10.md);
other composition gates remain.

Native in-process Standard/LLLite priority transform acceptance is now recorded
in [the Control transform receipt](IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md).
Worker and broader composition gates above remain.
