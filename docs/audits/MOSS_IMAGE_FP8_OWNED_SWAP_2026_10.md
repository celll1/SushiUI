# MOSS mixed FP8 ownership streaming and refiner training

This follows the ownership-v2 FP8 Full/ReLoRA format. Floating update/merge
owners stay floating; frozen FP8 codes, row scales and biases are immutable.
It does not add an optimizer over FP8 parameters.

| Surface | Implementation / evidence |
|---|---|
| Conventional Full streaming | Existing host-gradient conductor uses dtype-separated CPU masters/slots for frozen FP8 and floating owners. Resident-versus-streamed predictions, input gradients, every parameter gradient, AdamW updates, parameter identities and no D2H writeback are checked with E4M3FN/E5M2, FP32/BF16 and ring sizes 1/2. |
| Conventional ReLoRA streaming | Existing merge-refresh conductor invalidates transferred bases after merges. Actual folded-BlockSkip Full/ReLoRA runs use native or ConvRot source packages, parent-hybrid topology, Qwen conditioning, global-summary partitions or full-frame execution, pending MNT/GAS continuation, PNG previews and saved generation. Frozen FP8 codes/scales/biases remain exact. |
| Refiner-only Full | FP8 ownership recognizes the configured refiner-only mode, so all native DiT Linear paths become frozen FP8 buffers. Refiner and live Qwen remain floating and trainable. Resident/host-gradient runs verify EMA, predictions, PNG previews, pending optimizer continuation, exact Full save/reload and frozen code preservation. |
| Partial joint refiner | A frozen FP8 caption bridge can coexist with trainable DiT/refiner/Qwen. Actual resident/streamed runs preserve EMA, continuation, Full save/reload and a separate validated INT8 generation artifact. Fully owned native FP8 updates remain refused. |
| Preflight | Replace the obsolete refiner FP8 blanket refusal with the common owner-aware FP8 settings check. Existing Full/refiner codec, block-swap, REPA and external-adapter restrictions remain enforced. Public create/edit/YAML covers explicit refiner-only FP8 selection; joint/base-only without a frozen complement still refuses. |
| UI / API | Explain refiner-only selection and distinguish conventional Full/ReLoRA streaming from LoRA/Control H2D-only and fused/grouped slots. Existing nullable SSOT setting and defaults are unchanged. |

## Verification

**182 CPU cases and 62 Node contracts passed.** Explicit `-m py_compile`
covers 5 changed Python files; 6 production modules import with CUDA untouched.
OpenAPI parses and SSOT defaults are unchanged. Frontend type-check and isolated
production build both exit 0. Accepted case IDs, source/log hashes and results
are recorded in `data/moss_fp8_owned_swap_cpu_2026-10.json`.
The CPU transfer substitute redirects device copies and the transfer engine to
CPU; it does not execute CUDA streams/kernels or verify pinned allocations,
asynchrony, physical PCIe traffic, peak VRAM, throughput or official quality.
Every harness asserts CUDA remains uninitialized. No server is started.

The first integration wrapper read `trainer.layer_offload_conductor` after the
shared training cleanup cleared it; the corrected wrapper retains the real
conductor captured at construction. Its internal save/resume/generation checks
already passed before that fixture failure. The first refiner attempt exposed
the obsolete production blanket FP8 refusal, which is now replaced. A Node
source-text expectation was updated for the revised explanation. Failed trials
are excluded from final accepted counts.

Frontend source review covers nullable schema defaults, preset/edit/request
retention, explicit clearing, method-specific disabled states and preflight
errors. Node, type-check and build evidence is separate from browser operation,
which was not performed.

## Remaining work

New fused/grouped mixed Full/ReLoRA graphs, inherited cross-method matrices,
refiner base-only combinations and broader dtype/topology products need their
own verification. Fully mutable all-FP8 Full and physical CUDA acceptance remain
pending. CPU streaming evidence does not certify those paths. Main's output-R
retirement commit was reviewed separately in
`MOSS_IMAGE_MAIN_NATIVE_IO_REVIEW_2026_10.md`; its failed owner generation
acceptance is not treated as MOSS acceptance or an automatic port.
