# Iris integration of current main U-Net work (2026-10-12)

## Revision and reconciliation

This branch merges main `7d24f2933e2fbfeb6c39ce16bd625a2d5564e375` into Iris
parent `4ad50846`. The main checkout is unchanged (only its preexisting untracked
cache). The merge carries the owner's committed experiments, audit data and
Anima reconstruction/trend fixes with their history. It does not transplant an
Anima codec or VAE into native RGB Iris, or claim Iris inherits Anima quality.

Fourteen files had overlapping content. Reconciliation retains Iris native
source checking, atomic initialization/export, central initialization defaults,
shape-independent mixed-grid exposure selection, explicit pinned/blocking CPU
checkpoint offload, meta-inspection RNG isolation and inherited Control settings.
The two independently implemented full-rank feature-fusion paths agree: saved
fine input plus bilinearly restored coarse input/output feed a zero-output
full-width 1x1 correction. The declared module executes once at its boundary.
Main's optional experimental coarse-up/boundary hooks are retained alongside
that declared feature operator. Matching layouts still own their module hashes,
optimizer parameters and strict artifact state.

Main's measured Anima geometry candidates are added to the central defaults,
header inspection, OpenAPI and frontend type/editor. They remain explicit
opt-ins for matching Anima geometry, without fitted weights or a quality claim.
Iris retains its own trunk/PiT streams and receives no Anima candidate. Control's
inherited-only editor does not offer configuration actions. Existing saved Iris
summary display, retry/cancellation and method-scoped validation remain.

## Evidence

The broad merged scope passed **503 tests in307.82s**, covering Iris full-rank
fusion, multigrid/source/export/initialization, hybrid adapters/offload, region
REPA and public inherited Control; shared fusion/resolution/provenance/rewiring,
Anima/Ming/Qwen initialization/export/fitting, measured inspection, global
clipping and main boundary-feature prototypes. Its expected95 warnings include
legacy weight/API notices and Anima's existing CPU FP32 autocast warning.
The preflight first stopped on two nonexistent test aliases after successful
compilation/import checks; the corrected explicit file list ran to completion.
Together with the additional21 cases below, **524 distinct cases passed**.

Additional `backend/tests/iris_3b_main_merge_test.py` passed **21 tests in20.94s**.
Eight full-rank hybrid region REPA cases compare an independent stitched-core
teacher objective, all gradients and nonzero fusion-weight gradients, with
shallow/deep taps, regularization off/both and scaler off/x8. Eight Standard/
LLLite cases cover condition/branch/projector gradients and those auxiliary/
scaler combinations. Actual Full/LoRA and both public Control paths verify
projector update, sidecar/latest restoration and optimizer continuation on
full-rank region topology. Header-only Iris inspection keeps native stream
counts/widths and exposes no foreign measured candidate.

The first additional run passed18 cases; two fixtures patched the importing
module instead of the local import's source, and one compared a fixture's source
identity to a newly saved source identity. Correcting those fixtures checks the
actual Control source and independently verifies Iris stream geometry. No
runtime implementation failure was hidden or assigned a looser tolerance.

All changed backend source compiles and real API-first imports execute with CUDA
untouched. The late initialization import cleanup and new test module also have
compilation/import evidence. API/OpenAPI REPA/region descriptions match exactly;
OpenAPI parses and the 387-default census remains synchronized. Six relevant
TS/TSX files parse. Static frontend review includes API types/defaults, candidate
source/state transitions, inherited Control actions, saved-summary display,
initialization cancellation/failure/retry and preset/save transport. No backend
or frontend server was started or restarted.

## Limits

This is CPU integration acceptance for the stated tiny fixtures. Existing Iris
bounded official-weight generation/Full/LoRA receipts keep their original scope;
no official-weight GPU acceptance of the new merged composition is inferred.
Mixed BF16/packed combinations, reference/global-summary/routing/outpaint REPA,
CUDA cost/quality, public workers/live network and owner UI/build/type-check
remain separate work. Main's experimental codec/trend findings keep their
architecture and measurement boundaries. Later main changes require a new
fixed-revision integration pass.


The subsequent [region Block Swap audit](IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md)
corrects the frozen Full factory underlying the reused REPA oracle and reruns
this merge's full-rank body-gradient matrix with the complete body trainable.
Earlier actual-trainer/Control/header observations retain their stated scope.
