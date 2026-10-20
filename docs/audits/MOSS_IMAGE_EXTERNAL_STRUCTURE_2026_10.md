# MOSS external vision with U-Net structure

External SigLIP2 can be the only updated component while the MOSS DiT remains
frozen. Configuring a new U-Net still needs a complete structural carrier in the
LoRA/ReLoRA artifact. Previously these runs skipped the DiT adapter entry point:
training could finish, but generation refused the missing preservation gates.
The public worker also treated an inherited VE as an empty training scope.

| Surface | Implementation | Verified boundary |
|---|---|---|
| Configured gated/hybrid VE-only | Register frozen structure before resume; keep it in the primary adapter | LoRA, FP32 ReLoRA and Full; core tensors unchanged and only VE optimizer group |
| Packed source | Same ownership with actual ConvRot DiT/Qwen fixtures | Selected CPU generation/save cases; physical GPU function/quality not accepted |
| Inherited Parent-hybrid | Recognize verified external tensors separately from DiT/TE targets and retain the equipped source graph | Three-method pending MNT2/GAS3, EMA and generation, with original VE removed |
| ReLoRA initialization | Initialize the merge base even when no Linear factors exist | Primary/companion restore with VE-only ownership; structural tensors do not merge |
| Strict continuation | Runtime recipe binds the frozen topology; changed skip-storage topology refuses before another VE update | Source weights are unchanged in these tests; cross-base transfer is outside this claim |
| Partition composition | Existing joint loss carries external VE gradients through two regions and token-grid checkpoint placement | LoRA/Full/ReLoRA/Control, gated and Parent-hybrid, pending continuation and saved generation |
| Public scope | API/config and worker count an owned MOSS VE without a raw source path; shared ReLoRA checks include visual owners | Create/edit/params/YAML/worker preflight; no new default or field |
| Refusal | A VE-only marker cannot hide a DiT tensor; failed generation preserves the existing graph and weights | Corrupted real primary and changed-source tests |

The existing CPU storage-alignment policy now also covers the DiT and Qwen
parameters through which the external VE receives its input gradient. Gated
continuation exposed small differences consistent with the existing alignment
sensitivity; applying the existing value-preserving clone policy removed them.
No comparison tolerance or production kernel was changed.

An owned VE remains a full floating backbone/header, independent of low-rank
factors and structural carriers. New configured structural carriers retain the
existing generation requirement of U-Net application at strength one, without
block/step modulation. Inherited VE-only artifacts leave the source structure
in place. The selected frozen topology is a training continuation contract;
these CPU tests do not establish all optimizer/algebra/refiner/precision and
partition combinations or official-weight quality.

The initial exploratory fixtures also exposed two test mistakes: generation at
a width incompatible with the declared down-factor, and removing all metadata
while intending to remove only the VE. Those fixtures were corrected separately
from the missing structural payload, public-scope and actual resume defects.

## Acceptance

The new suite has **36 passing CPU cases**. The final broader run reports
**216 passed / 4 failed**; those 36 cases are included in 216 and are not added
again. Changed Python compiled and actual API/trainer/pipeline imports completed
with CUDA initialization triggers stubbed and `is_initialized()` false before
and after pytest. No GPU compute or live-server operation was performed.

All four failures are existing required-values tests around
`moss_optimizer_warmstart_path`: a missing negative-fixture entry, an old
assumption that SDXL has no required fields, and a literal-control pin assertion
for a field that is architecture/method-gated and reset on submission. An
independent archive of unchanged HEAD `f0f4beaa1` reproduces the same four names
and identical failure messages. The four relevant test/table/frontend sources
also match that HEAD snapshot after newline normalization. They are recorded as
failures, not suppressed or counted as passes; the overall broad command exited
nonzero. This feature does not change the warmstart definitions or frontend.

The CPU receipt（非公開証跡） records final and
baseline XML/log hashes, source hashes, exact scope and the unchanged 410-default /
450-row census. Existing frontend VE-only guards, reference/live-mode transitions
and submit/preset fields were reviewed; frontend source was not changed, and its
previous type/build checks were not rerun for this backend-only change. Browser
acceptance remains pending. The suite lives in
`backend/tests/moss_image_external_structural_training_test.py` and uses the
CUDA-guarded CPU bootstrap described in `AGENTS.md`.

All 12 ended fixture/baseline roots were checked as explicit children of the
owned workspace tmp directory, checked for reparse points, and removed. CPU
reports and logs remain outside those roots. The initial generic cleanup script
was rejected by automatic approval review; a read-only per-target inventory
then established the exact scope and a separately reviewed direct deletion
completed. No user data or model deployment was removed.
