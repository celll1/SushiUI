# MOSS packed frozen-refiner adapter training

The optimized ConvRot refusal recorded here is superseded by [optimized frozen-refiner acceptance](MOSS_IMAGE_OPTIMIZED_FROZEN_REFINER_2026_10.md); other boundaries remain.

Equipped MOSS models with declared decoded-weight ConvRot DiTs can inherit their
frozen local refiner during resident LoRA/LoHa/LoKr and native Control training.
The existing ReLoRA opt-in still materializes only owned merge targets; remaining
ConvRot layers keep packed storage and decoded execution. Refiner creation,
updates, resizing and removal remain owned by Full training.

FP8 refusal statements below describe this historical ConvRot acceptance and are
superseded for resident frozen-refiner scopes by [the FP8 follow-up](MOSS_IMAGE_FP8_FROZEN_REFINER_2026_10.md).

## Contract

The loaded model must already carry a valid `moss_dit_execution` declaration.
All quantized layers must be native ConvRot, target paths must match exactly,
and each layer must retain decoded-weight execution. The inventory now walks
outside adapter branches and uses the original model slot path when a shared
composite wraps a base. Adapter installation therefore cannot rename execution
targets or accidentally include its own factors.

The saved refiner's profile, codec, clock, feature tap and exact weights are
retained under `moss_frozen_refiner`. Input gradients cross both frozen base and
refiner; refiner parameters stay outside optimizer and EMA. Runtime checks reject
missing/changed execution targets, disabled decoded execution, trainable packed
storage and changed refiner ownership. Export checks its exact state again.
Native FP8/runtime FP8 conversion, optimized ConvRot kernels/backward caches,
streaming and training prediction caches retain their separate refusal contracts.
No defaults or API parameters are added. OpenAPI, capability advisory and the
existing UI help describe the expanded source scope.

## Verification

**49 new + 203 existing regression = 252 unique passing CPU cases**, with no
failed or skipped cases in the final runs. See the CPU receipt（非公開証跡）.
Backend syntax and real API/trainer imports pass with CUDA initialization
stubbed and asserted inactive. UI contracts: **63 common + 14 refiner passed**;
semantic type-check: **zero diagnostics**; isolated production build: **exit 0**.
The training census retains **410 top-level defaults / 450 nested rows**.

The dense comparison graph replaces each ConvRot with an independent Linear
containing its dtype-specific decoded weight, then explicitly assembles the base
prediction/restored feature/refiner graph. It compares raw predictions, image,
time and text gradients, all owned adapter gradients and Control gradients.
FP32/BF16, native/Parent-hybrid, LoRA/LoHa/LoKr and Control on/off are covered.
This tests graph/ownership equivalence for the chosen decoded base function;
it does not independently validate the shared inverse-quantization kernel.

Actual FP32 LoRA/ReLoRA/Control runs use reference images, frozen/live Qwen,
EMA, MNT2/GAS3 and pending-gradient continuation. Packed tensors and refiner
state remain unchanged; ReLoRA's explicitly materialized owned targets are
separate. Cold generation reloads saved body adapters and Control against the
original packed source and compares trained predictions. Session unload restores
packed slots and tensor bytes. Explicit LoRA dequant and real public API
create/edit/YAML are covered.

Early fixture failures used the wrong helper return shape and included a VAE
integer buffer in the floating source converter. Another comparison loaded an
FP32 ConvRot then cast its tensors rather than loading its requested compute
dtype. The corrected oracle uses the matching dtype-specific inverse transform
before the independent Linear graph. Product preflight also retained a blanket
packed refusal, now removed for the declared execution contract. No numerical
tolerance was increased. Failed logs remain in the local archive.

UI source review covers schema defaults/types, method selection, unchanged
H2D sanitation, edit/preset transport and error/cancel paths. A pre-existing
H2D fixture omitted its newly referenced frozen-adapter variable; it now evaluates
all dependent expressions and checks inherited LoRA/ReLoRA/Control explicitly.
Browser interaction and official-weight GPU quality/memory/speed remain pending.
No servers or packages were started, restarted, installed or upgraded.

## Probe lifecycle

Synthetic roots and the isolated frontend build are registered to
`codex-moss-packed-frozen-refiner-20261021` before creation. Configuration,
source, input assets, logs, JUnit and checkpoint/optimizer metadata are retained
under the main checkout's ignored `local/moss-packed-frozen-refiner-20261021/`.
Only user-authorized owned tensor/build candidates are eligible for deletion,
after fresh path/link/hash/process checks and retained-file hash verification.

## Main U-Net follow-up

Main was inspected read-only through `d15ce2498`. There are no additional shared
rewiring/component or common refiner implementation changes since the previously
reviewed `2e811ec57`; the intervening Anima capacity work records probe/protocol
and acceptance results. Its image-quality results are specific to that experiment
and are not MOSS acceptance. Main's tracked work remains untouched.

Cleanup completed across seven registered roots: **3,589 files / 13,244,730,528
logical bytes** removed. All 5,090 retained paths exist and 5,089 retained
regular-file SHA-256 hashes match. Registered retained payload is 22,374,361
bytes. The ignored archive preserves 2,410 safetensor headers and 1,031 optimizer
metadata records, with no read errors. Official models, other sessions and
worktree source were not deletion candidates.
