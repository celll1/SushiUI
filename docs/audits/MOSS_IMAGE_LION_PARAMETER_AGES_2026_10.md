# MOSS Lion owner ages and continuation

Standard Lion8bit_RingBuffer now advances state.step on each gradient-bearing
owner update in ordinary and fused paths. Fresh/reset states start at zero;
grad=None does not age an owner, while an allocated zero gradient does. Lion has
no bias correction, so this bookkeeping does not alter its sign/momentum math.
The CUDA wrapper receives the owner age consistently; source review confirms
the current kernel accepts but does not consume step in its numerical update.
Physical CUDA kernel/transfer/paging acceptance remains separate.

Native state_dict now persists step_count alongside owner ages. load_state_dict
keeps recorded ages and anchors missing ages before an initial idle period.
Without a saved global clock, the largest recorded owner age supplies a lower
bound; with neither clock available, unknown legacy history starts at zero.
This is explicit compatibility behavior, not reconstruction of unknown history.
The global counter counts ordinary step() calls; fused hooks advance only their
own owners and retain the existing global-counter convention. Empty records stay
fresh. Schedule-Free Lion remains refused by its constructor; no optimizer
algorithm or retained-refiner exact-class contract is relaxed.

Independent FP64 Lion equations check FP32/FP64 late/reset/sparse/zero-gradient,
all-idle and serialized resume cases. Legacy tests independently remove global
and owner clocks and check an initial idle period. The packed seam uses CPU
parameters reporting CUDA residency, a recording extension and symbolic CPU
scale placement to check repeated ordinary/fused calls and native uint8 state
restore. It establishes argument/metadata behavior, not packed numerical math.

Actual tiny-MOSS Full training uses the real optimizer factory and Lion class,
with only its storage selection changed to nonquantized state and extension
upload replaced for CPU execution. Native and calibrated external codecs cover
all six directed joint/refiner_only/base_only scope changes, width6->8 or explicit
truncate6->4 and hybrid/parent topology transitions. Every actual target/replay
update checks weights and momentum against independent FP64 Lion equations and
checks owner/global ages. Existing workflow assertions retain active/parked
history, frozen weights, independent LR, full model/EMA and ordinary replay.
This is real CPU arithmetic/training proof; official-weight CUDA quality,
performance/VRAM and physical block-swap/paging remain unaccepted.

The initial26-case red run reproduced the missing owner/global clock contract.
The first expanded run passed30 optimizer cases but errored24 model fixtures:
its test-only factory read AdamW's betas argument, while Lion uses lion_betas.
The corrected fixture now retains the real factory and all its arguments,
substituting only use_8bit=False at construction. Those fixture errors are not
reported as24 production defects or counted toward final acceptance.

No API field/default or frontend source changed. Frontend source review finds
no changed request/state/cancellation/error path; no frontend type-check, build
or browser execution is claimed. Backend py_compile and real API/trainer/Control
imports use CUDA trigger stubs and assert CUDA remains uninitialized. Main is
read-only at f88332a61; no new U-Net runtime port was needed. No server, package
or owner GPU run was touched. Final distinct CPU counts, retained diagnostics
and cleanup evidence are recorded in the machine receipt（非公開証跡）.

The expanded shared regression initially reported nine failures. Four ordinary
CPU refusal/update cases and one subtest failed during extension construction,
before their asserted behavior could run. CPU-only extension upload fixtures
now let those tests exercise the intended real optimizer/refusal code without
compiling CUDA. The remaining four stale-test failures reproduce with the parent
Lion source executed in memory: one expected an obsolete True constructor
default and three lacked current trainer stub attributes. They now compare the
stochastic-rounding default with TRAINING_DEFAULTS and supply the actual fused
path attributes. No production default, refusal assertion, or numerical
expectation was weakened. Final verification uses these tracked fixtures, not
the diagnostic baseline harness.

The existing cross-format fixture now asserts the native RingBuffer global
counter rather than injecting a synthetic Lion hint. This follows the earlier
conversion-boundary audit and verifies the newly persisted Lion clock. Historical
receipts from that earlier revision retain their original synthetic-hint scope.

## Final CPU evidence

**313 distinct cases plus25 subtests passed;12 existing GPU/pinned-memory cases
were skipped.** The final shared run passes289 cases plus25 subtests in17.46
seconds. The final96-case confirmation in68.47 seconds covers30 Lion clock/math
cases,24 actual MOSS width/mode/topology continuations and42 format-conversion
cases. Its72 repeated cases are excluded from the distinct total. Backend
py_compile, actual imports, census410 top-level defaults /450 rows and census
reproducibility pass. CUDA remains uninitialized in every verification runner.

After all jobs exited, the owner-authorized fresh cleanup dry run was validated
by path, metadata and hash.1163 synthetic payloads /511,822,697 logical bytes were
removed; all1149 protected source/config/input/log/report files passed before/
after hash verification.9,449,496 logical bytes remain. The ignored shared ledger
marks these roots cleaned and retains full-path proposal/result manifests.
