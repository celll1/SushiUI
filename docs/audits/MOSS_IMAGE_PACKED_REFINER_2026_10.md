# MOSS packed refiner-only Full training

Full refiner_only can retain a frozen INT8 ConvRot DiT, including its code,
FP32 scale and bias planes. Native DiT paths are not optimizer-owned in this
mode. The existing explicit materialization flag still permits owned Qwen
weights to become floating; it no longer expands the unowned DiT merely because
a refiner is present. Codec/structure conversions retain their separate
floating-source requirements. Mutable joint/base_only DiT ownership remains
subject to explicit materialization.

Before attaching or inheriting a packed refiner, configuration binds the
existing convrot-decoded-weight-v1 target set and freezes the base. Runtime
training admits this path only in refiner_only with no trainable base parameter.
It validates the declared target set and actual decoded execution flags;
changing mode, enabling a base leaf or changing decoded policy is rejected.
Existing inference export keeps its no-grad decoded path. This is decoded
weight math over packed storage; no optimized ConvRot kernel or GPU memory/speed
claim follows from these CPU results.

The CPU matrix uses native, Parent and recomputed-hybrid structures,
AdamW/Transformers Adafactor, live/frozen Qwen, resident/full-frame or frozen
H2D/complete-coverage partition execution. A separately materialized dense
reference checks trained refiner/Qwen weights and optimizer moments. Packed
codes/scales/biases and all frozen base values must stay unchanged, including
when Qwen opts into materialization. MNT2/GAS3 checkpoints carry pending gradients
and restore ordinary optimizer/EMA/parked/LR state. Standalone reload retains
packed storage, declared execution and refiner weights. Additional cold
FP32/BF16 prediction checks compare a trained checkpoint to its decoded dense
copy. BF16 training math, physical CUDA transfer/quality/performance and unlisted
codec/depth/precision/initialization products remain unaccepted.

In-process public HTTP create/edit and YAML exercise packed sources with live
or frozen Qwen; ownership and execution drift have mutation-refusal tests.
OpenAPI and the training form describe packed storage versus owned
materialization. Fields, defaults and submit/cancel/error routes do not change.
The existing H2D form-state transitions remain checked; browser operation is
not claimed.

Initial diagnostic failures were in the probe: the runtime recipe stores the
execution format/targets directly, while the receipt view adds policy, and the
public helper creates its own base fixture. The tests now compare the actual
recipe and keep the supplied packed source in a separate directory. The added
cold-prediction fixture initially requested total_steps2 with GAS3; the existing
schedule guard correctly refused it. A three-step request rounds to the next
MNT2 boundary, so the fixture runs/saves four aligned steps and asserts a real
optimizer update and nonzero trained branch output. Numerical
checks are not weakened and tolerances are unchanged. Diagnostics, configurations
and source remain retained through cleanup.

Final results and measured cleanup are recorded in the
machine receipt（非公開証跡）.

Final acceptance covers 226 distinct CPU cases: 31 packed/refiner cases,
194 existing ownership/text/refiner/FP8 regressions and census reproducibility.
The final UI has 49 contract and 11 form-state cases, zero type diagnostics and
an exit-0 isolated production build. The option census contains 410 top-level
defaults and 450 rows including nested members. All observed diagnostic failures
have a passing final result; logs remain available.

Owner-authorized cleanup removed 3,284 temporary weight/build files,
including 61 synthetic ReLoRA companions (18,353,795,453 logical bytes).
All 4,763 protected paths remain, and 4,762 regular-file before/after
SHA-256 values match. The six roots retain 26,632,333 bytes of
configuration/source/input/log/report payloads. Metadata from 2,007 safetensors
and companion headers was copied without tensor data to the ignored
`<PRIVATE_PATH>`
(11,929,649 bytes). Fresh dry-run/removal manifests and inventory/CSV are
retained under the same main local audit directory. Main remains read-only at
f88332a61; deployed MOSS weights, worktrees and shared dependencies are preserved.
