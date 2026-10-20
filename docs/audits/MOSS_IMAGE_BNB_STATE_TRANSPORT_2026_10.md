# MOSS native bitsandbytes state transport

The shared parameter-size preflight now validates recognized full-size moment
buffers independently and treats qmaps and clipping auxiliaries as auxiliary
state. This fixes two measured failures: a valid small parameter could be
rejected because its qmap or gnorm_vec was larger, while one malformed AdamW
moment could be hidden by another correctly sized moment. Native state1/state2
buffers now receive the same individual size checks as exp_avg/exp_avg_sq.
Unknown formats keep the earlier fallback; this is not a complete encoding or
optimizer-policy validator.

Tests instantiate installed bitsandbytes AdamW8bit, Lion8bit, PagedAdamW8bit and
PagedLion8bit directly on CPU and call their real init_state / state_dict /
load_state_dict methods. Quantized cases explicitly initialize even small
parameters as UINT8; floating cases retain native FP32 buffers. Percentile
clipping is99 in both cases, so its100-value history can exceed a small
parameter's size; quantization maps contain256 values. These are test recipes,
not newly exposed API settings or changed defaults.

After native initialization, deterministic codes/moments/scales and step7 are
installed as transport fixtures. They are not histories produced by CPU or GPU
optimizer updates. The actual MOSS flat-to-hybrid/parent conversion keeps its
native physical codec and refiner width6. Joint source ownership targets joint,
refiner_only and base_only; active and parked histories are compared by name.
The current groups and their inner parameter order are reversed, then a second
ordinary named load restores the opposite order. Save/read uses weights_only.
Codes, maps, scales, clocks, every tensor dtype/device and independently decoded
moments must match exactly. Model weights remain unchanged during state install.

The96 transport cases cover4 classes x2 state formats x3 target scopes x2 target
topologies x2 parameter dtypes (FP32/BF16). The remaining64 targeted cases cover
small auxiliary state, independent malformed/None primary buffers and body or
refiner preflight refusal. Destination optimizer state and model weights remain
untouched for malformed source records. The original12 failed cases reproduce
the two validation defects before correction; repeated runs are excluded from
final distinct counts. See the machine receipt（非公開証跡）
for XML/log/source hashes and shared regression evidence.

The proof covers same-format state transport through the real conversion and
shared state-preparation/named-load helpers. It does not execute training API
workers or bnb update_step/step, establish numerical update parity, validate
physical paged/unified allocation, pinning or CUDA transfer, or accept GPU speed,
memory and official-model quality. Only small CPU tensors are allocated for
Paged classes. Width/physical-codec changes, other ownership directions and
cross-optimizer conversions remain outside this new matrix. Existing acceptance
for other optimizers remains in its earlier audits.

No endpoint, request/default or frontend source changes are introduced. The
existing selector offers standard AdamW8bit/Lion8bit; Paged names remain
API/YAML-only and are not offered by the dropdown. No frontend semantic
type-check, build or browser run is claimed. The finite training census
is regenerated after final backend edits at410 defaults /450 rows. Syntax checks
and real API/trainer/Control imports run with CUDA triggers stubbed; CUDA must
remain uninitialized before and after pytest. No server lifecycle, package
installation or GPU operation is performed. Main was read at `f88332a61`; no
new runtime delta needs porting and no owner run or main source is modified.

Probe state files are registered before creation in the shared ignored ledger.
After terminal acceptance, payloads are proposed separately for cleanup while
settings, source, input, log and report files remain protected. No deletion is
authorized by an earlier proposal or by the payload's age.
## CPU results

**502 distinct tests plus13 subtests passed**: the final160-case transport and
refusal matrix took20.34 seconds; the disjoint342-case shared regression took
88.91 seconds. JUnit contains342 testcase records for the shared run and reports
355 tests including its13 subtests; the machine receipt preserves both counts.
Earlier126/160 repeats and the12 original red failures are excluded from the
final distinct total. There are no final failures or skips, and CUDA remains
uninitialized. Changed Python files compile and API/trainer/Control imports
pass with CUDA triggers stubbed. The regenerated census reproducibility test
passes at410 top-level defaults /450 rows. Shared evidence includes native bnb
conversion, host-state symbolic placement, fused groups, Adafactor, Anima,
retained MOSS refiners and ordinary/packed Schedule-Free transport.

After all jobs exited, the final dry run proposes961 synthetic state payloads
/712,689,651 logical bytes and protects712 settings/source/input/log/report
files. No deletion is performed. The main checkout retains the ignored ledger
and `local/moss-bnb-state-20261021/cleanup-proposal.json`; deletion requires
owner authorization and another fresh dry run.

Follow-up: [bnb refiner width migration](MOSS_IMAGE_BNB_REFINER_WIDTH_2026_10.md) extends CPU configuration/state acceptance to grow/truncate, real source bundle reload and validated branch-moment reset. It does not establish update-kernel or API-worker training parity.
