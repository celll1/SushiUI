# MOSS advanced optimizer controls — 2026-10

This milestone tightens the seven remaining optimizer controls; it does not
claim the full optimizer matrix accepted.

| Control | Implemented contract / evidence | Outstanding |
|---|---|---|
| `optimizer_cautious` | Strict effective boolean; active mode requires RingBuffer; conflicts with Schedule-Free refuse before weights load. UI modes are exclusive. | Actual CUDA sign-mask update and continuation matrix. |
| `optimizer_schedule_free` | AdamW RingBuffer only; Lion and Cautious conflicts refuse. Positive beta1 avoids evaluation division by zero. | Evaluation weights for previews/exports, training-weight continuation, 8-bit CUDA acceptance. |
| `optimizer_schedule_free_r` | Finite numeric exponent; negative finite values accepted; inactive values can be retained. | Schedule-Free trajectory and resume matrix. |
| `optimizer_schedule_free_weight_lr_power` | Finite numeric exponent; active Schedule-Free requires nonnegative power, including zero-LR RAdam warmup. | Schedule-Free trajectory and resume matrix. |
| `optimizer_use_radam` | Effective boolean; active mode requires AdamW RingBuffer Schedule-Free, the only accepted shared update branch that consumes it. | Actual CUDA rectification and resume acceptance. |
| `optimizer_stochastic_rounding` | SSOT null inheritance; four worker constructors preserve null; explicit false survives. Real MOSS BF16 Full and FP32 LoRA/Control Adafactor owned-weight updates exercise dtype-aware selection on CPU. | CUDA optimizer/dtype/streaming cross-product. Torch AdamW has no per-parameter seam and still reports missing BF16 coverage. |
| `optimizer_state_host_resident` | Effective boolean; active mode requires RingBuffer; existing allocator callback retained. | Real pinned-memory allocation/transfer and official-model acceptance. |

Validation runs with device-capability/init stubs and asserts CUDA remains
uninitialized. CPU stand-ins and forwarding tests do not validate CUDA kernels.
No server or GPU lifecycle operations are performed.

## Source review

`AdamW8bit_RingBuffer.step` computes `use_radam` in the Schedule-Free branch;
Lion's only such branch is rejected by its constructor. Merely accepting the
flag is not evidence of RAdam updates. The Schedule-Free implementation owns
`train()`/`eval()` conversions, but MOSS preview/export/continuation ownership
still needs an end-to-end audit. This work deliberately leaves the seven census
rows `shared_unexhausted`.

The UI selection path clears incompatible active flags while retaining finite
inactive exponents. It prevents the already-refused Lion Schedule-Free mode and
makes Cautious/Schedule-Free mutually exclusive. Existing API error rendering,
request submission, preset/edit transport and cancellation paths are unchanged.
No new public parameter or default is introduced; OpenAPI descriptions state the
MOSS-specific restrictions.

## Verification

Final run results and source hashes are recorded in the companion receipt.
Exploratory runs are excluded from accepted totals. Initial new tests lacked a
local package fixture and incorrectly entered the generic loader; the fixture
was corrected. The expanded shared suite exposed stale stub attributes and
inconsistent stochastic-rounding signature/worker defaults; these are corrected
without changing null's effective enabled behavior.

CPU acceptance: **194 passed, 11 CUDA-dependent skipped, 21 subtests passed**
across `moss_image_optimizer_advanced_test.py`, `moss_image_optimizer_options_test.py`,
`optimizer_option_threading_test.py`, and
`bf16_stochastic_rounding_default_optimizer_test.py`. Subtests are not added to
the distinct test total. The new advanced suite contributes 88 cases.

Node acceptance: **28 passed**, including 10 optimizer state-transition tests and
18 existing gradient form contract tests. The earlier Node attempt omitted the
TypeScript path required by the existing test harness and is excluded. An
exploratory BF16 update test incorrectly assumed LoRA/Control owned BF16 weights
and required a four-element sub-ULP update to move deterministically; the final
test checks actual FP32 ownership and a deliberately representable update, while
the existing independent stochastic-rounding tests retain the small-update
numerical coverage.

Frontend source review covers unsupported-mode clearing, dependent RAdam reset,
explicit false preservation, mutual exclusion and the disabled Lion option.
Type-check/build results are recorded in the companion receipt. Browser
interaction and real CUDA RingBuffer acceptance were not performed.
