# MOSS inherited FP32 materialization for ordinary LoRA

2026-10-20, `codex/moss-image`, after `f6a4a320c`.

## Delivered boundary

Ordinary MOSS LoRA can initialize from cumulative ReLoRA factors trained against
explicitly materialized ConvRot bases. It uses the existing
`moss_adapter_initialization_path` and explicit
`full_finetune_dequantize_int8_base=true`, with FP32 weight/training/LoRA dtypes
and mixed precision disabled. The configured exported rank/alpha, ownership,
codec, topology and frozen source must still match. No option or default is
added. OpenAPI and API/create/edit/YAML/worker/UI allow this MOSS-specific use;
other architecture/method restrictions remain in place.

Before installing ordinary LoRA branches, the trainer reads and validates the
saved materialization declaration, checks the original frozen artifact identity,
materializes exactly its owned targets and compares targets/execution scope.
Packed unowned components retain their recorded decoded execution. An opt-in
without a saved initializer/resume declaration is refused rather than ignored.
Missing opt-in, changed source/ownership/format and unsupported precision fail.

New ordinary LoRA checkpoints retain `moss_relora_materialization` and the
existing `cumulative_fp32_v1` compatibility marker, with
`moss_relora_merges=0`. This marker identifies weights relative to the original
base; it does not import a ReLoRA training history. Ordinary LoRA creates no
merged-base companion. The existing generation session installs the recorded
ConvRot execution policy and removes it on cleanup.

Normal resume reads its own saved declaration and reconstructs the same base
before loading factors and optimizer/runtime state. It takes precedence over a
configured seed that no longer exists. New-run initialization continues to reset
source optimizer/RNG/scheduler/EMA/pending gradients and source merge history.

## Evidence

`backend/tests/moss_image_materialized_lora_test.py` adds 31 CPU cases:

- DiT-only, caption-only, Qwen-only, DiT+caption and joint DiT/caption/Qwen
  scopes preserve source factors and match source ReLoRA text/denoiser outputs.
- New updates leave frozen materialized bases unchanged. Saved ordinary
  checkpoints retain the declaration and zero merge count, generate against
  the original packed source with matching FP32 outputs, and restore original
  component tensors on session cleanup. Joint training also exercises previews.
- DiT+caption, Qwen-only and joint scopes with real AdamW/Transformers Adafactor
  resume step2 MNT2/GAS3 pending state with EMA after the initializer is deleted.
  Model state, optimizer moments and EMA shadows/cadence match uninterrupted
  new-run learning.
- Parent inheritance preserves the original equipped-source hash and matching
  outputs in DiT+caption and joint scopes.
- No opt-in, different frozen-source digest, different target/execution lists,
  malformed format and BF16 training are refused. An empty seed/resume selection
  cannot silently consume an enabled materialization option.
- Actual ASGI create/edit/YAML feeds a joint ordinary LoRA CPU update. A nine-case
  API method/architecture matrix retains the surrounding Full-only restrictions.
- A new ordinary materialized LoRA save passes explicit VAE decoder-only and
  adapter rebinding, then initializes and updates another ordinary FP32 run
  against the decoder-rebound base, retaining the new decoder lineage.

The final regression also covers existing ReLoRA materialization, ordinary
initialization, decoder-adapter conversion and public training. Changed Python
is compiled and real routes/trainer imports use the documented CUDA guards; the
runner asserts CUDA remains uninitialized.

The added frontend executable test extracts and runs the actual checkbox and
request expressions. It checks user changes, MOSS LoRA/ReLoRA/Full visibility and
request transport, and exclusion of Qwen/Ming ordinary LoRA and other methods.
Existing defaults/edit/preset tests remain active. Source review covers server
defaults, explicit method/model request gates, input state and error paths.

Final focused CPU run: **31 passed**, zero failed/skipped. **165 existing cases**
passed against the same production sources in the broader run. That process
reported185 passed/one failed because the new preview assertion counted two
files instead of step0/1/2. Only test/documentation files changed afterward; the
focused rerun resolves that case and adds the decoder-rebind/API boundary cases.
This is196 unique passing cases across the two runs, not a claim that the first
process exited0. Frontend: **192 passed**. Final isolated type-check/build both
exit0 with zero type diagnostics; production frontend sources match that build.

See machine evidence（非公開証跡） for final
CPU/frontend counts and the isolated type-check/build report. Existing
Adafactor scheduler-wrapper warnings and pytest/Pydantic deprecations are not
suppressed. The shared optimizer and scheduler algorithms are unchanged.

The first verification caught an empty-path bug, the public API's separate
method guard and two unintended redundant UI comparisons. These were corrected;
checks are reported only from the final source. No compiler/lint settings or
existing assertions were relaxed. A frontend fixture was corrected to supply
the boolean model flags used by the real component. The joint preview test now
checks the documented step0/step1/step2 files instead of incorrectly expecting
only the two post-update files.

## Remaining acceptance

Follow-up: [execution combinations](MOSS_IMAGE_MATERIALIZED_EXECUTION_2026_10.md)
records selected CPU offload, frozen transfer simulation, Parent partition and
actual AOT numerical/continuation acceptance beyond this original milestone.

FP32 is the accepted inherited numerical contract. Other dtypes, offload,
FP8, compilation and remaining mechanism combinations need separate acceptance.
Original source optimizer/runtime and ReLoRA companion migration are outside
this weights-only path. Official-weight GPU memory/speed/quality and live-browser
acceptance remain pending. The option census stays 409 top-level /449 rows.

Main remains `31d89e2e4`; this milestone changes no deployed weights and performs
no server lifecycle operation. It supersedes the ordinary-LoRA materialization
refusal recorded in the earlier initialization audit.
