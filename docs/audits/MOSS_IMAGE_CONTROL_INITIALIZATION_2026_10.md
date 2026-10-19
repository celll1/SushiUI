# MOSS Control initialization after decoder replacement

2026-10-20, `codex/moss-image`, after `4f5cbbdc3`. CPU/static work only;
no deployed weight changes, GPU use or server lifecycle operations.

## Delivered boundary

The existing `controlnet_pretrained_path` initializes a new Control run from a
compatible decoder-rebound artifact. It loads Control and optional Qwen weights,
not the source optimizer, scheduler, RNG, dataset cursor or training position.
The selected model must be the matching decoder-rebound base; Control rank,
conditioning channels, input mode and codec must agree. Existing global payloads
need compatible modules/source identity. Qwen may be frozen or trained on a new
run, with matching adapter specification when trained. Normal resume retains its
saved ownership through the separate `resume_from_checkpoint` path.

A raw converted Control artifact is explicitly weights-only. Renaming it to a
checkpoint filename and placing old optimizer/state files beside it does not
make it resumable: the initializer refuses that use. After a new run updates and
saves its own checkpoint, ordinary continuation is supported with its new state.
That checkpoint is self-contained and does not re-read the initialization file.
Existing legacy resumes without initialization metadata remain compatible.

In the config UI, MOSS Control now accepts a pasted initialization file path as
well as registry candidates. An unregistered path stays visible as a custom
selection. Existing explicit request construction and edit restoration preserve
it; there is no new training option or default. The API field now reads its
existing default from `TRAINING_DEFAULTS`, and OpenAPI/help identify new-run
initialization separately from resume.

## Provenance

A new `moss_control_initialization` safetensors metadata record stores:

- format `moss-control-init-v1` and mode `weights-only`;
- the loaded file path and SHA256, plus its source step/epoch as provenance;
- compact decoder-origin digests when the input was explicitly rebound;
- one preceding initialization-source digest for a bounded chain.

The source step/epoch never become this run's counters. The record survives new
saves and normal continuation, including when the original initialization and
pre-conversion files have been removed. A second fresh initialization records
its new source file while retaining the compact decoder origin. Raw converted
markers do not propagate into the newly trained resumable checkpoint.

Records have version/field/digest/counter/size checks. A decoder-origin receipt
must agree with the input Control's declared latent identity. File size/mtime
checks detect ordinary source changes during load. The source SHA describes the
file loaded here; this metadata is not an authenticated signature or a substitute
for the existing codec/rank/global/Qwen loader checks.

## CPU acceptance

| Surface | Evidence |
| --- | --- |
| Fresh state | Source Control was actually trained for three optimizer updates; a new run starts from its exact weights, records source step3, saves step2 and has fresh optimizer age2. AdamW and Transformers Adafactor classes/nonempty state are asserted. |
| Qwen | Native no-text, frozen inherited adapters and trainable adapters; fresh state/update and continuation are tested for both optimizers. |
| EMA and pending gradients | `use_ema` is explicitly enabled. MNT2/GAS3 continuation from step2 restores pending gradients, Control/Qwen, named optimizer state, nonempty EMA shadows and the two-update EMA cadence after source removal. |
| Codec/topology | Legacy bridge, target-channel IO, plain IO and clean Parent/hybrid Control initialization and updates; selected global summary, outpaint and packed ConvRot cases. |
| Public path | Actual create/edit/YAML processing feeds frozen/trainable Qwen Control into CPU training, using the existing pretrained field. |
| Refusals | Wrong rank, codec, input mode, receipt format/digest/identity, changed source file, damaged resume lineage and raw converted weights paired with old state are refused. |
| Compatibility | Legacy checkpoints have no fabricated receipt; ordinary Control/text/frozen-text and converter cases remain in the regression. |

The initial fixture used the VAE-specific `ema_enabled` name; it was corrected to
diffusion `use_ema` before final acceptance. Final tests assert actual EMA state
and cadence rather than inferring activation from a config value. No EMA result
is claimed from the earlier fixture.

Final CPU regression: **188 passed**, including 32 new initialization cases and
156 existing cases; zero failed/skipped. Changed Python compile and guarded real
imports pass with CUDA uninitialized. Frontend: **138 passed**, with isolated
type-check/build both exit0 and zero type diagnostics. Browser was not run.

See machine evidence（非公開証跡） for the
final CPU/frontend counts and isolated type-check/build report. Warnings include
the shared Adafactor scheduler-wrapper warning and pytest/Pydantic deprecations;
they are not suppressed. There are no optimizer/scheduler algorithm changes.

## Remaining scope

This initializes new Control learning and continues that new run. It does not
migrate the original source optimizer/runtime state. Fresh LoRA/ReLoRA adapter
initialization remains separate pending work. Low-precision training, jointly
combined FP8/Schedule-Free/Block Swap and other cross-products, official-weight
GPU quality/performance and live browser acceptance are not established here.
The option census remains408 top-level defaults /448 rows.

Main remains `31d89e2e4` (Anima Parent continuation documentation); no additional
shared production change required porting during this work.
