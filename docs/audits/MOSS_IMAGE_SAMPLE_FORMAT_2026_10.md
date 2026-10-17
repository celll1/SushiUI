# MOSS PNG/WebP training samples

Updated 2026-10-17 on `codex/moss-image`. Shared feature port from main
`798bc48c` (16 feature/contract/test files); Anima-only audit/examples are not
copied. Existing MOSS hooks, runtime recipes, diagnostics and Control preprocessing
remain intact. Main checkout files are unchanged.

| Option / surface | Implementation | Acceptance |
|---|---|---|
| `sample_image_format` | SSOT `TRAINING_DEFAULTS` default `webp`; optional `png`; REST create/edit/GET, presets, YAML `sample.image_format`, all four runner method branches and trainer keyword. | Public MOSS LoRA/Full/ReLoRA/Control round trips and actual saved samples. |
| Scheduled / step0 | Format-aware filename and existing run-owned step0 marker; WebP quality80 remains the default, PNG is lossless. | Actual tiny native components produce RGB; PNG decoded pixels exactly equal the sampler's pixels. |
| Resume | Saved run sample configuration carries format; trainer receives the same option after resume. | Native LoRA/Full/ReLoRA/Control resume from step1 and save format-correct step2 previews. This is sample-format acceptance, not a new optimizer equivalence claim. |
| Live sample setting | `image_format` traverses existing revisioned GET/PUT/config-file RPC; accepted revision changes future sample filenames. | Actual CPU MOSS run changes WebP to PNG at a batch seam. A queued on-demand request produces PNG with its concrete seed and the new revision. |
| Metadata / media | Existing architecture-owned `moss_image_sampling_actual`, prompt, seed and revision use PNG text or WebP XMP. Atomic publisher is retained. | Read-back checks metadata, encoder format and PNG pixel equality. Existing media/API tests cover both extensions and previews. |

No latent, sampler, model precision, Control condition, video or audio format
changes are introduced by the file-format option. PNG preserves the decoder's
current RGB output; that is not evidence that the model output is higher quality.
WebP's existing lossy quality80 encoding remains intentional and unchanged.

## CPU verification

The final related regression completes **414 passed, 10 skipped**, 105.51 seconds.
The skipped cases require CUDA and are not accepted by this pass. The
CPU receipt（非公開証跡） records suite scope and log
fingerprints. Focused/gate/frontend counts below overlap and are not additive.
The option census is now **405 top-level defaults /445 rows**.

The focused feature/media/live/on-demand pass completes **103 tests**. The new test module
`backend/tests/moss_image_sample_format_test.py` exercises actual tiny MOSS
components in all four training methods, both encoders, metadata read-back and
step1-to-step2 resume. A live-edit/on-demand case proves that step0 retains WebP,
future outputs use PNG, the on-demand seed remains777, revision1 reaches metadata,
and the result RPC names the PNG only after publication. Shared tests cover enum
refusals, legacy defaults, live revision conflicts, media endpoints, step0 markers,
request queue/cancellation and model-specific sampling gates. Invalid YAML image
formats fail in process preflight before model inspection.

One old on-demand capability test incorrectly treated Ideogram4 as unable to
sample. Its current handler and capability advisory show the implemented native
preview. The negative matrix now covers MiniMax-H3, ACE-Step and YuE2; explicit
positive assertions cover Ideogram4 and MOSS. No production capability is relaxed
to satisfy the stale test. A broader source-gate suite also retained old
SenseNova/Flux2 CFG assumptions, omitted `image_format` from universal keys, and
missed whole-context MOSS/Ideogram4 delegates. Its expected consumers now follow
the actual handler/ops path; the corrected gate suite passes31 tests. Numerical
sampler/gradient suites remain responsible for behavior beyond source wiring.

Changed Python files are compiled, real API/trainer imports run with CUDA-init
triggers stubbed, and the harness asserts CUDA remains uninitialized. There is no
GPU polling, server restart or official-weight GPU execution in this pass.

## Frontend static review

Creation/edit/preset transport carries `sample_image_format`; the selector reads
its initial value from backend-provided training defaults. Live GET supplies
`image_format`; PUT sends the full draft with its expected revision. Polling keeps
dirty drafts, and existing errors/cancellation remain visible.

Static review found two stale-response paths in the ported live editor. An
in-flight save could update another run after navigation, or replace newer edits
made while saving. The editor now guards completion/error/finally with a run-scope
serial, resets saving/error on navigation, and preserves a draft whose edit serial
advanced during the save. Its next save uses the newly accepted server revision.
These are static-review fixes; interactive owner acceptance remains pending.

Node helper/edit/preset tests pass **21 tests**, including TSX syntax transpilation.
These checks are separate from owner-run build
and type-check, which agents do not run. No live UI acceptance is inferred from
backend or syntax checks. The overall MOSS objective still includes other pending
options, runtime combinations and official-weight quality/performance acceptance.
