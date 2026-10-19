# MOSS plain native codec composition acceptance

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `8323a32f`.

## Implemented repair

The native codec composition pass found an existing MOSS depth/Block Swap runtime
inconsistency. Direct trainers can set `blocks_to_swap` in the constructor while
omitting it from `train_config`. Preflight and conductor setup use the actual
trainer count. The depth context instead read the dictionary/default count, so
it refused a correctly installed conventional conductor after preflight passed.
The depth context now resolves that count from the trainer too. It still requires
a real installed conductor with conventional backward; a missing conductor is
refused. Defaults and method/capability declarations are unchanged. Partition/group
refusal also identifies `num_optimizer_groups=0` explicitly.

The Control caption-ownership error now states that optional Qwen adapters are
supported while the base caption bridge stays frozen. This clarifies the existing
`train_adapter` boundary; it does not enable caption-bridge updates in Control.

## Exercised paths

| Path | CPU evidence boundary |
|---|---|
| Full Qwen | TE-only and joint DiT/caption ownership, flat and fresh hybrid native codec; live null teacher, CFG drop, independent LR, EMA shadows/cadence and actual EMA artifact restoration |
| LoRA / ReLoRA Qwen | TE-only and joint ownership, post-merge pending ReLoRA continuation, reversible artifact installation and image generation |
| Extended Qwen adapters | Joint LoHa/LoKr/floating DoRA in LoRA and native paired Control artifacts |
| Paired Control + Qwen | Frozen base/caption/VAE, trained Control/text branches and optional source-bound global summary; live text and actual conditions in preview/generation |
| REPA + depth | Actual pixels and frozen synthetic teacher; projector updates and continuation with TREAD, stochastic depth or folded BlockSkip in selected Full/LoRA/ReLoRA paths |
| Full local refiner | Joint native-grid hybrid branch with live Qwen, pixel REPA, selected depth and conventional host-gradient streaming |
| CPU residency replay | Frozen H2D-only LoRA/Control, Full CPU host-gradient masters and ReLoRA merge-refresh; actual lifecycle/optimizer/continuation code, CPU transport fixture |
| Packed sources | ConvRot body with floating Qwen; additive adapters/Control and explicit Full/ReLoRA materialization; selected REPA/depth/refiner combinations |
| Preview / generation | PNG NAG receipts require positive paired-evaluation counts; text and flow predictions from restored artifacts match the trained model; full pipeline generates an image |

The fixtures use a scale-16, three-channel target codec, FP32 working parameters,
four joint blocks and tiny real VAE/Qwen components. They execute optimizer
updates, compare pending gradients/runtime, optimizer moments, model/text/codec,
EMA and REPA projector state to uninterrupted training, preserve the source file
hash and freeze the codec. Reference images in Control are paired condition maps,
not learned Qwen vision conditioning.

CPU residency fixtures replace device transfers/events to avoid CUDA. Their
success establishes ownership, cache/replay and checkpoint wiring, not real GPU
transfer correctness, speed, peak memory or optimized-kernel acceptance. REPA's
synthetic frozen teacher verifies transport/objective plumbing, not SigLIP quality.

## Refused / remaining paths

Control TREAD, stochastic depth and folded BlockSkip retain explicit pre-load
refusals. These need a separate token-aware conditioning and Control ownership /
continuation design; the current dense spatial conditioning is not an accepted
implementation of reduced-token Control. The tests prove refusal before component
loading. Full refiner still has Full ownership only; packed DoRA is not claimed.

Named optimizer migration across bridge removal, saved-topology conversion,
learned vision/reference training, broader dtype/optimizer/method cross-products
and official-weight/GPU quality remain open. This milestone does not complete the
overall MOSS goal or alter the deployed <PRIVATE_PATH> models.

## Verification record

Case IDs/counts, source hashes, imports and all development failures are stored in
data/moss_native_io_composition_cpu_2026-10.json（非公開証跡）.
Latest-per-case coverage is 314 unique CPU cases, all passing after focused
reruns. The final invocation passed 144 cases including all 36 new composition
cases. This is not one 314-case invocation. Explicit compilation covered 5
changed Python files and 12 real imports, with CUDA uninitialized.

The new composition suite includes actual EMA export, NAG receipt and missing-
conductor checks. Existing depth, partition-depth and streaming/API boundary
suites provide the regression coverage.

No frontend source changed. MOSS UI contracts passed 131 cases. Isolated
`native-io-composition/check-DqPQgT` type-check exited 0 with zero diagnostics.
The identical frontend passed the prior `check-8aPZ9B` production build; it was not
rebuilt here. No browser or live server operation was performed. All current
Python runs install CPU import guards and assert CUDA stays uninitialized.

Initial development failures included fixture selection of an EMA file instead
of the normal checkpoint, a non-saving final ReLoRA interval, Control constructor
ownership flags and the CPU host optimizer choice. These were corrected in the
fixtures. The third pass then exposed the actual constructor/config count bug
above. After the runtime fix, 28 cases passed; the remaining negative test only
expected different wording for the already-correct ControlNet refusal. The final
regression retains this history rather than presenting the first run as green.

The wider run passed 221 cases and found three pre-existing fixture/diagnostic
issues: two minimal runtime fixtures lacked a model after the codec optimizer
recipe was added, and a grouped-optimizer refusal occurred with less-specific
wording. Restoring the relevant HEAD functions reproduced all three failures.
The runtime fixture now supplies a real model and captures the complete current
recipe; changed/missing-policy refusal remains tested. The grouped refusal now
names its setting. The targeted three cases passed before the final regression.
