# MOSS compiled backbone with eager local refiner

This audit records its original milestone. [The adapter follow-up](MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md) admits resident LoRA/ReLoRA/Control compilation; the earlier ownership/refusal table and receipt remain historical evidence.

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `d52f4abe`.

Resident Full training now composes native block compilation with an equipped local latent refiner. Caption/joint block forwards compile in place; the root, topology, partition assembly, Qwen encoder and refiner remain eager. No API field or default was added. OpenAPI includes `moss_compile_refiner_full`, and the frontend help describes this boundary.

| Update mode | Backbone | Refiner | CPU acceptance |
|---|---|---|---|
| `joint` | Trainable, compiled blocks | Trainable, eager FP32 masters | Accepted |
| `refiner_only` | Frozen, compiled blocks; live conditioning gradients retained | Trainable, eager FP32 masters | Accepted |
| `base_only` | Trainable, compiled blocks | Frozen, eager | Accepted on equipped source |

The common compile validator still refuses Block Swap and adapter training methods. Existing Full ownership, bundled codec, explicit packed-base materialization, source identity and continuation rules remain enforced. Refiner-only REPA remains refused because its backbone feature tap cannot update the refiner. New attachment in base-only mode remains invalid. Compilation does not broaden codec/topology migration or generation reuse boundaries.

## Verification

- Independent eager-reference versus real Dynamo/AOTAutograd numerical comparisons cover native, gated residual and parent-hybrid bodies, all three modes, whole canvases and partition assembly with global summaries: 18 FP32 and 6 BF16 cases. Outputs, state/time/text input gradients and every parameter gradient (including absent gradients) agree. FP32 tolerance: atol 3e-6, rtol 2e-4; BF16: atol .002, rtol .03. Refiner masters stay FP32 and checkpoint keys have no `_orig_mod` prefix.
- Seventeen policy cases cover all four compile modes and reject invalid ownership, streaming, dynamic policy and REPA combinations.
- Fourteen integration cases cover actual Full training, native/calibrated codecs, parent-hybrid partitions and whole canvases, live Qwen, EMA, GAS=2/MNT=2, pending-gradient continuation, PNG previews, exact artifact restoration, generation reload and packed inference export. Qwen hooks require positive gradient norms and actual parameter updates. Pixel REPA uses a stub teacher with the real trainable projector and verifies projector updates/continuation. Public ASGI create/edit/YAML paths are included. These are tiny-model integration checks, not official-weight quality acceptance.
- Physical CPU Inductor with compiler errors unsuppressed passes all three modes with nonzero refiner branches and non-reentrant checkpointing. Each agrees with an eager reference on outputs and all input/parameter gradients at atol/rtol 3e-6. Joint: 115 generated kernels/12 unique graphs; refiner-only: 104/12; base-only: 115/12. Counts describe separate cases, not disjoint kernels. This acceptance covers native FP32/static/default mode; it does not establish all compiler backends or GPU performance. Existing MSVC environment and UTF-8 were set only in the child process; CUDA property queries were refused.
- Existing local-refiner and compile regression suites pass 71 cases. An obsolete negative fixture now explicitly requests frozen H2D-only swapping: host-gradient swapping was already accepted by the earlier streaming milestone. Compile plus any Block Swap remains refused.
- Frontend Node contract checks pass 53 cases, including all-mode preset/request restoration and TSX syntax transpilation. Static review covers help, existing request types/pass-through, defaults, save/restore and unchanged operation/error/cancellation paths. Owner-run semantic type-check/build remains pending.
- Final static verification explicitly runs `-m py_compile`, real imports with CUDA initialization stubbed, OpenAPI parsing and 59 SSOT/API/spec default comparisons. Eight official packed-SFT refiner/compile combinations pass schema/header preflight without loading the model weights.

The option census remains 406 defaults / 446 rows, with 8 pending/refused and 89 shared-unexhausted rows. Conditional compile/refiner evidence is updated; this change does not claim complete option parity. No GPU was used. Official-weight GPU numerics, speed, VRAM and image quality remain unaccepted.

Machine receipt: moss_compile_refiner_cpu_2026-10.json（非公開証跡）.
