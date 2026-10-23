# MOSS dense attention acceptance, 2026-10-17

Caption-refinement and joint blocks now route through `core.attention` after
unchanged native four-axis RoPE, Q/K normalization and casting to V dtype.
Per-prompt unpadding remains unchanged. The external packed Qwen encoder still
uses Transformers SDPA. Module attributes carry the backend without adding
checkpoint state keys or replacing projection/adapter modules.

Generation exposes the existing `attention_type` contract for all image
operations. Native/Flash/Sage/TQ use shared capability guards; dtype/head/mask
ineligibility and inference kernel failures may fall back to native, with shared
warnings and observed-attention metadata. `moss_image_actual` retains the
requested selector; the ordinary gallery `attention_backend` records execution.
Training's existing `attention_backend` selector accepts native/Flash/TQ and
native aliases/auto. Sage (no backward) and structural SLA are refused during
preflight. An eligible selected training kernel failure raises instead of
silently continuing on another kernel. UI settings, typed senders, capability
filtering, presets and the trainer's deprecated Flash boolean mirror already
transport these selectors; no API defaults were added.

## Numerical and integration evidence

The legacy direct SDPA oracle compares complete tiny MOSS output and all
parameter gradients for native, gated residual and parent grids, with gradient
checkpointing off/on and variable prompt lengths. CPU comparisons pass within
2e-6 output and 4e-6 gradient absolute tolerances (relative 2e-5/4e-5). Other
contracts cover handler installation, pre-load validation, real dispatch and
observation, strict training failure, inference fallback and a subsequent native
request resetting the loaded block selectors. Production manager metadata is
passed through the actual gallery backend recorder.

The CUDA receipt（非公開証跡） contains 42 actual cases
on RTX 6000 Ada: FP16/BF16, native/gated/parent grids, checkpoint off/on,
native/Flash/TQ forward and backward, plus six Sage inference cases. All selected
kernels were observed executing and all outputs/gradients were finite. Relative
L2 differences against the same-dtype native model are:

| Backend | Cases | Maximum output relative L2 | Maximum individual parameter-gradient relative L2 |
|---|---:|---:|---:|
| native | 12 | 0 | 0 |
| Flash | 12 | 0.002496 | 0.07549 |
| TQ | 12 | 0.003883 | 0.07683 |
| Sage, inference only | 6 | 0.005240 | not applicable |

These are bounded tiny-model integration results, not official-weight training
quality or convergence acceptance. Quantized kernels change outputs/gradients.
No speedup or whole-run VRAM reduction is inferred from these tests. Reproduce
with `tools/probe_moss_image_attention_gpu.py --output <fresh directory>`.

The post-port streaming regression（非公開証跡）
passed 41 cases (37 actual CUDA plus four CPU contracts), covering resident/streamed
image equality, LoRA/Control, native/gated/parent/ConvRot, saved codecs, physical
pinning, error/cancel rollback and reuse with the conduit installed.

The broader CPU suite passed 630 tests plus six subtests (17 skips); a later
focused run passed 69 tests, including generation streaming/adapters and parent
RoPE regression. Changed Python files compile; real API/trainer imports pass
with CUDA initialization stubbed. Frontend defaults/selectors, API types and
metadata replay were statically reviewed. Sixteen Node behavior tests and nine TS/TSX syntax transpiles also passed.
Owner frontend build/type-check and
live branch REST/UI acceptance remain pending. No server was started/restarted.

## Official SFT generation

The official receipt（非公開証跡） uses packed
SFT/Qwen, native VAE, 1024px, 50 Euler steps, CFG3, seed14, negative skip22,
32 swapped blocks and ring2. Only Flash was observed. All 50 progress events,
CPU rollback and structural cleanup completed; the owner's generation/training
status stayed idle. The sleeping red fox, snow and warm light were visually
recognizable without blank output or obvious tiled corruption.

The comparison（非公開証跡） uses the
same recipe/provenance as the preceding native streaming receipt. PNGs differ:
pixel RMSE is 3.52042/255 and maximum absolute pixel difference127/255. This is
one prompt/seed and not general visual equivalence or quality acceptance.
Flash generation took 275.296s versus the earlier native279.141s; these are
single runs, not a speed benchmark. Whole-run allocated peak remains
9,922,159,104 bytes (9.241 GiB), dominated by the Qwen phase.

Reproduce with `tools/probe_moss_image_gpu.py --checkpoint <SFT package> --output
<fresh directory> --size 1024 --steps 50 --seed 14 --blocks-to-swap 32
--block-swap-ring-size 2 --attention-type flash` and the fox prompt in the receipt.
Original PNG: `local/verification/moss_sft_flash_swap_gpu_1024_50/image_00.png`.
Official Base/alternative-kernel generation and official-weight Flash/TQ training
quality remain unaccepted. Tiny GPU backward does not establish convergence.

## Shared U-Net follow-up

Main now includes `25f697dc` (output-preserving SDXL-like modules on parent
U-Nets), followed by Anima measurements in `2b8ed01d`. Its decision document,
runtime extension factory, parent transport and strict structural restoration
were inspected. The MOSS branch still contains shared main through `1cbf712e`,
plus its explicit rotary token-axis correction. Merging the new shared runtime
must preserve that axis hint and then port MOSS hybrid ownership, checkpointing,
Control/LoRA restrictions and strict export/reload; the new Anima/Qwen/Ming port
is not evidence that MOSS already supports those modules.

## Measurement follow-up (2026-10-23)

The [MOSS performance audit](MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
separates load, per-request stages, diagnostic callbacks and image save. Legacy
~260-second SFT/Base standalone totals included localhost callback connection
delays; the corrected SFT50 native48.575s PNG is identical to the old SFT50.
Flash/shared Sol timing and pixel deltas are now recorded with explicit recipe
and residency, without extending acceptance to arbitrary compositions.
