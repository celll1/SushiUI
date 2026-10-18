# MOSS native training depth

Updated 2026-10-17 on `codex/moss-image`. This ports the existing shared TREAD
single-span gather/scatter and stochastic-depth primitives. No new default or
public parameter is added. This is an implementation/numerical acceptance,
not evidence of training speed, memory, convergence or image quality gains.

## Existing option implementation table

Values below are the existing `TRAINING_DEFAULTS` in `backend/api/param_defaults.py`.

| Option | SSOT default | MOSS behavior |
|---|---|---|
| `tread_enable` | false | Training-only image-token routing on native resident LoRA/Full/ReLoRA. |
| `tread_drop_ratio` | 0.5 | Finite [0,1); zero is an exact no-op without routing RNG. Shared helper keeps at least one image token. |
| `tread_start_block` | 2 | Inclusive native block index. |
| `tread_end_block` | 26 | Exclusive native block index; require 0 <= start < end <= actual depth. |
| `block_skip_rate` | 0.0 | Finite [0,0.35]; zero is off, larger rates fail instead of being silently clamped. |
| `block_skip_protect_start` | 6 | Inclusive protected block index. |
| `block_skip_protect_end` | 22 | Exclusive protected block index; require 0 <= start <= end <= actual depth. |

Small native fixtures need spans fitting their actual depth. The 42-block
production MOSS accepts the existing defaults. The separate `blockskip_enable`
two-pass residual-folding technique was unimplemented at this pass; its subsequent
[BlockSkip port](MOSS_IMAGE_BLOCKSKIP_2026_10.md) is separate from stochastic depth.

## Joint image/text contract

MOSS evaluates each item at its true caption length. One training-forward context
selects sorted kept image indices once for the batch. All text indices are appended
in their original order; no caption token is dropped. The same full joint indices
select RoPE rows, which preserve the item's actual text length and image locations.

At route entry, retain the full joint stream and gather the selected image rows
plus every text row. Execute the selected block span on that sequence. At exit,
scatter the processed image/text rows back into their original full-stream
positions. Bypassed image rows retain their exact pre-span value. Subsequent blocks
use the original full RoPE. Context is per-call and cannot reuse another batch,
CFG branch, diagnostic rollout or preview's features.

Stochastic depth draws one independent mask per eligible block for the whole
training-forward batch, using the common `compute_skip_mask`. Protected and routed
blocks are excluded. A dropped block is identity; executed eligible blocks use
`before + (after-before)/(1-rate)`. The expected one-block residual statement
conditions on its input; it is not a proof that the nonlinear whole-network
expectation equals an eval forward.

Non-reentrant checkpoints receive the actual gathered/full RoPE as tensor arguments.
Routing and the skip mask are decided outside checkpoint execution and never redrawn
on backward replay. ContextVar scope resets on error. Main conditional training
forwards alone enter the context; CFG-null teacher forwards, diagnostics and all
scheduled/on-demand/public generation execute the full model.

REPA is accepted only outside the routed span and inside the protected span.
The shared tap-depth resolver/compatibility guard runs at known-depth preflight
and during real REPA setup. Restored full-grid image taps can train the projector;
partial or missing taps are refused. No sparse grid is mislabeled as a rectangle.

## Execution and continuation boundaries

Native resident LoRA, Full and conditional FP32 ReLoRA are connected. Actual packed
LoRA updates retain the original INT8 codes. Checkpoint off/on and FP32/BF16
independent output/gradient oracles pass. Whole option/dtype/optimizer/adapter
cross-products and official weights remain unaccepted.

U-Net/parent/hybrid rewiring, native Control, mutable Block Swap, compile and the
separate DiT-BlockSkip feature retain pre-load refusals. Native VAE swapping already
has its own physical-grid contract; this pass does not claim a separate swapped
codec/depth-transform acceptance.

The existing architecture-owned runtime contract has an optional recipe hook.
MOSS stores the seven resolved depth controls in the optimizer runtime. Loading
requires an exact recipe; dropping or changing active settings fails. Legacy
runtime without a recipe remains accepted when depth transforms are inactive;
it cannot silently acquire an active transform. Other architectures have no new
required recipe. The named gradient, MNT/GAS, optimizer/LR and RNG restoration
contracts remain in charge of ordinary completed-batch continuation.

Depth transforms add no inference parameters or checkpoint tensor prefixes.
Training run YAML and optimizer runtime retain the recipe; generation uses the
trained full network. This is not structured pruning or a smaller exported DiT.

## Verification

The latest focused pass completes **49 tests** in 8.67 seconds: independent three-item ragged-text
joint-row output/all-gradient oracles in FP32/BF16 with checkpoint off/on and
forced kept/dropped branches; exact zero-ratio/no-RNG behavior; cleanup; invalid
options and REPA spans; public create/edit/GET/YAML; ordinary/MNT2/GAS4 LoRA/Full
continuation; packed LoRA updates; post-merge ReLoRA continuation; U-Net/Control/swap
refusals; runtime recipe matching/legacy behavior; REPA projector gradients and
scheduled full-network previews, single-cell image routing and Control method-switch requirements.
The related regression completes **568 passed, 34 skipped**, 145.42 seconds.
It began before the final single-cell-mask correction and Control capability
requirements; the latest focused pass covers those changes. Frontend helper/edit
preservation tests complete **20 passed**, including TSX syntax transpilation.
Counts overlap and must not be added. Skips are unaccepted cases. The
CPU receipt（非公開証跡） records scope and log
fingerprints. All changed Python files compile and real API/trainer imports pass
under CUDA-init stubs; the harness asserts CUDA stays uninitialized.

Frontend types and parameter lists now transport all seven fields through defaults,
edit/presets and submit. MOSS has a method-gated control section with no new local
numeric defaults. Static review covers server validation errors, unsupported
combinations and existing cancellation. Node helper/syntax checks are separate
from the owner-run build/type-check and interactive acceptance, which remain pending.

CUDA execution and official-weight quality/performance are deferred at the owner's
request. No GPU polling or server restart is used for this work. Remaining refiner,
reference-conditioning and other option/quality acceptance stay in the full MOSS
integration objective.

The existing required-value effect resets TREAD and stochastic depth to the
SSOT off values when switching to Control, so active hidden fields cannot carry
over from the LoRA form. Restored invalid recipes retain the existing explicit
validation path.

Main was reviewed through `798bc48c`. `619d24c6` changes Anima-only sampling
precision; MOSS already uses FP32 noise/state/CFG. `798bc48c` adds a shared PNG
training-sample option alongside WebP; it was pending at this depth-port pass
and absent from its historical 404-default census. It is now ported and covered
by the [PNG sample audit](MOSS_IMAGE_SAMPLE_FORMAT_2026_10.md); the current census
contains405 defaults.
No main checkout files were changed.

Follow-up: resident U-Net folded BlockSkip is now supported; the historical refusal above is superseded by [the folded CPU audit](MOSS_IMAGE_UNET_FOLDED_2026_10.md). Original acceptance counts remain historical.
