# Anima Generate mixed compute — 2026-10-28

Follow-up: Spectrum was outside the original combination matrix. Its autocast numerical regression and correction are recorded in [Spectrum precision](SPECTRUM_AUTOCAST_PRECISION_2026_10_28.md).

The owner's Generate request already had `vae_path=None`, so the preceding PiD
selection problem was resolved. The next failure occurred in the LLMAdapter
cross-attention `k_proj`: BF16 Qwen embeddings met FP32-owned Linear weights.
Generate always selected BF16 compute but entered its sampler without autocast.
Training previews already applied BF16 autocast for full FP32 checkpoints and
FP32 adapter weights. Recasting only the conditioning would leave the same issue
at the image patch projection, so the policy belongs around the denoising span.

## Implementation

`core/models/anima/sampling_precision.py` owns a small sampler decorator shared
by txt2img, img2img and inpaint. For CPU/CUDA FP16/BF16 compute it creates a scoped
autocast context, retaining its weight-cast cache across denoising steps. Native,
hybrid, guidance wrappers, CFG pairs and style forwards inside those samplers
receive the same compute policy. FP32 compute preserves its existing context.
No stored weight is recast, saved or changed. FP32 normalization remains FP32,
and Euler latents/CFG accumulation remain FP32. The context restores on failure
as well as success. No new API parameter, schema change or default is introduced.

The entry-point regression also reproduced `UnboundLocalError` for
`GENERATION_DEFAULTS` in img2img and inpaint. Their late imports shadowed the
module's central-default reference used earlier for timestep shift. Removing the
two redundant local imports keeps the shared central-default authority.

## Evidence and boundaries

CPU reproduction uses the actual LLMAdapter: a BF16 context with FP32-owned
weights fails without autocast, then succeeds under the preview policy. Actual
28-block small Anima runs cover all three samplers, native/hybrid structure and
separate/batched CFG. Projection compute is BF16, parameters are bitwise unchanged
FP32 and output latents are finite FP32. Precision context restores on completion
and error. Existing shift, FP32 Euler/CFG, entry-point, optimization, attention and
fixed-condition cache suites are included. Compile and real imports pass with
CUDA uninitialized; **115 CPU tests pass**, with the exact receipt and logs retained locally.

The first run's13 new-test failures were incorrect assertions that FP32-owned
normalization should return BF16; projection hooks now assert BF16 compute while
retaining the correct FP32 norm. Four other failures exposed the entry-point
shadowing defect above. All first-run logs are preserved. No conditions were
skipped or tolerances relaxed to hide a product failure.

This is CPU functional/numerical acceptance, not an official-checkpoint CUDA
quality or speed benchmark. No real dataset images or new GPU jobs were used.
Frontend/API source is unchanged, so its preceding successful91 contracts,
type-check and isolated build are not rerun. Run185 remains under the owner's
testing hold at139399; no production resume is part of this fix.

Follow-up: actual-checkpoint Generate/training sample source parity and external Qwen3 integrity are recorded in [component parity audit](ANIMA_GENERATION_COMPONENT_PARITY_2026_10_28.md).
