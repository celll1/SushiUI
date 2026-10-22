# MOSS codec-aligned partitions (2026-10-18)

Calibrated target-native codecs support complete-coverage partition training and full-canvas global summaries in Full, LoRA, FP32 ReLoRA and native Control. New codec calibration remains a Full-only operation; the other methods inherit an equipped checkpoint. Native artifact/recipe formats retain their previous semantics.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| Codec input | Map the complete current external noisy canvas, then crop aligned model inputs for each tile | Does not use exposure noise, clean targets or a tile-local Wiener approximation |
| Noise estimate | Radial FFT estimation sees the full external image for both boundary directions; incoming precision matches the existing cast-before-estimate path, output precision matches original external states | Full-frame behavior remains unchanged; FP32/BF16 boundary comparisons are exact |
| Geometry | Planner uses codec phase packing plus cumulative parent/U-Net alignment; halo covers codec projection/noise convolutions, parent resampling and hybrid context | Fixed splits must fit aligned cells; local attention still differs from a dense full forward |
| Global summaries | Query/K/V inputs use the full aligned backbone canvas, including channel expansion/contraction, before parent IO | Summary masters remain FP32; source dimensions/rank/tokens remain strict |
| Native summary warmstart | New Full codec swaps preserve summary queries/output and copy input channel prefixes plus trailing coordinate columns; extra channels start with zero projection | Changes in codec/grid remain an approximation, not an output-preservation or quality claim; optimizer is constructed after resizing |
| Control | Crop paired/mask pixels at the actual target-codec pixel stride; paired source geometry remains bound in the native artifact | Existing native Control and structural constraints still apply |
| Replay / REPA | Independent tile graph maps full codec inputs and full estimated noise, applies each tile's output boundary before loss-core stitching, and assembles fine/coarse physical REPA | All parameter/latent/time/text gradients agree; actual projectors receive optimizer state and export sidecars |
| Persistence | `moss-partition-codec-v1` binds alignment declaration, full-canvas boundary and halo policy; Full checkpoints retain complete codec metadata/weights | Ordinary exact continuation keeps its saved codec; no legacy source-grid or exposure-noise artifacts |
| Adapter summaries | `moss-global-codec-payload-v1` binds the original serialized alignment declaration/tensors; Control stores the same binding in `moss_control_global` | Missing/invalid/different codec identities refuse before application; native `moss-global-payload-v1` remains unchanged |
| Dtype identity | Loader fingerprints alignment tensors before runtime dtype conversion; FP32/BF16 loads identify the same source artifact, while a changed saved coefficient changes identity | This is frozen source-artifact identity; Full exports/reloads establish a new identity after updates |
| UI/API | Existing parameters/defaults remain unchanged; API create/read/edit/YAML, official-SFT header example and parent/codec descriptions are verified | Example target path is user supplied; owner semantic frontend build/type-check and live UI remain pending |

The independent numerical oracle covers scale 2 and 16, affine and estimated-noise alignment, flat/residual/hybrid parent execution, summary off/on and fine/coarse REPA. Prediction/tap tolerances are atol 3e-6/rtol 1e-5; every input and model/summary/parent/codec parameter gradient uses atol 3e-6/rtol 1e-4. A nonuniform radial prior demonstrates that tile-local FFT estimation differs from the full-canvas estimate, and spies confirm that the production prior sees only the full grid.

Actual trainers cover all four methods, floating/ConvRot inherited sources, original summaries absent/present, MNT2/GAS2 exact model/optimizer continuation, original-source generation and exact adapter unload. Additional cases cover hybrid layouts, BF16 Full/LoRA/Control with mixed precision off/on, finer external codecs and REPA updates. FP32 packed generation uses the existing tiny-fixture atol 4e-4/rtol 1e-3 bound; BF16-to-FP32 wiring tests assert source acceptance and finite generation rather than claiming cross-precision numerical equality.

A partition boundary requires its actual finite full external canvas. Shape/device/dtype and tile consistency are checked. Calibration input and FFT work are repeated during tile/replay execution; this implementation avoids a full-frame DiT graph but does not claim measured GPU memory or speed gains. Dense previews/generation retain their existing codec boundary behavior.

Local refiners, depth transforms and Block Swap combined with partitions remain required work. Official-weight convergence/quality, GPU memory/speed/kernel behavior and remaining option cross-products remain unaccepted. No GPU was queried or used, no server was started/restarted, and owner semantic frontend commands were not run.

Main's structure-transition commit `d7f753be` was observed read-only. It is not part of this codec commit; MOSS integration and transition-specific continuation/optimizer acceptance remain required work.

Final evidence is recorded in the CPU receipt（非公開証跡）. Earlier exploratory runs are superseded by the final suites and are not counted twice.

Final evidence: **707 distinct CPU cases passed** (142 codec/legacy, 291 native/global, 265 parent/U-Net, four new warmstart and five new guard cases; two repeated precision cases are counted once). Node contract tests passed 45 cases and syntax transpiles passed 13 files. Changed Python compiled and ten changed production modules plus the real API routes imported with CUDA untouched. All 32 checked SSOT/API/OpenAPI defaults agree; official-SFT codec/global Full and prior examples pass header-only preflight. GPU and owner semantic frontend acceptance remain pending.

Follow-up: main `d7f753be` is now integrated on the MOSS branch; transition-specific state/recipe acceptance is recorded separately in [the structure-transition audit](MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md). The measurements above remain the evidence for the original codec-partition commit.

Follow-up: Full partition/refiner composition is now implemented and CPU-audited separately in [MOSS_IMAGE_PARTITION_REFINER_2026_10.md](MOSS_IMAGE_PARTITION_REFINER_2026_10.md). The original measurements above are unchanged.
