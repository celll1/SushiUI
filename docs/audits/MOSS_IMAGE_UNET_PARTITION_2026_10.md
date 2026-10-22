# MOSS native-grid U-Net partitions (2026-10-18)

Residual, output-preserving gated, and learned hybrid U-Nets can train complete-coverage native-codec partitions with global summaries across Full/LoRA/FP32 ReLoRA/Control. Native v1 recipes retain their previous geometry and continuation behavior. Equipped runs use `moss-partition-unet-v1` with exact topology, cumulative alignment and centered full fine/coarse position semantics.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| Planning | Core boundaries align to cumulative region factors; hybrid halo first covers the shared convolution/interpolation radius, then rounds outward; exact complete coverage | Fixed 2-way needs a splittable aligned axis; 4-way needs two cells on each axis; threshold respects minimum coarse geometry |
| Positions | Fine RoPE remains the exact full fine-canvas slice; coarse callbacks scale full canvas and tile origin by cumulative integral factors | Codec alignment remains unaccepted; parent transport is covered by the follow-up parent audit |
| Replay / gradients | Non-reentrant tile replay agrees with an independent tile graph for outputs, text/time/latent and every parameter gradient | Local attention/convolution boundaries change the function; dense full-frame equality is not claimed |
| U-Net layouts | Residual/gated/hybrid GPU/CPU/recomputed saved skips, nested regions and anisotropic factors | Training Block Swap, depth transforms and refiner combinations remain refused |
| Global summaries | Full noisy-canvas summaries enter the fine image embedding before the U-Net body; fine tile queries use full-canvas K/V | Full checkpoints and source-bound LoRA/ReLoRA/Control payloads retain original source semantics; structural LoRA restrictions still apply |
| REPA | Features stitch at the actual fine/coarse physical tap grid with integral core mapping; actual projector updates verified | Teacher domain/quality and remaining cross-products unaccepted |
| Training | All four methods, native/ConvRot, MNT2/GAS2 exact model/optimizer continuation and live Qwen scopes | ReLoRA remains FP32 with exact merged-base companion; Full/LoRA/Control have BF16 master checks |
| Generation / contract | Full reload and original-source LoRA/ReLoRA/Control generation preserve global payloads and restore owned changes; API create/read/edit/YAML and official-SFT example | Structural artifacts keep existing strength/window constraints; owner live UI/build/type-check and official GPU quality remain pending |

The shared rewiring gate admits MOSS partition/global fields only through MOSS topology validation. The original scope rejected parent grids; the [parent partition follow-up](MOSS_IMAGE_PARENT_PARTITION_2026_10.md) extends the coordinate and prefix contracts. Runtime checks cover direct model/tile calls. Native recipe bytes remain unchanged; equipped recipes explicitly bind topology/alignment/resolved halo policy, so a changed halo or continuation contract refuses before updates. Saved Full global modules and Control bind/load paths now validate supported native-grid topology rather than rejecting every U-Net.

Float32 output tolerances in the independent oracle are atol 3e-6/rtol 1e-5, with input/parameter gradients atol 3e-6/rtol 1e-4. Native packed generation uses a tiny-fixture atol 4e-4/rtol 1e-3 bound because quantized activation boundaries can amplify FP32 instance rounding; exact weight restoration and strict continuation are checked separately. Official-weight numerical/convergence/quality, GPU memory/speed/kernel behavior and remaining option combinations remain required work.

Final evidence is recorded in the CPU receipt（非公開証跡）. No GPU was queried or used, no server was started/restarted, and frontend semantic build/type-check remains owner-run.

Hybrid context uses the shared `resolved_partition_halo` contract before outward alignment; the actual receipt reports requested and resolved halo. A larger nonzero-origin hybrid tile graph verifies every gradient after this expansion. Default U-Net presets resolve from the selected header before loading, including an actual CPU preset run and official-SFT header-only preflight.

Parallel main work was observed without changing it: an uncommitted `dit_structure_transition` option and a pure `swap_topology` resolver are in progress. They are not merged into this branch; structure-transition integration remains required work once that contract stabilizes; equipped parent partition support is covered by the follow-up audit.

Final evidence: **478 distinct CPU cases passed** (98 dedicated, 290 native partition/global regressions and 90 shared rewiring/U-Net regressions). Node checks passed 45 tests and syntax transpiles passed 13 files. Changed Python compiled and 10 production modules imported without CUDA initialization; all 32 checked SSOT/API/OpenAPI defaults agree. Official-SFT explicit/default preset examples passed header-only preflight. GPU and owner semantic frontend acceptance remain pending.
