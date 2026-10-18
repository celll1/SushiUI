# MOSS U-Net TREAD (2026-10-18)

Resident Full/LoRA/FP32 ReLoRA now support resolution-aware U-Net TREAD with the
existing controls. Native flat spans retain their original gather-once/scatter
behavior. U-Net routing restores dense geometry after each routed joint block;
this defines its extension across structural boundaries, rather than disabling
routing when a span crosses a down/up boundary. No API field/default or inference
parameter tensor is added.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| Joint routing | Gather the selected physical image rows and every current caption copy, execute the native joint block, scatter into the dense stream | Bypassed image rows carry the block input; captions are never dropped |
| Structural boundaries | Pooling, upsampling, learned convolution/refiners, fusion and skip transports receive complete grids | These dense operations can mix routed/bypassed information; this is not a claim of flat-span equivalence across structural operations |
| Plan geometry | One batch-shared index set per unique physical H/W, in first declared topology order | Every declared grid is planned, even if a particular span does not visit it; equal counts with different shapes are separate grids |
| Replay | Prepare all grid plans before joint-body checkpoints; partitions prepare the tile plan outside its outer checkpoint | Gated-teacher and encoder replay reuse the same indices; an undeclared grid refuses without redrawing RNG |
| Rotary / text | Gather the supplied current-grid rotary rows and retain all true-length caption copies | Root/parent/coarse coordinate transport remains in the existing runtime; sparse indices never regenerate a smaller centered grid |
| Stochastic depth | Existing shared native-block mask excludes the routed span when any grid can route | One-cell grids bypass routing; a zero ratio is RNG/output-exact against ordinary stochastic U-Net execution |
| Topologies | Residual/gated/parent/hybrid, CPU/recomputed skips, nested/anisotropic regions and integer/rational parent ratios | Nested gated-teacher replay has an additional independent gradient/RNG matrix |
| Refiner / Qwen | Every Full refiner mode retains complete restored prediction/features; frozen/evaluated bases keep owned conditioning gradients | Full/LoRA/ReLoRA live Qwen and Full EMA continue exactly; refiner-only REPA stays independently refused |
| Codecs / REPA | Existing and fresh preserve-N/D paired Full codecs retain their existing IO contracts; protected outside-route REPA taps retain physical geometry | Actual Full/LoRA/ReLoRA projector sidecars and optimizer moments continue |
| Adapter family | Ordinary LoRA, LoHa, LoKr and floating-base DoRA share the native sparse joint-block execution | Architecture-neutral capability tables and packed/DoRA/materialization boundaries remain unchanged |
| Runtime receipt | `moss-unet-routing-v1` binds topology, complete-grid transport, plan order and position policy | Corrupt routing recipes refuse before model updates; stochastic-only recipes remain unchanged |
| Public API/UI | Inherited-source create/read/edit/YAML; official packed-SFT default-U-Net LoRA example header preflight; preset/request and static form review | Defaults/types and existing error/cancel paths remain unchanged; owner semantic build/type-check and interactive acceptance pending |
| Generation | Conditional-only loaded Full and original-source plus DiT/TE adapters run all native block indices; Full refiner PNG previews and quantized exports are exercised | No training route plan is installed for inference; official-weight GPU quality/memory/speed acceptance remains pending |

The independent execution port uses the existing dense U-Net/parent structural
runtime but implements the joint-block routing, manual mask/indices draws,
rotary gathers, caption retention, residual scaling and padded physical core
assembly itself. It does not call the production routing plan builder, selector,
U-Net depth-state helper, gather/scatter integration or sparse joint-block port.
Profile grids are declared independently in the oracle. CPU/recomputed hybrid
skips compare against identical-weight resident skip storage.

The main matrix covers nine profiles, TREAD alone/combined stochastic depth,
spans crossing down/up boundaries, FP32/BF16, checkpoint on/off, full-frame/tiled
execution, ragged captions, live protected REPA features and real body dropout.
Predictions, every input/base/summary gradient, joint-row counts, forward RNG draw
order and unchanged RNG after backward are checked. Additional cases cover
summary absence, rational parent ratios 2, 3, 3/2, 1/2 and 3/4, nested gates, every refiner
mode and frozen/live caption gradients. A zero-initialized frozen 1:1 parent port
matches canonical native span output/RNG and all shared parameter/input gradients.

Bounds remain atol 4e-6 / rtol 3e-4 for FP32 and atol 3e-3 / rtol 4e-2 for BF16.
Actual model/optimizer/EMA/projector continuation retains 1e-6, text reload 1e-5,
floating generation reload 2e-5 and packed endpoints atol 4e-4 / rtol 1e-3.
These tiny-fixture bounds do not establish official-weight image quality or
resource savings. Dense structural canvases remain resident.

The final distinct accepted counts and source hashes are in
the CPU receipt（非公開証跡）. Exploratory failures and
repeats are excluded. All suites use the repository venv, CUDA initialization
stubs, forced-false CUDA availability and a final uninitialized assertion. No GPU
is queried/used; no server is started/restarted. Frontend semantic build/type-check
remains owner-run.

U-Net folded BlockSkip, partition plus Block Swap, remaining option cross-products,
GPU acceptance and owner UI acceptance remain work for the broader MOSS goal.

Accepted CPU evidence: **1196 passed, 6 CUDA cases skipped**: independent routing 288, boundaries 62, actual integration 95, nested gates 8 and compatibility 743. Exploratory/repeated runs are excluded. Node request/UI contracts pass 51 cases and 13 TS/TSX syntax transpiles pass. Changed Python sources compile; all six changed production modules and API routes import with CUDA untouched. All 49 checked SSOT/API/OpenAPI defaults agree and no default changed. The option inventory remains 406 top-level defaults / 446 rows; these results do not promote unexercised cross-products.

Follow-up: resident U-Net folded BlockSkip is now supported; the historical refusal above is superseded by [the folded CPU audit](MOSS_IMAGE_UNET_FOLDED_2026_10.md). Original acceptance counts remain historical.
