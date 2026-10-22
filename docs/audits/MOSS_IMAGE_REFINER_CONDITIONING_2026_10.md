# MOSS refiner conditioning at generation (2026-10-21)

The original training refusal below is superseded for source-bound, resident
floating frozen-refiner inheritance by [adapter training acceptance](MOSS_IMAGE_FROZEN_REFINER_ADAPTER_2026_10.md).
Other inference, packed and offload contracts remain separate.

## Implemented scope

Compatible generation-time LoRA/LoHa/LoKr/floating DoRA and native Control can
now compose with equipped local-refiner models. The conditioned joint path runs
first, exports its restored-grid image features, and supplies those features,
current input/base prediction and current timestep to the existing refiner.
This is normal conditioning of the equipped model, not a claim that the original
unconditioned image or refiner's training distribution is preserved.

Enabled composition requires eval/no-grad execution. The refiner's existing
training ownership, gradient-enabled adapter/Control refusal, compatible packed
execution, topology, codec, feature-tap and offload constraints remain enforced.
No training method, adapter algebra pair, parameter or default is newly enabled;
shared adapter capability tables still decide accepted algebra/decomposition.
Existing request controls and their UI remain the interface.

Source-bound global LoRA and Control summary payloads can also feed the refined
model. Their former blanket refiner exclusions were removed; source summary
identity, native dimensions, codec identity/geometry and topology still validate
before use. A matching refiner does not bypass any of those checks. Failed
source adoption releases adapters and global ownership. This does not permit
new refiner training through a LoRA or Control trainer.

OpenAPI now describes this inference boundary. Existing per-image PNG/DB
request and effective Control/cache receipts retain strengths, windows and the
refiner cache policy. No new metadata schema or endpoint is required.

## CPU evidence

Initial 78 cases and the strengthened 102-case integration suite passed. The
latter uses four actual adapter families, six structural layouts and FP32/BF16:

- Native, residual, gated, Parent, hybrid and Parent-hybrid models compare the
  full conditioned prediction with an explicit adapted/controlled base forward
  and independent refiner assembly from captured pre-norm restored features.
- Both requested Linear branches must actually install. Unloading must recover
  every original tensor/key, while the adapted prediction must differ from the
  unadapted prediction. Control strength zero is exactly baseline.
- Nonzero global summary payloads support existing/absent source modules and
  selected native/gated/Parent-hybrid layouts. Saved Control reloads retain
  source/codec checks; source mismatches refuse with exact state recovery.
- All four image HTTP routes persist actual LoRA/Control/cache options and
  PNG/DB receipts, including window-driven cache invalidations.
- Native and Parent-hybrid resident versus immutable-block-streamed generations
  match with every adapter family and Spectrum-block/FBCache reuse. Tests retain
  the established 2e-6 absolute/2e-5 relative latent bounds and <=1 RGB-unit
  transfer bound; no tolerances were relaxed. They verify actual transfer byte
  accounting and all three window invalidations.
- Two real CPU AOT cases verify conditioned/refined block compilation with
  streaming; CUDA graphs/freezing remain disabled. Refiner, callback and cancel
  failures recover forwards, hooks, parameters and subsequent generation.
- Gradient-enabled and training-mode composition, including Control without
  adapters, still refuses before the conditioned execution.

CPU transfer substitution and aot_eager are distinct from physical CUDA/Inductor
acceptance. The final combined regression passed **364 cases**, including the
102 new integration cases and existing Full-refiner training, refiner-cache,
global adapter/Control and native/U-Net Control tests. A separate **4 cases**
passed for combined LoRA/Control/refiner with ragged paired NAG, SLG, Heun,
FBCache and exact protected-column retention, across native/Parent-hybrid and
FP32/BF16. Thus 368 distinct CPU cases passed. No baseline fixtures or numerical
tolerances required repairs in this change.

API/trainer imports were real, with CUDA-init triggers stubbed and CUDA asserted
uninitialized; changed Python files were compiled. **63 frontend contracts
passed**; type-check (zero diagnostics) and isolated production build including
normal lint/type gates both exited 0. Source review confirmed existing controls,
defaults, request serialization and cleanup/error paths across all four image
panels. No frontend source or dependency was changed. No server was started or
restarted; browser operation remains unverified.

## Remaining acceptance

Official-weight GPU quality, memory/speed, physical transfer and live-browser
operation remain pending. Learned refiners can react differently to conditioning;
tiny CPU numerical agreement establishes wiring and lifecycle, not quality.
Additional packed/codec/optimizer/structural products retain their own accepted
boundaries. Full refiner training remains separate from inference composition.
Probe roots are pre-registered; source/configuration/logs and embedded checkpoint
metadata are retained before owner-authorized synthetic/build cleanup.


## Owned probe cleanup

Five registered roots were terminal before cleanup. Source/configuration/logs,
input images, XML results and frontend reports were retained. Embedded headers
were archived for 1,501 synthetic safetensors packages, plus non-tensor optimizer
metadata/scalar counters from 336 files using weights_only=True (no unreadable
records). Fresh path/reparse/link/file-identity/hash/process checks preceded
owner-authorized deletion of 1,985 synthetic/build payloads totaling
**1,284,152,974 logical bytes**. All **2,963 protected paths** remained and
**2,962 regular-file hashes** matched; retained root content measures 18,763,443
logical bytes. These are file-size measurements, not parallel drive free-space
claims. Shared inventory/CSV were refreshed. Private evidence remains under
`<PRIVATE_PATH>`; no official model,
active training checkpoint, source worktree or shared cache was deleted.
