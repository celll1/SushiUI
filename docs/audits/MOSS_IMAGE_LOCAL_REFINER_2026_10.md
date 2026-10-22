# MOSS native local-refiner prediction port

Superseded for training enablement by the [Full lifecycle audit](MOSS_IMAGE_LOCAL_REFINER_TRAINING_2026_10.md). The text below records the prediction-port stage at `c8db6008`.

Date: 2026-10-17. Status: prediction/artifact integration implemented; public
training lifecycle remains pending. This is a port of the existing
[common contract](../decisions/LOCAL_LATENT_REFINER_DESIGN.md), not an additional
training method or a quality acceptance result.

## Implemented boundary

The native MOSS codec produces C channels at image scale 8. The transformer
receives a reversible channel-major, row/column-phase 2x2 pack (4C channels at
scale 16). The refiner consumes the unpacked normalized current state and
unpacked external `epsilon - x0` prediction. Its final result is repacked for the
existing sampler/loss interface. Native production C is 32; tiny tests use C=2.
No decoder or extra noise is consulted by this prediction port.

The feature is the current call's image prefix after the last joint block and
before final normalization/head modulation. True-length text participates in
joint attention but never becomes a spatial feature. The feature grid is the
packed image grid; the common component projects its 2x2 phases onto the raw
codec grid. Features are local return values, without persistent hooks or a
training-only cache. Timesteps are converted from MOSS's [0,1000] clock to the
common physical sigma [0,1]. Every batch item uses its own sigma.

The existing forward returns unchanged when the branch is absent. Equipped
forwards apply the common component exactly once after the external prediction
boundary. `refiner_only` evaluates the base under `no_grad`; `base_only` leaves
the base graph intact through a frozen branch. Parameter ownership and optimizer
mode transitions are not exposed through MOSS training yet.

## Artifact contract

- The initial port requires the native bundled codec, with an explicit weight
  hash, codec config, normalization, packing and scale declaration. Source and
  target identities are the same for this native-codec port.
- The manifest binds codec declaration digest, feature tap/width/placement,
  physical clock, prediction convention and common profile. Single-file and
  shard-index readers install the branch before strict transformer state load.
- Missing/orphan tensors, wrong dtype/shape, malformed manifests, changed codec,
  feature or clock, and unknown training mode fail closed.
- Refiner parameters stay FP32 across model casts and floating state reads.
  Production Full checkpoint writing retains FP32 branch tensors even for BF16
  output and carries the shared manifest/mode metadata. Export requires the
  same native bundled codec; omission/change is rejected before file creation.
- Native resident floating execution is the accepted boundary for this port.
  Swapped codecs/parent grids/U-Net, external adapters, Control, NAG, skipped
  layers, training-depth transforms, block swap, quantization and reuse caches
  require separate acceptance. Equipped execution refuses these combinations.

## CPU evidence

`backend/tests/moss_image_local_refiner_test.py` exercises the actual native
transformer, shared refiner and production reader/writer, with a real tiny
`AutoencoderKLFlux2` payload. Final focused native-plus-port run: **70 passed**, including:

| Contract | Evidence |
|---|---|
| Zero initialization | Exact original output, FP32/BF16, checkpointing off/on |
| Prediction geometry/clock | Independent pack/unpack and explicit final-feature/physical-sigma oracle; rectangular grid and ragged B=3 text |
| Backward | Oracle branch gradients; native base gradients within FP32/BF16 accumulation tolerance, checkpointing off/on |
| First/second update signal | Initial output projection gradient, initially zero context gradient, nonzero context gradient after output update |
| Mode graph boundary | Joint/base-only/refiner-only base and branch gradient presence |
| Artifact restoration | Exact stored tensors and FP32 masters; FP32 output within 1e-6, BF16 output exact |
| Real Full writer | Single/sharded FP32/BF16 output, manifest retention, branch precision, real VAE reload/reexport and missing-bundle refusal |
| Real sampler | CFG on/off, exact zero-branch trajectory, one branch call per prediction, masked source preservation; active Spectrum output/block and FBCache refused before prediction |
| Invalid artifacts/execution | Missing/orphan/dtype/codec/feature/clock/mode failures; unsupported execution paths refused |

Identical FP32 tensors can show approximately 1.2e-7 output differences after
restoration in this CPU environment. The diagnostic found this already in the
native base/head, before the refiner; restored tensor equality and prediction
agreement are checked separately. The zero-attach and explicit forward oracle
comparisons remain exact. FP32 base-gradient oracle tolerance is 1e-7 absolute /
1e-5 relative; BF16 is 0.002 / 0.04 because equivalent feature-edge accumulation
can round differently. These bounds are numerical integration checks.

Changed backend modules are compiled and really imported with the documented
CUDA initialization stubs; the harness asserts CUDA remains uninitialized.
A separate shared-refiner/Anima/MOSS cache-and-sampler run passed **295 tests**
with **24 CUDA skips**; the two subsequently added shard cases also passed in
the final focused run. The broad MOSS compatibility batch passed **1420 tests**
with **129 CUDA skips** in 564.69 seconds. It started at the initial prediction-port
stage; subsequent cache/preflight guards and added tests were verified against
the final tree by the focused/shared batches above. These overlapping counts
must not be added together. Main was reviewed through `20b3bf2c`: relative to the
already ported `798bc48c`, its only difference is three Anima audit lines.
GPU, official-weight quality/performance and owner frontend acceptance are not
claimed. No frontend/API/default surface changes are made in this stage. Static review
confirmed the existing six refiner request fields/defaults and capability-driven
training UI; the MOSS enablement refusal is retained. Owner frontend build and
type-check were not run.

## Remaining integration

MOSS `latent_refiner*` controls remain `pending_or_refused` in the option census.
The trainer explicitly refuses an equipped branch until all lifecycle hooks are
connected, including off/detach, avoiding an unimplemented removal request or
accidental training of the branch under the wrong ownership rules.

Next: connect Full attach/inherit/detach and all three modes, separate branch LR,
optimizer parking/EMA/width migration and strict continuation; preflight through
API/YAML; native generation/sample/CFG acceptance; then lift the capability
refusal only for accepted combinations. Swapped codec and U-Net feature
placement must use their explicit grid mappings rather than guessed resizing.
The full MOSS integration objective remains open.

Machine-readable CPU receipt（非公開証跡）.
