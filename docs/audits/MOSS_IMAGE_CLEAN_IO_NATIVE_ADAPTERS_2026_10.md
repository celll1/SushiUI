# MOSS native clean adapters and Parent structure acceptance

2026-10-19, `codex/moss-image`, after `03f452354`. CPU-only; no deployed
weights, server lifecycle or GPU use. Native external/embedded FLUX.2 fixtures
are converted through the real independent-manifest clean calibration path.

## Shipped correction

Native clean artifact validation previously refused every hidden-grid declaration.
A valid Parent U-Net therefore could be created in memory but not reloaded with
its native VAE identity. Loading now permits hidden-grid geometry only when its
target stride is the native packed stride 16, its source stride matches the
alignment record, and its grid exactly matches the saved Parent topology.
A Parent topology without its alignment grid also refuses. Codec channels,
normalization, VAE hash, source/target identity and clean prediction checks stay
strict. Noise/grid-transport or legacy Parent spatial-input relabelling remains
refused for native bundles. This distinction keeps hidden execution geometry
separate from the codec's physical latent coordinates.

Main revision `c5f7976f9` was reviewed for the requested U-Net follow-up. The
MOSS branch already updated target-channel identity buffers through `rebind_grid`.
The shared implementation now follows main's `rebind_hidden_grid` name and
contract: only `hidden_grid` and `source_token_stride` can change. Source-config
hashes, codec identities and prediction contracts cannot change through this
operation. Calibrated coefficients and Parameter objects remain untouched.
This ports the shared identity contract without importing unrelated Anima
training experiments. MOSS continues to use its existing `coarse_integer`
position policy; Anima's `parent_average` policy is not implied by this port.

## Verified paths

The new test module reuses production training/generation acceptance helpers,
not a parallel numerical implementation. Its four-block native fixtures cover:

- LoRA/LoHa/LoKr/floating DoRA, FP32 ReLoRA and native Control: MNT2/GAS4 pending
  continuation, saved optimizer state, frozen clean/time head, actual adapter
  reload, inference output, unload restoration and generated image/provenance.
- Fresh clean refiners in joint/refiner_only/base_only modes: actual update,
  x0 prediction port, Full resave/load and generated image. Clean time-head LR
  ownership and same-codec velocity-Control refusal use existing independent
  assertions.
- A real Full update on a D256 fixture followed by actual CPU INT8 ConvRot
  export/load: quantized native linears, unchanged trained time-head tensor,
  exact retained raw VAE/BN tensors, codec identity and generated image/provenance.
- Twenty-eight-block 6-fine/16-coarse/6-fine Parent/hybrid transitions in FP32 and
  BF16: actual block input grids, original Parameter identities, identity digest,
  zero-output preservation, exact saved tensors, strict component reload and
  flattening. FP32 prediction reload uses 1e-6 arithmetic tolerance; BF16 source
  topology comparison uses the existing numerical tolerance.
- Actual Full optimizer-boundary Parent/hybrid conversion: unchanged named optimizer
  moments for retained owners, new structural owner initialization, continued
  updates, saved Parent load, then exact ordinary checkpoint continuation.
- Hidden-grid/topology/source-stride tampering and attempted prediction, codec
  identity or source-config hash changes refuse without declaration mutation.

Related structure-transition, target-channel IO and native/plain clean tests
run alongside the new cases. Syntax and real API/trainer imports use the CPU
CUDA guard. Final combined regression: **200 passed**, including **43 new cases**
and 157 compatibility cases, exit 0, no skipped tests
(`tmp/moss_clean_native_structure_regression.xml`). The final stronger full
6/16/6 block-sequence assertion passes four overlapping focused cases, exit 0
(`tmp/moss_clean_native_exact_grid.xml`). Syntax and guarded real imports pass;
CUDA remains uninitialized. Existing anyio/Pydantic/Anima-autocast/Transformers
warnings remain unsuppressed. Machine-readable evidence（非公開証跡）
records scopes and limitations. The option census remains 408 top-level entries /
448 rows, with no new defaults. Frontend builds/contracts are not repeated for
this backend-only follow-up; the prior frontend acceptance remains historical.

## Boundaries

Fixtures exercise real production classes with small widths; the D256 export
is a quantization-path check, not official-weight image-quality acceptance.
Physical GPU behavior, low-precision training, equipped structural adapter
cross-products, Qwen/EMA/REPA combinations and arbitrary codec/refiner changes
still require separate acceptance. Source velocity-refiner transfer remains
refused; optional shared-moment initialization is recorded below. The Full transition
preserves compatible optimizer state across an explicit structure change; it
does not make clean-head conversion itself an exact source-run continuation.
No frontend/API shape/default changed in this follow-up. Browser behavior is
not claimed; the existing generation/training UI contracts are unchanged.


Optional clean-head shared optimizer initialization is now recorded separately
in [the warmstart follow-up](MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md).
It resets IO and new-run state; source velocity-refiner transfer remains refused.
