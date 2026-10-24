# Fixed-condition KV cache GPU acceptance — 2026-10-24

Eight bounded GPU groups passed on RTX 6000 Ada 48 GB, with maximum output error 0
and zero cache retention after teardown. Source: `f0de2c076`; raw logs, source
snapshots, all failure history and generated PNGs are retained in the ignored
local evidence/artifact inventory. Sanitized receipt（非公開証跡）.

Native Anima and dense/packed YuE2 final rows ran after that source commit.
Earlier micro/SDXL/hybrid rows use equivalent relevant hooks and explicit
nonbinding 256 MiB budgets: shared-hook hashes and unchanged YuE math/hybrid
txt2img ASTs were checked. Their input settings remain reproducible.

## Final measured results

| Scope | OFF seconds | ON seconds | Time reduction | Peak allocated GiB OFF → ON | Output error |
|---|---:|---:|---:|---:|---|
| sdxl | 1.591 | 1.673 | -5.2% | 7.178 → 7.226 | 0 / identical PNG |
| anima | 2.162 | 1.768 | +18.2% | 6.309 → 6.536 | 0 / identical PNG |
| anima-hybrid | 2.550 | 2.380 | +6.6% | 6.375 → 6.605 | 0 / identical PNG |
| yue2 NAR | 4.723 | 3.528 | +25.3% | 6.783 → 4.149 | 0 / latent only |
| yue2-packed NAR | 5.537 | 3.465 | +37.4% | 3.454 → 2.134 | 0 / latent only |

Images use 512 px, 16-step txt2img, identical seed/noise, keep-hot, balanced
OFF/ON/ON/OFF order and medians of two samples each. Model load is separate.
Forward CUDA-event spans, allocated/reserved peaks and cold records are in the
receipt. Extra image modes use 4 steps and prove behavior, not stable throughput.
Instrumentation captures pre-decode latents; both paths include its overhead.
GPU clocks/OS noise were not fixed. These are small-sample measurements.

YuE2 warm OFF is the final OFF trial; warm ON is the median of its two trials,
so the first cold-prefill/kernel trial is reported separately rather than used
as a warm baseline. Total NAR time includes staging/prefill; it excludes model
load, AR semantic generation and audio VAE decode. Full and restricted prefix
rows both match exactly, with 1 prefill for ON versus 64 for OFF per 32-step solve.
The fixed codec sequence is protocol-valid synthetic input. This is not music
quality acceptance or an end-to-end song speed measurement. YuE2 already used
ON before this change; the contrast verifies that existing optimization.

## Default decision

- Image cache stays **OFF**. SDXL is slower in this tested setup. Anima benefits,
  but retains extra memory; it is an opt-in choice, not a free optimization.
- Opt-in capacity becomes **512 MiB**, not preallocated memory. Native Anima CFG
  needs about 228 MiB of unique storage; its three-context NAG exceeds 256 MiB.
  Actual entries remain bounded by LRU. SDXL/hybrid rows used explicit 256 MiB,
  a nonbinding limit there; native Anima final modes use 512 MiB.
- YuE2 remains **ON**, preserving the existing production algorithm and enabling
  AR offload. OFF needs both halves resident and is a diagnostic comparison.

## Implementation findings and repairs

Shared source/output storage is now counted once across cache entries. Charging
the same Anima conditioning tensor per block caused 877 evictions and no reuse
under 256 MiB. Counter references release storage on its last eviction and clear.
CPU alias/eviction and GPU native/hybrid checks cover the correction.

Packed YuE2 registers weights as buffers. Module.to replaces their tensor objects,
so blanket object-identity comparison across device transport is insufficient.
Owned AR offload validates the old producer, moves only known components and
rebinds the guard afterward. Subsequent arbitrary changes are still refused.
Production staging and low-level synthesize use this contract. Real dense and
INT8 ConvRot GPU rows, plus a CPU simulated-buffer replacement, pass.

Anima img2img/inpaint returned two values while the public API/nested outpaint
requires three. The return boundary is corrected without changing computation,
weights or product RNG. All six native image modes now execute and match.
The probe resets Python/NumPy/Torch RNG because existing VAE posterior.sample()
uses global RNG; fixed generation seed alone did not hold every input constant.
No numerical tolerance was loosened to hide that measurement-condition error.

## Publication and production recovery

| Before publication | Evidence |
|---|---|
| Numerical/lifecycle | Eight GPU groups; micro FP16/BF16, mutation/adapter/gradient/cancellation, 32 real image rows and 16 real NAR rows |
| CPU | 118 tests + 17 subtests; 20 changed Python files compile and real-import; CUDA uninitialized in CPU validation |
| Frontend | 79 contracts; fresh final isolated type-check/build exit 0 after updating help text; main contracts 79 pass |
| Defaults/contracts | SSOT/OpenAPI/API/UI/queue/replay/metadata consistent; training-defaults AST unchanged |
| Latest main | ff-only integration; existing owner frontend/.package_hash SHA preserved; no source conflicts |
| API activation | Existing restart endpoint used once while training stopped; live defaults and original Ming model source verified |

run185 resumed once from step **50189** and reached **50191**, finite loss **0.14737004**. Named optimizer: **942 restored, 0 fresh**; `Anima_Original_UNet6F16C6F_CNN256_step_050189_optimizer.pt` was loaded. Original params/sample/YAML match. No probe weights/settings were adopted.

The unchanged configuration initially reconstructed 3,799,787 scheduler steps,
then restored the original 3,801,424 after cache/bucket preparation. Both notices
preserve the schedule through step 50,189 and continuously map the remainder.
These notices are retained in the receipt; no training parameter was changed.

## Bounds and remaining gates

SD1.5 has GPU attention-shape coverage, not local pretrained image acceptance.
The existing initialized Anima hybrid is a topology/parity check: its blurred
baseline is identical under cache ON/OFF, and is not a trained quality result.
Native SDXL/Anima images were inspected and are nonblank. Additional sizes,
long prompts/batches, real trained LoRA/Control/Style compositions and browser
operation remain separate acceptance cells. Compile requests still bypass this
cache; training gradients and changing self-attention are not cached.
These bounds do not require enabling an unvalidated default.

## Follow-up matched run185 comparison

The hybrid row above uses the saved initialized 16/8/4 example and is not the
production run185 topology. The [subsequent matched investigation](ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md)
uses its actual 6F16C6F/CNN256 checkpoint, explicit matched precision/companions,
six samples per cell and separate component/kernel timing. It records a 512px
penalty and 1024/1536px benefit; the historical KV ON/OFF evidence above remains
unchanged.
