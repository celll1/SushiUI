# Production prefill analysis and shared ownership

Baseline `338624748`; branch `codex/production-prefill-analysis`. The initial stage below is historical CPU evidence. Subsequent [GPU acceptance](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) records physical measurements and adoption/recovery status. See the [CPU audit](../audits/PRODUCTION_PREFILL_CPU_2026_10_25.md), [plan](../decisions/PRODUCTION_PREFILL_ANALYSIS_PLAN.md) and [GPU queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md).

## Established workload differences

| Startup observation | Prior step 71865 | Latest step 72982 | Interpretation |
|---|---:|---:|---|
| Text and latent occurrences | 497 | 623 | 25.35% more requests in the same 256-batch prefill window. Batch cardinality and resumed position differ. |
| Initial latent buffer source keys | 220 | 254 | More distinct sources; this is not a processed-pixel identity count. |
| VAE cache misses / raw encode calls | 219 | 254 | 15.98% more forward work under the existing canonical posterior cache. |
| VAE cache hits | 278 | 369 | Every hit still performs file decode, preprocessing, key work and fresh posterior sampling. |
| Latent loop progress display | approximately 88s | approximately 123s | Rounded progress clocks suggest roughly 11.5% more time per occurrence, but do not split CPU work from CUDA waits. |
| Inclusive prefill | text 19.836s + latent 91.468s | parent 148.169s | Ownership changed: the new parent contains the outer main/state round trip. Child-only comparisons omit those transfers. |

The raw VAE miss counts approximately track distinct sources; cumulative evictions 507→702 do not by themselves establish VAE cache thrashing. Both restarts use the original settings, but process different batches. The resume cursor is applied before the initial prefill window. The old logs do not preserve per-item processed geometry or decode/kernel timings, so they cannot establish the remaining cause or an exact code-regression percentage. No real dataset pixels were opened for this investigation.

## Shared and individual components

| Component | Shared owner / individual behavior | Reason and boundary |
|---|---|---|
| Workload summary | `prefill_metrics` uses the existing `startup_timing` owner; report tool retains the summaries | Count occurrences, bounded source/shape cardinality, target pixels, cache hits/misses and host operations. No paths/captions, CUDA synchronization or GPU tensor telemetry in logs. Later refills run without an active startup summary. |
| Initial file decode | Shared `prefill_images` context in BaseTrainer | One worker and at most an active plus one lookahead image. Preserve original PIL object/mode/metadata and consumer ordering. Preprocessing/crop RNG, scalar encode, sample RNG and buffer writes stay on the consumer. Stop checks precede first I/O/result consumption; cleanup joins an in-flight decode and closes unused images. RAM scales with source image sizes, not just target buckets. |
| Online bytes, video, reference/control and MOSS | Existing synchronous or native owners | Those contracts carry mutable bytes, clips or condition/reference media; they are not passed to the new file worker. Ming's native prefill remains native. |
| FP32 uploaded-input key | Shared `stage_vae_input` / posterior-cache wrapper for Anima, SD1.5, SDXL and Flux2 | These handlers pass the prepared tensor to `encode`. Hash the FP32 host pixels before upload, bind to the copied tensor, dtype/version/storage and value-preserving singleton views. This removes an eligible key-building D2H copy; it does not cache sampled noise or skip source reads. |
| Rebuilt PIL inputs / other paths | Existing actual-pixel digest | Qwen2.1, Lens and Krea2 rebuild pixels in individual processors. Pixel-native models bypass the VAE. Unsupported families, CPU/BF16 conversions, replaced/mutated/non-singleton transforms and expired bindings retain the existing digest. No blanket all-architecture speed claim. |
| Frozen producer validity | Existing `producer_identity` and `EncoderReuseCache` | Training flags, parameters/buffers/config/tiling and actual input shape/dtype still govern reuse. Native encode arguments retain the previous bypass. Cache budget and eviction policy are unchanged. |

The input fingerprint is scoped to one actual upload. It does not use filenames/mtime, and its weak device reference cannot retain a GPU input after encoding. The existing posterior parameters are copied and sampled on every exposure, preserving the sampling stream. The prepared-host path has bounded Anima CUDA acceptance in the linked GPU audit: matched quiet prefill improved 4.78%, with unchanged allocator peaks. The original independent-backward max gate failed for telemetry; exact deterministic controls and the unchanged RMS gate establish the narrower acceptance. This does not approve every architecture or long-run trajectory.

## Reading the new summaries

`workload` events appear on the existing startup log channel for initial text/latent scopes. Text summaries count caption requests and split encoding from result-to-CPU work. Latent geometry is bounded to 64 bins plus an overflow bin, source cardinality to 8192 keys. Labels include decode worker/wait, preprocessing, image upload, producer identity, input digest, cache lookup/store, raw encode, dispatch/sampling and latent-to-CPU copy.

Worker decode duration overlaps consumer work. Raw encode/dispatch durations are host enqueue intervals; latent copy can include pending CUDA work. Parent/child operation times are inclusive and must not be summed into a kernel or critical-path total. Main/optimizer transfer ownership remains in the existing residency helper and parent span. Old logs without these summaries cannot be retroactively split into these categories.

The GPU queue preserves the original measurement and baseline-overlay requirements; the linked audit records their completed Anima execution and production adoption. The internal decode/key optimization adds no public option/default or frontend control; the separate Hub checkpoint feature does.

The subsequent [executable probe preparation](PRODUCTION_PREFILL_PROBES.md)
provides the complete committed baseline binding, five profile switches, quiet
repetitions, immutable scalar metadata and strict result collection. CPU
constructor/micro/ownership acceptance is recorded separately. The subsequent
physical audit establishes bounded Anima acceptance, main adoption and original full-data production recovery.
