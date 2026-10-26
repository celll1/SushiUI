# Concept preview / prefill implementation

The grouped CUDA gates passed on run185's Hybrid U-Net/CNN structure and were integrated into main. Original full-production recovery reached step 73006 with finite updates, 942 named states restored / 0 fresh, CNN epsilon 1e-10 / 194 FP32 tensors and identical params/sample/YAML. First production update took 325.797 seconds. See the [GPU audit](../audits/CONCEPT_PREFILL_GPU_2026_10_25.md), [CPU audit](../audits/CONCEPT_PREFILL_STARTUP_2026_10_25.md), [initial plan](../decisions/CONCEPT_PREFILL_STARTUP_PLAN.md) and [finite GPU queue](../decisions/CONCEPT_PREFILL_GPU_QUEUE.md).

| Component | Shared owner or individual path | Reason / contract |
|---|---|---|
| Fixed-geometry count classification | `concept_batch_order.count_concept_epochs` reuses the existing `_classification` result inside one invocation | Same prepared items/config/seed; epoch changes shuffle and multipliers but not classification. This accepted version has no cross-call persistence; the separate [derived-plan restore candidate](STARTUP_PLAN_RESTORE.md) adds validated persistence with its own acceptance gates. |
| Scheduling and multiplication | Existing `_source_schedule` / `_segment_multiplicities` | Complete plans and previews use the same owners. Fixed multipliers need no RNG construction; uniform duplicates reuse the identical identity-keyed draw within that segment. |
| Fixed-multiplier count | Shared exact arithmetic over original source segments | Each bucket has at most one partial source batch, so a complete additional exposure has the same count. No occurrence/caption materialization or plan ABI change. |
| Dynamic geometry, replay, packing | Existing per-epoch geometry and full planner fallback | Crop/random geometry may consume RNG; replay and packing depend on sequence/cursor. They are not replaced by the cached count path. |
| MOSS online/crop/concept curriculum | Existing native count/journal delegation | Those owners change active data/geometry and have explicit continuation contracts. No cross-owner cache is added. |
| Consecutive initial text + latent swap prefills | `optimizer_residency.initial_prefill_residency` wraps the existing shared parking policy in BaseTrainer | Park main weights/state once, encode text then latent with the existing scalar calls, restore once. Encoders remain sequential; original moment devices and exception/cancel restoration stay owned by `encoder_refill_residency` / `park_optimizer_state`. |
| Text-only / latent-only startup | Existing independent BaseTrainer path | The new context yields inactive and leaves the original offload/restore sequence intact. |
| Native Ming and other loops that bypass shared prefill | Existing native dataset/conditioning/residency owners | Multimodal/fused/trained component ownership is distinct. CPU regression covers Ming's existing native lifecycle; no blanket official-model CUDA claim is made. |
| Frozen encoder cache | Existing `encoder_reuse` subsystem | Keep producer identity/invalidation, caption keys, processed inputs and posterior parameters. Do not create a parallel cache or cache sampled noise. |

`initial_encoder_prefill` is one inclusive host span around the combined startup scope. It includes the outer main/optimizer transfers that previously belonged to separate text/latent scopes. Its children are still `text_swap_prefill` and `latent_swap_prefill`; do not add parent and child times. Logging does not synchronize CUDA or inspect tensors.

The new scope changes residency lifetime, not the VAE/text math, item order, CPU buffer keys, encoder cache policy, posterior RNG or training settings. It applies where the shared BaseTrainer reaches both initial `swap_onthefly` prefills; architecture capability/admission continues to decide whether that path is reachable.

## Remaining opportunities

- **Avoid the first temporary-seed preview:** potentially substantial, but reading a checkpoint seed before normal admission must be designed around selected/fallback checkpoint paths, state/config fingerprints, crop/packing transitions and LR anchoring. This candidate retains the two valid seed-specific previews and never shares classification across them.
- **Batch text / VAE encode:** variable shapes, padding, reference conditioning, posterior RNG and trainable encoders make this a numerical change candidate. Measure before selecting an option/default; current scalar calls are retained.
- **Pipeline CPU image decode:** use bounded queues, preserve input/RNG order and cancellation, and recheck general-only image admission for agent probes. No real image decoding is added to this CPU investigation.
- **Producer/cache-key overhead:** the existing frozen-encoder cache scans module versions and hashes processed input; profile CPU work and transfers inside the grouped GPU window. Skipping invalidation or caching sampled latents would change semantics.
- **Repeated-source prefill:** latent buffers retain the last sample for a source, but every encode can advance posterior RNG. Removing duplicate encodes without preserving the complete RNG stream is unsafe. Existing posterior-parameter reuse already removes eligible frozen codec work while retaining sampling.

The GPU comparison measured concept previews at 173.934→56.600 seconds and combined eight-item prefill at 10.143→5.578 seconds. Main-model/state transfers fell from two round trips to one; peak allocated/reserved memory in the main comparison stayed 20.709/21.141 GiB. Inputs, encoded payloads, RNG and loss components matched. Learned weight differences stayed within calibrated old/old CUDA variation. AdamW8bit raw storage comparisons do not establish dequantized moment error or bitwise trajectory equality. Synthetic paired-encoder ownership gates cover shared success/cancel/error restoration, including resident trained TE2 in latent-only mode; they do not establish official SDXL quality or speed. Details and limits remain in the GPU audit.

The actual full-production prefill took 148.169 seconds at the resumed position; the earlier restart's prefill was 111.304 seconds at a different checkpoint/batch. These are separate observations with different images/buckets/cache conditions. The matched-subset speedup is not a claim that every production prefill became faster.

The subsequent [production-prefill CPU investigation](PRODUCTION_PREFILL_ANALYSIS.md) established 497→623 occurrences and 219→254 actual VAE encodes in the two startup windows. It adds aggregated workload timing, bounded decode lookahead and an exact-upload FP32 input-key candidate in a separate branch. CPU parity and synthetic decode timing are recorded in the [CPU audit](../audits/PRODUCTION_PREFILL_CPU_2026_10_25.md). Those candidates are not applied to main; physical CUDA speed, VRAM and equality remain in the [next GPU queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md).

## Prefill / planning / Hub acceptance (2026-10-26)

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)にprefillの反復比較、計画のcold/warm復元、独立backward上限の未成立と決定的対照、共有/個別Hub保存と本番復旧を記録する。Animaの実証を全公式architectureへ外挿しない。
