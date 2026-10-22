# MOSS concept ordering and sample exposures (2026-10-18)

MOSS now exposes the shared image concept-order contract for LoRA, Full, ReLoRA and native paired/outpaint Control. The planner, occurrence caption resolver and exposure tracker remain architecture-neutral. GPU was unavailable and neither polled nor used.

| Options / surface | Implementation and evidence | Boundary |
|---|---|---|
| enabled, category, min_items_per_concept, include/exclude | Shared Character/Artist classification; real MOSS losses consume concept-planned image batches; architecture registry/API contracts agree | Image items only; missing concepts retain shared background semantics |
| caption_aliases, match_natural_language | Shared alias/NFKC/caption matching and strict schema; preset/edit/request transport retains the complete object | Classification aliases do not rewrite user source captions |
| focus_batches, local_swap_window, background_placement, background_interval, replay_interval | Shared deterministic focus/background/replay segments, homogeneous bucket/reference signatures and plan fingerprints | Fixed datasets; priority training, online injection and resolution curriculum refused |
| batch_multiplier, batch_multiplier_mode, batch_multiplier_min/max | Fixed or uniform-integer sample exposures inside focus segments; partial batches retain actual sample counts | Multiplier v2 records occurrence IDs/caption RNG version; no assumption that every batch is full |
| Encoding | Source captions remain unchanged; per-exposure shuffled captions reach real Qwen features; swap_onthefly, cpu_prefetch and live encoding; plain v1 ordering also accepts frozen disk text caches | Multiplied exposures cannot use pre_encoded_cache; trainable Qwen retains its existing live-encoding contract |
| Methods / ownership | LoRA/Full/ReLoRA/native Control; independently owned Qwen adapters/Full weights; BF16, equipped gated/parent/hybrid models and packed sources | ReLoRA retains FP32/GAS1 and explicit owned-ConvRot materialization rules; tested cross-products are finite |
| Continuation | Actual clean/noise/time/text/mask/condition/loss-map tensors, captions/IDs, model weights, optimizer state, LR phase and exposure metrics compared with uninterrupted runs | Ordinary and MNT2/GAS3, partial pending gradients, strict plans, post-merge ReLoRA and epoch-crossing fixtures; changed classification/config and missing RNG recipe refuse |
| Control API | Real create/params/edit and YAML preflight preserve concept settings; native paired and self-supervised outpaint training exercised | Priority enablement remains independent; this change does not broaden unrelated Control contracts |
| Counters | Completed sample passes, true partial-batch sizes, concept population and loss/timestep state retained across continuation | Counts describe exposure, not convergence or quality |
| Frontend | Existing capability-driven controls now enable MOSS; all concept fields survive presets/edit/request transport | Owner build/type-check and live UI acceptance pending |

Two integration gaps were fixed. Control YAML construction previously tied concept serialization to the disabled priority-training arm, so an accepted MOSS Control request lost its settings before the runner. The common section builder now has an independent internal concept switch; MOSS Control enables it without enabling priority training.

More subtly, `occurrence_batches` intentionally seeds a forked RNG for each exposure batch. A checkpoint saved inside that fork previously captured its inner Python/NumPy/Torch states. Resuming restored those as the global states outside the next fork. Noise inside subsequent exposures still looked deterministic, but the next epoch's VAE prefill used different global draws and produced different clean latents. The real ReLoRA epoch-crossing fixture reproduced this. A ContextVar now exposes the outer states while the fork is active; the MOSS completed-batch runtime checkpoint captures those, with `rng_scope=exposure-boundary-v1`. Generator cleanup resets the context, including early close. An independent seeded Python/NumPy/Torch oracle verifies the restored outer draws.

Multiplied MOSS continuation requires the new scope marker. Ordinary legacy MOSS checkpoints without concept multiplication retain their existing unmarked RNG contract. Shared occurrence behavior and Ming's own continuation implementation are regression-tested; the additional ContextVar does not select a different draw sequence.

One existing shared exposure OOM fixture lacked the `config` attribute read by unchanged `BaseTrainer._forward_backward_with_oom_recovery`. The fixture now supplies an empty config. The production OOM implementation was not modified; the test continues to verify failed-prefix discard and image-order preservation.

The real native fixtures use known tokenizer words and nonzero CFG-null dropout, rather than only comparing planner metadata. Tests compare the loss inputs and completed exposure records as well as saved weights. Pending-gradient checkpoints and post-merge companions are copied to fresh output directories before continuation. Source captions and the four-image concept population remain unchanged.

The existing SSOT values are unchanged. OpenAPI includes a packed official-SFT request example; its verification reads headers and validates the request/preflight without loading official payloads or starting training. No server was started/restarted. Official-size GPU, quality, memory/throughput and remaining option cross-products remain pending; the overall MOSS goal remains active.


Verification: **224 CPU regression passes** in 201.22 seconds; the config-generator suite adds 19 distinct passing cases (52 with the 33 MOSS cases repeated). The final **33 dedicated cases** pass in 42.38 seconds with explicit optimizer-slot, LR-phase, source-caption and concept-population assertions. This is **243 distinct CPU cases**, with no CUDA execution. Frontend helpers pass **30 tests**, plus **12 TS/TSX syntax transpiles**; owner build/type-check is separate.

Changed Python compiles and real imports, including API/BaseTrainer, pass with CUDA untouched. OpenAPI/default checks and `git diff --check` pass; the official packed-SFT example passes header-only API/direct preflight. See the machine-readable receipt（非公開証跡） and [405-default / 445-row implementation table](data/moss_training_options_2026-10.md). Sixteen concept rows move from pending/refused to conditional acceptance; 42 pending/refused and 89 shared-but-unexhausted rows remain.
