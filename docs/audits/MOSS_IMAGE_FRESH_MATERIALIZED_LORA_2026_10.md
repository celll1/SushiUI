# Fresh MOSS LoRA with explicit owned ConvRot materialization

Baseline `9af579bae`, branch `codex/moss-image`. CPU only.

## Contract

Ordinary MOSS LoRA can now start a fresh run directly from the configured INT8 ConvRot package with `full_finetune_dequantize_int8_base=true`. Only owned DiT/caption/Qwen language Linear targets decode to frozen FP32 base Linears before adapters are installed; unowned targets retain packed storage. The existing source-bound `owned-convrot-fp32-v1` execution record persists through saves, weights-only initialization, normal continuation and generation against the original INT8 package. No ReLoRA merge history is created or imported. Source files are never rewritten.

This uses the existing explicit option and default false. FP32 weights, computation and factors, mixed_precision=false and ordinary LoRA are required. Nonordinary families fail in public/direct preflight; their existing floating-target paths remain available without this opt-in. An initializer or resume without a saved materialization declaration still refuses this opt-in; changing an existing adapter's base execution is not inferred. A fresh request with neither packed owned targets nor a decoded frozen execution scope refuses before training, preventing a no-op declaration that could not resume. Existing Full/ReLoRA and inherited ordinary LoRA contracts remain intact. The UI describes fresh as well as inherited use, and OpenAPI includes a caption-only new-run example.

Parent frozen-source identity is now captured before decoding for a fresh run. The initial Parent resume test exposed the previous ordering: saving a digest of decoded weights could not match the packed source checked before resume materialization. Preserving the original digest fixes this without weakening the existing source/ownership/execution checks. The failed initial log is retained.

The direct-trainer refusal matrix also exposed that lora_dtype was only assigned after BaseTrainer had loaded weights. LoRATrainer now records its requested factor precision before the base constructor, and MOSS preload validation reads that fallback until the final torch dtype exists. Other architecture behavior is unchanged.

## Acceptance

The new numerical matrix covers single/two-shard DiT artifacts, Native/Parent sources, five ownership scopes (DiT, caption, Qwen, joint, DiT+caption) and AdamW/Adafactor (40 cases). Each verifies the exact owned expansion inventory, FP32 frozen selected bases, unchanged packed complements and original source-file hashes, actual factor updates, six-batch MNT2/GAS3 training and batch-two pending continuation. Model, optimizer and EMA states compare exactly. Cold generation applies the saved adapter to the original INT8 source, compares text/velocity at atol/rtol 1e-5, and checks exact unload/base restoration.

Five public create/edit/params/YAML/runner cases preserve new-run ownership and explicit precision. Seven invalid precision/family configurations refuse through public requests before component loading; six also refuse through direct trainers. The common direct trainer deliberately disables autocast for FP32, so its mixed_precision=true case normalizes to false and completes a real save; this existing normalization remains unchanged. One plain-initializer case proves that an undeclared existing adapter is not silently reinterpreted. Existing materialized-LoRA initializer/decoder lineage, source mismatch/corruption refusals, ReLoRA cumulative updates, execution windows and failure restoration run alongside these 55 cases. Final counts and paths are in the receipt（非公開証跡）.

Frontend source review covers the existing checkbox visibility, ordinary-family help, precision constraints, config restoration, serialization and create/edit error handling. Its transport already includes the explicit option for MOSS LoRA. Contracts, isolated type-check, production build and browser operation are recorded separately. No dependency installation or server lifecycle action is performed.

Final CPU run: **129 passed, zero skipped**, including 55 new and 74 existing cases. Changed-file compilation and actual API/trainer/pipeline imports passed; CUDA remained uninitialized. Frontend: 65 contracts passed, isolated type-check exit 0 with zero diagnostics, production build exit 0; browser not run. OpenAPI/default checks and the deployed caption example passed. Ten deployed Base/SFT ownership preflights passed without loading weights. The option census remains 410 top-level / 450 rows.

Main review found no newer backend/core, backend/api or frontend/src commits after the already ported `2e811ec57` and no dirty source paths; the observed main commit is in the receipt. Automatic review rejected guard preparation while pytest was live; no edit was applied. The job exited successfully before the guard was applied and the complete suite was rerun.

## Retention and remaining work

CPU/build roots are registered before creation. Settings, source/baseline snapshots, logs/XML, inputs/previews and logical tensor/optimizer metadata are protected before owner-authorized synthetic/build cleanup. Exact root/manifest, known fixture ownership, path/link/file identity/size/hash and active-process checks bound deletion; protected paths/hashes are verified afterward. A live inventory refresh raced with the trainer's transient EMA-stash cleanup; final terminal measurements replace that snapshot.

Physical GPU transfer/kernels/memory/speed, official-weight quality/convergence, live browser and unlisted precision/codec/residency/structure products remain pending. The full integration remains active.

Authorized cleanup removed **7,199 files / 7,268,321,134 logical bytes**. All **7,353 protected paths and 7,352 regular-file hashes** matched afterward. Remaining probe roots total 47,427,432 logical bytes. Preserved 4,299 complete tensor headers and 2,753 optimizer metadata records have zero read errors. The candidate scope includes 342 synthetic .moss-resume companions produced by the existing resume_path helper; their headers and source hashes were retained before deletion.
