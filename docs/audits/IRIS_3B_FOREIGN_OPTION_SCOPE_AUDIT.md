# Iris foreign training-option scope audit

2026-10-10, dedicated codex/iris-3b worktree, source baseline2e072dae.

This is a static assessment of33 previously unassessed default keys, not runtime acceptance. A key being serialized into shared YAML does not prove Iris consumes it. We inspected the architecture handler, model loader/objective, adapter ownership and frontend gates; the authoritative Iris handler returns Iris3BLoRAAdapter and full training dispatch selects Iris3BFullParameterAdapter.

| Current owner | Keys | Source / Iris boundary |
|---|---|---|
| backend/core/training/arch/anima.py | `anima_lora_scope`, `train_llm_adapter`, `anima_attn_mlp_lr_factor`, `anima_mod_lr_factor`, `anima_llm_adapter_lr_factor` | Anima handler/scopeとAnimaFullParameterAdapterのattention/mod/llm_adapter groups専用。IrisのQwen layerwise bridgeは別のtrain_adapter/adapter_lr経路。Anima名の値をIrisへ転用しない。Iris fine-grained attention/MLP scopeの同等化を完了と主張しない。 |
| backend/core/training/adapters/lens_adapter.py | `lens_lora_scope`, `lens_img_lr_factor`, `lens_txt_lr_factor` | Lens handlerがscopeをparseし、Lens adapterの独立img/txt branch groupsにfactorを適用。Iris handlerはIris adapterを返しLens group factoryを呼ばない。Irisのdual/single/PiT scopesの拡張は別の実装課題。 |
| backend/core/training/adapters/ideogram4_adapter.py | `ideogram4_lora_scope`, `ideogram4_train_uncond`, `ideogram4_uncond_loss_weight`, `ideogram4_lr_factor` | Ideogram4 handler/adapterと別transformer_uncondのobjective/optimizer groups用。Iris CFGは同一RGB velocity modelのcond/null forwardであり独立uncond modelを持たない。共有cfg_uncond_drop_rateとは別。 |
| backend/core/training/ops/minit2i_ops.py | `minit2i_lora_scope`, `minit2i_te_lora_scope`, `minit2i_lr_factor`, `minit2i_flan_t5_path`, `minit2i_scratch_init_from`, `minit2i_inherit_final_layer` | MiniT2I handler/adapterのscopeとFLAN-T5/load-time scratch/final-layer initialization用。IrisはQwen3-VL/native Iris model loaderを呼ぶ。Iris TE LoRA/scratch parityが実装済みとは扱わない。minit2i_label_drop_rateはshared legacy CFG aliasのためこの分類から除外。 |
| backend/core/training/adapters/krea2_adapter.py | `krea2_lora_scope`, `krea2_lr_factor`, `krea2_discrete_flow_shift` | Krea2 handler/adapterとKrea2 discrete-flow objective用。Irisはcheckpoint cfg.flowとresolution_shiftを使うnative RGB discrete scheduleでありKrea2 parameterを読まない。 |
| backend/core/models/ming_image_01/training_options.py | `ming_image_01_sample_layers`, `ming_conditioner_groups`, `ming_conditioner_lrs` | Ming Design/Layer previewとnative caption/vision conditioner group/rates用。IrisはRGB B3HWでlayer frame axisとMing caption/vision bridgeを持たず、独自y_embedder bridgeのみを選択する。 |
| backend/core/training/ops/sensenova_ops.py | `sensenova_sample_timestep_shift`, `sensenova_sample_img_cfg_scale`, `sensenova_sample_cfg_norm`, `sensenova_sample_kv_cache_streaming` | SenseNova MoT generation/sampleとFM KV streaming用。Iris sample key capabilityからSenseNova controlsは除外され、Iris generate_sampleはnative flow/CFGとIris conditioning cacheを使う。Iris timestep schedule拡張の同等化を済みとはしない。 |
| backend/core/training/ops/qwen_image_21_ops.py | `qwen_debug_latent_view`, `qwen_convrot_training_forward`, `qwen_convrot_backward_cache_blocks`, `qwen_convrot_backward_prefetch_depth` | Qwen latent debugとQwen transformer_variant/ConvRot BF16 backward cache・prefetch用。Iris packed baseは別quantization/training_memory ownershipとdequant-forward契約。Qwen設定を保存できてもIris性能・適用の証拠にはならない。Iris fused-kernel実装/測定は未完了。 |
| backend/core/training/ops/minimax_h3_ops.py | `audio_loss_weight` | MiniMax-H3 joint video/audio lossのaudio branch重み。Iris native architectureにはaudio head/targetがなくRGB velocity lossのみ。音声objectiveの追加は単なるweight配線では実現しない。 |

## Dispatch evidence

- `backend/core/training/arch/{anima,lens,ideogram4,minit2i,krea2}.py` constructs only its architecture's scope kwargs. `arch/iris_3b.py` returns Iris's adapter without those scope kwargs.
- `backend/core/training/full_parameter_trainer.py` selects distinct adapters with architecture flags; `adapters/iris_3b_adapter.py` owns its native y_embedder bridge via train_adapter/adapter_lr.
- `training_config.py` serializes some model-specific fields for compatibility. Ming conditioner settings can even be validated when explicitly supplied on other architectures. That is serialization/validation, not proof of matching Iris modules.
- `ops/iris_3b_ops.py` loads native Iris RGB components and calls its own flow objective and sample implementation. SenseNova controls are excluded by `api/arch_capabilities.py`'s training-sample supported-key table.
- `ops/qwen_image_21_ops.py` checks its Qwen transformer variant and BF16 requirements before ConvRot cache/prefetch setup. Iris packed execution is owned by its own quantization and training-memory modules.
- `frontend/src/components/training/TrainingConfig.tsx` uses architecture metadata for model-specific scope sections, gates Ming conditioner submission, and restricts Qwen/Ming/Anima partition controls. Scope visibility is a static UI finding; owner build/browser acceptance is outstanding.

## Kept open rather than classified by prefix

The qwen_partition_* legacy settings alias shared dit_partition_* settings. The runner checks supports_dit_partition_training, which Iris has not declared; complete-coverage Iris partition support remains an implementation task. The minit2i_label_drop_rate spelling participates in shared CFG-null resolution and needs its own compatibility assessment. Qwen guidance-loss ideas, trainable encoders, generic BlockSkip, schedule selection, online augmentation and remaining shared controls are not resolved by this audit. Iris fine-grained scopes, scratch initialization and fused ConvRot execution are also not claimed implemented by calling foreign keys inapplicable.

No code/default/API changes or CPU/GPU tests are introduced in this audit. Existing numerical receipts are unchanged. The census becomes173 bounded CPU,5 bounded GPU,6 refusal-only,77 foreign-architecture static reviews,122 unassessed and2 notices, total385. All33 reviewed keys retain central defaults and have one concrete existing source path plus a bounded scope statement in the review JSON.
