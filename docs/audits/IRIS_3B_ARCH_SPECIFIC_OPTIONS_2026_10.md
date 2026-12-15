# Iris architecture-specific option review

This is a source-path applicability assessment, not a CPU/GPU acceptance test.
The shared defaults list contains unrelated architecture controls. Storing a field
in YAML or on BaseTrainer does not make its dedicated component execute for Iris.
The registry resolves Iris first and Iris load/train/sample delegate to iris_3b_ops.
This assessment covers the named foreign components, not every side effect of
invalid values in generic parsing. It does not claim all foreign overrides are
rejected by REST, nor remove unfinished portable features from the integration goal.

Sources: `backend/core/training/arch/__init__.py`,
`backend/core/training/arch/iris_3b.py`, `backend/core/training/ops/iris_3b_ops.py`.

| Family | Individually reviewed options | Dedicated source | Iris applicability |
|---|---|---|---|
| Chimera | `chimera_training_stage`, `chimera_flow_version`, `chimera_v2_parameterization`, `chimera_v2_latent_mean`, `chimera_v2_latent_centered_second_moment`, `chimera_v2_calibration`, `chimera_bridge_align_steps`, `chimera_allow_unaligned_scratch`, `chimera_conditioning_cache`, `chimera_prefix_prefetch`, `chimera_prefix_prefetch_device`, `chimera_prefix_prefetch_depth`, `chimera_bridge_lr`, `chimera_context_dropout`, `chimera_clip_hidden_weight`, `chimera_clip_pooled_weight` | `backend/core/training/ops/sensenova_sdxl_chimera_ops.py` | Chimera固有のunderstanding/teacher/conditioning bridgeとsource/target flow座標・校正・prefix prefetch。Irisはnative RGB flowとy_embedderを使い、このChimera component/stageをロードしない。 |
| SenseNova | `sensenova_mot_phase_eviction`, `sensenova_four_phase_eviction`, `sensenova_four_phase_shared_prefix`, `sensenova_four_phase_grad_reduction`, `sensenova_full_finetune_save_format`, `sensenova_mot_pageable_staging`, `sensenova_mot_overlap_transfer`, `sensenova_train_fm_modules`, `sensenova_train_generation_norms`, `sensenova_train_scopes`, `sensenova_gen_patch`, `sensenova_latent_refiner`, `sensenova_refiner_width`, `sensenova_refiner_depth`, `sensenova_refiner_training_mode`, `sensenova_refiner_lr_factor`, `sensenova_refiner_detach_mode`, `sensenova_refiner_detach_steps`, `sensenova_noise_scale_gain`, `sensenova_noise_scale_auto` | `backend/core/training/ops/sensenova_ops.py` | SenseNova固有のMoT understanding/generation half、fm_modules、phase eviction/refiner/patch migration/noise calibration。Irisにはこれらのmodule/phase契約がない。shared BaseTrainerに属性を格納することはIrisで実行される証拠ではない。 |
| YuE2 | `yue2_training_objective`, `yue2_lora_scope`, `yue2_abc_mode`, `yue2_allow_truncated_targets` | `backend/core/training/ops/yue2_ops.py` | YuE2 Phase-A ABC AR plannerのobjective/target/truncationとscope。IrisはRGB velocity回帰とIris Linear target registryを使う。 |
| ACE Music | `ace_music_training_objective`, `ace_music_lora_scope`, `ace_music_plan_caption_type`, `ace_music_train_embeddings` | `backend/core/training/ops/ace_music_ops.py` | ACE Music言語モデルのplan stage LoRA/full finetuneのobjective/scope、plan caption種別、full finetuneのtied embedding学習。IrisはRGB velocity回帰とIris Linear target registryを使う。 |
| SDXL TE | `sdxl_te_type`, `sdxl_te_hidden_layer`, `sdxl_te_max_len`, `sdxl_te_train_encoder` | `backend/core/training/ops/sd_sdxl_ops.py` | SDXL CLIP/custom TE bridge用の型・hidden layer・sequence length・encoder更新。Irisは別取得Qwen3-VLのnative hidden-layer conditioningを使う。 |

This adds 48 individual source-path evaluations. SenseNova sample controls,
generic partition/ConvRot aliases, crop losses, TREAD, bridge tuning, TE training
and shared memory controls are deliberately not inferred from name prefixes.
Those require their own feasibility or behavioral work.
