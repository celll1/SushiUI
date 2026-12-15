# Training system census

この表は実際の registry・能力宣言・ソース所有者から生成します。
許可宣言は動作・数値一致・公式重みでの GPU 検証の証明ではありません。
モデル固有の構造、optimizer、dtype、目的関数などの実行時制約は別途適用されます。
未記載 feature は UI 能力表では許可扱いです。default の静的参照はコメントや他モデルも含み、消費の証明には使えません。

- 学習 handler: 19 / 中央 training defaults: 464
- 能力 feature group: 25 / group に含まれない defaults: 397
- 全 defaults・method 別拒否理由・必須値・advisory・hook の出典・静的候補・source SHA は [JSON](../reference/validation/TRAINING_SYSTEM_CENSUS.json) を参照。
- 更新: repo venv Python で `tools/audit_training_system.py --write`、照合は `--check`。

## Training methods and conditioning

○ は method の拒否宣言なし、× は明示拒否です。全組合せの動作承認ではありません。

| Architecture | LoRA | ReLoRA | Full | Control | CFG null stage | Hook source |
|---|---|---|---|---|---|---|
| ace_music | ○ | × | ○ | × | none | [handler](../../backend/core/training/arch/ace_music.py) |
| acestep | ○ | ○ | ○ | × | none | [handler](../../backend/core/training/arch/acestep.py) |
| anima | ○ | ○ | ○ | × | caption | [handler](../../backend/core/training/arch/anima.py) |
| flux2 | ○ | ○ | ○ | × | caption | [handler](../../backend/core/training/arch/flux2.py) |
| ideogram4 | ○ | × | ○ | × | none | [handler](../../backend/core/training/arch/ideogram4.py) |
| iris_3b | ○ | ○ | ○ | ○ | caption | [handler](../../backend/core/training/arch/iris_3b.py) |
| krea2 | ○ | ○ | ○ | × | caption | [handler](../../backend/core/training/arch/krea2.py) |
| lens | ○ | ○ | ○ | × | collated | [handler](../../backend/core/training/arch/lens.py) |
| ltx2 | ○ | ○ | ○ | × | caption | [handler](../../backend/core/training/arch/ltx2.py) |
| ming_image_01 | ○ | × | ○ | × | collated | [handler](../../backend/core/training/arch/ming_image_01.py) |
| minimax_h3 | ○ | × | ○ | × | none | [handler](../../backend/core/training/arch/minimax_h3.py) |
| minit2i | ○ | ○ | ○ | × | collated | [handler](../../backend/core/training/arch/minit2i.py) |
| moss_image | ○ | ○ | ○ | ○ | caption | [handler](../../backend/core/training/arch/moss_image.py) |
| qwen_image_21 | ○ | × | ○ | × | caption | [handler](../../backend/core/training/arch/qwen_image_21.py) |
| sd15 | ○ | ○ | ○ | ○ | caption | [handler](../../backend/core/training/arch/sd15.py) |
| sdxl | ○ | ○ | ○ | ○ | caption | [handler](../../backend/core/training/arch/sdxl.py) |
| sensenova | ○ | × | ○ | × | encode | [handler](../../backend/core/training/arch/sensenova.py) |
| yue2 | ○ | × | ○ | × | none | [handler](../../backend/core/training/arch/yue2.py) |
| zimage | ○ | ○ | ○ | × | caption | [handler](../../backend/core/training/arch/zimage.py) |

## Feature declarations

各セルは L/R/F/C（LoRA/ReLoRA/Full/Control）。○ は feature の拒否宣言なし、× は拒否、— は method 自体を拒否。
refiner/partition/TE/swap 等の構造・checkpoint・optimizer 制約は JSON の必須値/advisory と実行時 guard も参照。

| Feature | ace_music | acestep | anima | flux2 | ideogram4 | iris_3b | krea2 |
|---|---|---|---|---|---|---|---|
| block_swap | ×—×— | ○○○— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| cfg_uncond_drop | ×—×— | ×××— | ○○○— | ○○○— | ×—×— | ○○○○ | ○○○— |
| concept_batch_order | ×—×— | ×××— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| dit_blockskip | ×—×— | ×××— | ○×○— | ×××— | ×—×— | ○○○○ | ×××— |
| folded_blockskip | ×—×— | ×××— | ○×○— | ×××— | ×—×— | ○×○○ | ×××— |
| fused_optimizer_groups | ×—×— | ○○○— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| guidance_loss | ×—×— | ×××— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| hf_checkpoint_upload | ○—○— | ○○○— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| latent_refiner | ×—×— | ×××— | ××○— | ×××— | ×—×— | ×××× | ×××— |
| lr_layer_decay | ○—○— | ○○○— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| reference_images | ×—×— | ×××— | ×××— | ○○○— | ×—×— | ○○○○ | ×××— |
| repa | ×—×— | ×××— | ○○○— | ×××— | ○—○— | ○○○○ | ○○○— |
| sensenova_latent_refiner | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_mot_eviction | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_mot_overlap_transfer | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_mot_pageable_staging | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_sample_kv_streaming | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_train_fm_modules | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| sensenova_train_generation_norms | ×—×— | ×××— | ×××— | ×××— | ×—×— | ×××× | ×××— |
| stochastic_depth | ×—×— | ×××— | ○○○— | ×××— | ×—×— | ○○○○ | ×××— |
| text_encoder_training | ×—×— | ×××— | ×××— | ○○○— | ×—×— | ○○○○ | ×××— |
| token_routing | ×—×— | ×××— | ○○○— | ×××— | ×—×— | ○○○○ | ×××— |
| training_samples | ×—×— | ×××— | ○○○— | ○○○— | ○—○— | ○○○○ | ○○○— |
| vae | ×—×— | ○○○— | ○○○— | ○○○— | ○—○— | ×××× | ○○○— |
| vae_swap | ×—×— | ××○— | ××○— | ××○— | ×—○— | ×××× | ××○— |

| Feature | lens | ltx2 | ming_image_01 | minimax_h3 | minit2i | moss_image | qwen_image_21 |
|---|---|---|---|---|---|---|---|
| block_swap | ○○○— | ○○○— | ○—○— | ○—○— | ○○○— | ○○○○ | ○—○— |
| cfg_uncond_drop | ○○○— | ○○○— | ○—○— | ×—×— | ○○○— | ○○○○ | ○—○— |
| concept_batch_order | ○○○— | ×××— | ○—○— | ×—×— | ○○○— | ○○○○ | ○—○— |
| dit_blockskip | ×××— | ○×○— | ×—×— | ×—×— | ×××— | ○○○○ | ×—×— |
| folded_blockskip | ×××— | ○×○— | ×—×— | ×—×— | ×××— | ○○○○ | ×—×— |
| fused_optimizer_groups | ○○○— | ○○○— | ○—○— | ○—○— | ○○○— | ○○○○ | ○—○— |
| guidance_loss | ○○○— | ○○○— | ○—○— | ×—×— | ○○○— | ○○○○ | ○—○— |
| hf_checkpoint_upload | ○○○— | ○○○— | ○—○— | ○—○— | ○○○— | ○○○○ | ○—○— |
| latent_refiner | ×××— | ×××— | ×—×— | ×—×— | ×××— | ○○○○ | ×—×— |
| lr_layer_decay | ○○○— | ○○○— | ○—○— | ○—○— | ○○○— | ○○○○ | ○—○— |
| reference_images | ×××— | ×××— | ○—○— | ×—×— | ×××— | ○○○○ | ×—×— |
| repa | ○○○— | ×××— | ×—×— | ×—×— | ○○○— | ○○○○ | ×—×— |
| sensenova_latent_refiner | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_mot_eviction | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_mot_overlap_transfer | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_mot_pageable_staging | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_sample_kv_streaming | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_train_fm_modules | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| sensenova_train_generation_norms | ×××— | ×××— | ×—×— | ×—×— | ×××— | ×××× | ×—×— |
| stochastic_depth | ×××— | ×××— | ×—×— | ×—×— | ×××— | ○○○○ | ×—×— |
| text_encoder_training | ×××— | ×××— | ○—○— | ×—×— | ○○○— | ○○○○ | ×—○— |
| token_routing | ×××— | ○○○— | ×—×— | ×—×— | ×××— | ○○○○ | ×—×— |
| training_samples | ○○○— | ○○○— | ○—○— | ×—×— | ○○○— | ○○○○ | ○—○— |
| vae | ○○○— | ○○○— | ○—○— | ○—○— | ○○○— | ○○○○ | ○—○— |
| vae_swap | ××○— | ××○— | ×—○— | ×—○— | ××○— | ××○× | ×—○— |

| Feature | sd15 | sdxl | sensenova | yue2 | zimage |
|---|---|---|---|---|---|
| block_swap | ×××× | ×××× | ○—○— | ×—×— | ○○○— |
| cfg_uncond_drop | ○○○○ | ○○○○ | ○—○— | ×—×— | ○○○— |
| concept_batch_order | ○○○○ | ○○○○ | ○—○— | ×—×— | ○○○— |
| dit_blockskip | ×××× | ×××× | ×—×— | ×—×— | ×××— |
| folded_blockskip | ×××× | ×××× | ×—×— | ×—×— | ×××— |
| fused_optimizer_groups | ×××× | ×××× | ○—×— | ×—×— | ○○○— |
| guidance_loss | ○○○○ | ○○○○ | ○—○— | ×—×— | ○○○— |
| hf_checkpoint_upload | ○○○○ | ○○○○ | ○—○— | ○—○— | ○○○— |
| latent_refiner | ×××× | ×××× | ×—×— | ×—×— | ×××— |
| lr_layer_decay | ×××× | ×××× | ○—○— | ○—○— | ○○○— |
| reference_images | ○○○○ | ○○○○ | ○—○— | ×—×— | ×××— |
| repa | ○○○○ | ○○○○ | ○—○— | ×—×— | ×××— |
| sensenova_latent_refiner | ×××× | ×××× | ○—○— | ×—×— | ×××— |
| sensenova_mot_eviction | ×××× | ×××× | ○—○— | ×—×— | ×××— |
| sensenova_mot_overlap_transfer | ×××× | ×××× | ○—○— | ×—×— | ×××— |
| sensenova_mot_pageable_staging | ×××× | ×××× | ○—○— | ×—×— | ×××— |
| sensenova_sample_kv_streaming | ×××× | ×××× | ○—○— | ×—×— | ×××— |
| sensenova_train_fm_modules | ×××× | ×××× | ×—○— | ×—×— | ×××— |
| sensenova_train_generation_norms | ×××× | ×××× | ×—○— | ×—×— | ×××— |
| stochastic_depth | ×××× | ×××× | ×—×— | ×—×— | ×××— |
| text_encoder_training | ○○○○ | ○○○○ | ○—○— | ×—×— | ××○— |
| token_routing | ×××× | ×××× | ×—×— | ×—×— | ×××— |
| training_samples | ○○○○ | ○○○○ | ○—○— | ×—×— | ○○○— |
| vae | ○○○○ | ○○○○ | ×—×— | ×—×— | ○○○— |
| vae_swap | ××○× | ××○× | ×—○— | ×—×— | ××○— |

## Standalone trainers

中央 defaults 数は設定面の棚卸しで、全値の動作検証件数ではありません。

| Surface | Defaults | Owner |
|---|---|---|
| vae_decoder | 47 | [trainer](../../backend/core/training/vae/vae_trainer.py) |
| tagger | 128 | [trainer](../../backend/core/tagger/tagger_trainer.py) |
| style | 62 | [trainer](../../backend/core/style_encoder/style_trainer.py) |
| captioner | 31 | [trainer](../../backend/core/captioner/trainer.py) |

## Shared and native ownership

| Boundary | Owner and reason |
|---|---|
| API/defaults/admission | param_defaults, arch_capabilities, training_config, train_runner: shared transport/policy; native per-run guards retain structure/precision constraints. |
| YuE2 ABC | Native train_abc_ar_loop: masked causal-LM tokens, no diffusion timesteps/latents; LoRA and dense-BF16 planner Full use its own loop. |
| ACE Music plan | Native train_plan_loop: masked causal-LM plan tokens on the LM alone; plan-stage LoRA and full finetune (LM overlay checkpoint); shares ops/token_lm_loop.py with YuE2. |
| Lifecycle | BaseTrainer: data/bucket/cache, MNT/GAS, shared loss helpers, optimizer scheduling, OOM/save/resume/sample/metrics; native hooks provide tensor/objective semantics. |
| Parameters/artifacts | Training adapters: method × architecture ownership; architecture-neutral adapter algebra/capability lives in core/adapters. |
| Geometry/conditioning/objective | ArchHandler + native ops: image/video/audio, RGB/latent/token, text encoder and timestep conventions differ; do not flatten these contracts. |
| VAE training | Standalone VaeTrainer: train decoder/optional encoder, cannot inherit a diffusion encoder path that intentionally uses no_grad. |
| Tagger/style/captioner | Standalone trainers: classification/embedding/text objectives, different data and checkpoint contracts; share lifecycle helpers where semantics match. |

Full lifecycle findings, CPU measurements and GPU queue are recorded in the linked audit; this generated census is a drift detector, not a substitute for semantic review.
