"""Rebuild the MOSS training-default census without loading a model or CUDA."""
import argparse
import ast
import json
from pathlib import Path
import runpy
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
FOREIGN=('anima_','lens_','ideogram4_','minit2i_','krea2_','yue2_','sensenova_','sdxl_','chimera_','ming_')
BLOCKED=('blocks_to_swap','block_swap_','use_pinned_memory','num_optimizer_groups','repa_','tread_',
    'blockskip_','block_skip_','dit_partition_','qwen_partition_','qwen_convrot_','qwen_full_kv_',
    'qwen_cfg_null_','debug_latents','qwen_debug_','convergence_diagnostics_',
    'latent_refiner','fp8_base_dtype','torch_compile',
    'train_image_encoder','train_vision_encoder','image_encoder_lr','vision_encoder','use_reference_images','gradient_routing_ve',
    'concept_batch_order','training_export_format')
VERIFIED={'dit_gradient_checkpointing_blocks','moss_image_max_sequence_length','train_unet','train_adapter','adapter_lr','unet_lr',
    'reconstruction_loss_weight','gradient_checkpointing','weight_dtype','training_dtype','mixed_precision',
    'lora_rank','lora_alpha','lora_dtype','adapter_algorithm','weight_decompose','adapter_config',
    'noise_process','prediction_target','attention_backend','latent_encoding_mode','text_encoding_mode',
    'save_every','max_optimizer_saves_to_keep','max_step_saves_to_keep','resume_from_checkpoint',
    'gradient_accumulation_steps','multi_noise_timesteps','multi_noise_mode','trajectory_blend_alpha',
    'cfg_uncond_drop_rate','cfg_uncond_drop_per_mnt','dit_rewiring_mode','dit_rewiring_spec',
    'full_finetune_dequantize_int8_base','sample_steps','sample_cfg_scale','sample_seed','sample_width','sample_height',
    'sample_every','sample_prompts','seed','batch_size'}


def classify(key):
    if key.startswith(('dit_partition_global_','qwen_partition_global_')):
        return 'conditional_partition_global_full','Native Full partition training only: full noisy packed-canvas keys/values and local queries produce a zero-initialized low-rank residual before image/caption joint attention. Summary masters remain FP32 through BF16 training and single/sharded Full save/load; dense and tiled generation restore the branch. Arithmetic/all-parameter gradient oracles, Full continuation, public API/YAML and ConvRot inference export are CPU verified. Enabled flags/dimensions must match saved bases. LoRA/ReLoRA/Control payload ownership/restoration is still pending and refused; U-Net/codec/refiner/depth-transform/Block Swap and GPU quality/performance remain unaccepted.'
    if key=='qwen_full_kv_query_chunk_tokens':
        return 'conditional_attention','MOSS caption-bridge and joint attention split query rows after Q/K norms and RoPE while retaining all K/V in the current stream. Query-dependent masks are sliced; NAG guides only after output stitching. Floating/BF16 Q/K/V and model-gradient dense oracles, native/U-Net contexts, packed sources, partition/REPA, Control, Full Qwen, refiner/codec and strict continuation are CPU verified. Zero retains dense dispatch and old recipes; optimized GPU kernels, memory/speed and remaining combinations unaccepted.'
    if key=='qwen_cfg_null_sigma_schedule':
        return 'conditional_cfg_null','Shared one-draw sigma schedule: guided p(sigma), ordinary null (1-p)*q, ordinary positive (1-p)*(1-q). Active stochastic guidance and positive null rate required; MNT>1 requires per-MNT labels. Frozen/live Qwen, native partitions, LoRA/Full/ReLoRA/paired Control, API/YAML and recipe-bound continuation verified on CPU; official-weight GPU acceptance and remaining cross-products pending.'
    if key in {'cfg_uncond_drop_rate','cfg_uncond_drop_per_mnt'}:
        return 'conditional_cfg_null','Inference-aligned empty-caption Qwen features; optional independent CPU Bernoulli labels per MNT transform. Frozen positive features remain available across all text modes; true empty features/masks replace selected rows. Live Qwen re-encodes selected captions per transform. MOSS LoRA/Full/ReLoRA/paired and outpaint Control, BF16, packed bases/TE and inherited U-Net verified on CPU with independent encoding and gradient oracles, strict continuation and API/YAML. External frozen Qwen caches bind actual weights/config/tokenizer/length/precision; legacy tensor hashes remain unchanged without whole-buffer byte copies. Other caption-stage architectures retain their existing per-MNT boundary; official GPU/quality and remaining combinations pending.'
    if key.startswith('concept_batch_order'):
        return 'conditional_concept_order','Shared deterministic Character/Artist focus/background/replay plans and fixed/uniform sample exposure multipliers; per-exposure caption RNG and live conditioning, source-preserving data views, per-image losses and exposure counters. MOSS LoRA/Full/ReLoRA/native paired/outpaint Control, BF16, live Qwen, equipped U-Net and packed bases exercised on CPU; ordinary/MNT2/GAS3, post-merge and epoch-crossing continuation compare actual clean/noise/time/text/condition tensors and weights. Multiplied exposures require per-exposure text encoding; plain ordering permits frozen disk text caches. Priority/online injection/resolution curriculum and non-image data refused. Completed-exposure checkpoints persist outer RNG scope; official-weight GPU and remaining cross-products pending.'
    if key=='training_export_format':
        return 'conditional_training_export','Full-only CPU inference export after normal completion or manual stopped/completed-run API; source checkpoint/optimizer state retained. Eligible DiT/caption Linears become ConvRot; packed frozen layers, bundled Qwen/VAE, U-Net/provenance/codec metadata and component locators preserved. Single/sharded input/output, strict marker/shape/completeness checks and atomic replacement rollback verified. Refiner exports use declared decoded-weight inference; packed refiner training still requires explicit Full materialization. Official-size throughput/quality and owner UI acceptance remain pending.'
    if key in {'use_ema','ema_decay','ema_update_every','ema_device'}:
        return 'conditional_ema','Shared optimizer-owned FP32 EMA includes MOSS Full Qwen language parameters and optional DiT/caption; frozen vision excluded. Independent averaging oracle, update-every 1/2/3, CPU shadow, FP32/BF16 export, sharded reload/generation, live preview isolation, writer-failure rollback and ordinary/MNT2/GAS4 continuation verified on CPU. Resume restores applied-optimizer-step cadence for all architectures. Native floating and frozen packed backbones accepted on CPU; packed Full TE/EMA retains decoded-weight execution across preview/export/generation, including FP32/BF16 and MNT2/GAS4 continuation. GPU shadow/memory and other-method/kernel/optimizer combinations remain unaccepted; missing or incompatible state follows the existing reset/refiner-refusal policy.'
    if key=='full_finetune_dequantize_int8_base':
        return 'conditional_materialization','Ownership-aware MOSS Full DiT/caption materialization and ReLoRA FP32 materialization. Single/sharded header checks ignore unrelated frozen packed targets. Caption-only, DiT-only with frozen caption and folded middle Full scopes retain unowned ConvRot storage plus a strict decoded-execution declaration; FP32/BF16, pending-gradient continuation, EMA, sharded reload, inherited U-Net, original-state preservation and separate ConvRot export verified on CPU. New VAE/parent/refiner bootstrap retains its existing early materialization requirements. Public caption-only LoRA/Full/ReLoRA passes real ASGI/YAML and runner scope validation. ReLoRA saves source/target and decoded-execution scope, restores original-source cumulative generation with active/zero/window semantics and strict continuation. CPU integration verified; memory rises, quantization loss remains and official GPU/quality acceptance is pending.'
    if key in {'train_text_encoder','text_encoder_lr'}:
        return 'conditional_text_encoder','LoRA method: Qwen language Linear adapters, TE-only or joint DiT/caption training; native Control can also own Qwen adapters in the same artifact; independent text_encoder_lr and live encoding. Floating LoRA/LoHa/LoKr/DoRA and packed additive variants, BF16 checkpointing, ordinary/MNT2/GAS4 continuation, fresh stop-gradient null teacher and reversible generation verified on CPU. Frozen base/tokenizer/scope/precision are bound at resume; vision/embeddings/norms remain frozen. Generation step windows pre-encode unique TE states on CPU storage before DiT residency and switch positive/negative/NAG features at shared rounded inclusive boundaries; cache banks invalidate on state changes. Control saves/loads its text branch atomically with its residuals, uses independent TE LR and global automatic generation application with explicit LoRA override. Fresh Control warmstarts with train_text_encoder=false inherit and re-export embedded text adapters frozen, without TE optimizer ownership. All four text modes use conditioner/payload-bound cache keys; standalone resumes no longer require the initializer artifact. Exact continuation retains ownership and settings. Ordinary ReLoRA owns floating FP32 Qwen targets TE-only or jointly, GAS1/mixed precision off; cumulative original-base generation and exact merged-base companion continuation verified on CPU. TE-only may retain an unowned packed/equipped body; owned packed text targets require explicit materialization and retain a decoded-base execution recipe for original-source generation. ReLoRA settings survive public API editing. Full TE owns the Qwen language model including embeddings/norms, frozen vision, independent LR, explicit owned-ConvRot materialization, bundled/sharded Qwen export and tokenizer/ownership-bound continuation. TE-only can retain an unowned packed DiT, with a checkpoint-bound decoded-weight execution declaration shared by training/preview/generation and FP32 scales preserved across dtype moves; FP32/BF16 live/EMA parity and ordinary/MNT2/GAS4 continuation verified on CPU. Frozen Full warmstarts retain/re-export Qwen; all four text modes and frozen LoRA/ReLoRA/Control use payload/tokenizer/length/precision-bound caches; original Qwen weights are unnecessary on reload. CPU integration verified; GPU and owner UI acceptance pending.'
    if key in {'text_encoder_1_lr','text_encoder_2_lr'}:
        return 'not_applicable','MOSS has one Qwen conditioner; use text_encoder_lr rather than CLIP-specific per-encoder rates.'
    if key.startswith('latent_refiner'):
        return 'conditional_local_refiner','Resident floating Full FT with bundle_vae=true; native and leak-free target-native paired codecs, residual/gated/parent/learned-hybrid restored grids. Attach/inherit/off/detach, all update modes, separate LR, boundary width migration, parked optimizer/EMA and ordinary/MNT2/GAS4 continuation; strict codec/topology binding, public create/edit/YAML, RGB/PNG previews and restored-checkpoint generation verified on CPU. Packed source requires explicit materialization. Pixel REPA supports joint/base_only (refiner_only refused), with live shared-batch pixel transport and actual projector updates across all four MOSS methods. NAG generation/previews preserve actual positive-branch restored features. Full Qwen ownership remains live in joint/refiner_only/base_only; refiner-only retains checkpointed conditioning gradients through frozen DiT, and parked model recipes exclude the independent TE group. Quantized inference exports retain FP32 refiner weights with recorded decoded-weight DiT execution; packed training still requires explicit Full materialization. Legacy source-grid views, block swap, routing/dropout and reuse caches remain refused; GPU/quality and owner UI acceptance pending.'
    if key.startswith('blockskip_'):
        return 'conditional_blockskip','Native resident LoRA/Full plus FP32 ReLoRA: detached teacher boundary states retain the complete image/text joint stream, middle blocks run with gradients, and selected non-block components use identity transport through frozen spans. Skipped joint blocks have no LoRA/ReLoRA targets or Full optimizer parameters; ReLoRA materializes/merges only the middle and selected caption/Qwen targets, with exact original-base cumulative export and pending-gradient continuation. FP32/BF16 checkpointed forward/approximate-gradient oracles, packed LoRA, REPA-middle tap, previews and ordinary/MNT2/GAS4 continuation verified on CPU. ReLoRA floating/explicitly materialized packed sources, DiT/caption/Qwen/joint ownership, GAS/MNT and step/epoch cycles, live-factor gradient oracles, zero/one-sided spans and full-network PNG previews are CPU verified. Control/U-Net/Block Swap/TREAD/stochastic-depth combinations remain refused. GPU memory, speed and quality gains unverified.'
    if key=='sample_image_format':
        return 'conditional_sample_format','Shared still-image publication: legacy WebP quality80 or lossless PNG, format-aware step0/scheduled/on-demand names, metadata, public/YAML/edit/live transport and strict enum. Actual tiny MOSS LoRA/Full/ReLoRA/Control PNG pixel equality and ordinary continuation verified on CPU. Video/audio formats unchanged; official-weight and owner UI acceptance remain separate.'
    if key.startswith('tread_') or key in {'block_skip_rate','block_skip_protect_start','block_skip_protect_end'}:
        return 'conditional_training_depth','Native resident LoRA/Full/ReLoRA: image-only TREAD gather/scatter retains all text rows and their true rotary coordinates; stochastic-depth mask is batch-shared and excludes routed/protected blocks, with inverted residual scaling. Ordinary/MNT2/GAS4 and post-merge ReLoRA continuation, packed LoRA gradients, FP32/BF16 checkpointed gradient oracles, API/YAML/UI transport and full-network previews verified on CPU. Runtime recipes refuse setting changes. U-Net, Control and Block Swap remain refused; GPU and quality/speed acceptance pending.'
    if key in {'debug_latents','debug_latents_every','qwen_debug_latent_view','convergence_diagnostics_enable','convergence_diagnostics_interval'}:
        return 'conditional_diagnostics','Five existing controls. Detached first-item packed snapshots and deferred FP32 codec previews; paired clean/noisy/text/Control state drives conditional Euler diagnostics, never unrelated preview references. Six metrics, three images and provenance receipts; interval crossings run at completed MNT batch boundaries independently of previews, depth uses sample_steps. RNG, modes, residency and mutable optimizer/gradients restored. CPU/CUDA oracles, failure/cancel checks, inherited codecs and eight mutable method/topology continuations; official packed SFT 512px two updates. Diagnostic timing/targets are explicit; no convergence or quality guarantee.'
    if key=='regularization_type' or key.startswith(('snr_regularization_','snr_timestep_','snr_penalty_','energy_')):
        return 'conditional_regularization','Eight existing controls; none/SNR/Energy/both. Shared latent moment/norm penalties on recovered x0, outer2x2 unpack before channel variance, native sigma adaptive weighting. No decode. Strict active-option validation, SSOT defaults, direct trainer/runner/API/YAML and synchronized UI toggles. CPU/CUDA objective/gradient and native/parent/swapped continuation; eight mutable Full/LoRA/ReLoRA/Control paths. Zero-energy subgradient is finite; official packed SFT 512px two LoRA updates preserve frozen DiT/VAE hashes. Quality/convergence unaccepted.'
    if key.startswith('crop_decode_loss_'):
        return 'conditional_crop_decode','All six existing controls: MSE/L1/LPIPS/YCbCr-DC, raw codec-cell crop/halo, open ordered SNR bounds; unpack native outer2x2 before target normalization. Frozen FP32 decoder with model gradients; LoRA/Full/ReLoRA/native Control and inherited parent/hybrid/swapped codecs. Independent CPU/CUDA objective and gradient oracles, API/YAML, strict continuation and eight mutable CUDA paths; official packed SFT 512px two LoRA updates. Decoder may remain device-resident; quality/convergence and diagnostics are separate.'
    if key in {'adapter_algorithm','adapter_config','weight_decompose'}:
        return 'conditional_adapter','LoRA/LoHa/LoKr use the shared builder/codec on floating and frozen ConvRot bases; DoRA requires floating owned targets; packed DiT ownership is refused before component loading and packed Qwen ownership at TE installation. Saved magnitudes/factors, shared resume, inference and mutable swap are verified. LoKr factor/decompose_both have strict integer/boolean validation. Scalar training, DoHa/DoKr and nonordinary ReLoRA/Full are refused. Native Control permits extended algorithms only for its optional TE branch; its residual module keeps its native algebra.'
    if key=='block_swap_h2d_only':return 'pending_or_refused','MOSS mutable transfers require CPU writeback for updated block/adapters; frozen-base-only H2D streaming is not wired. Enablement is refused.'
    if key in {'blocks_to_swap','use_pinned_memory','block_swap_ring_size'}:
        return 'conditional_block_swap','CUDA mutable joint-block transfers; checkpointing, fused-backward optimizer and GAS1 required. Native, parent, plain residual and learned hybrid grids; Full/LoRA/Control and native/parent FP32 ReLoRA. Hybrid corrections stay resident with GPU/CPU saved skips. Swapped tails always checkpoint. Pinned/ring1/2, packed LoRA, previews and continuation tested on tiny CUDA. H2D-only, EMA, gated teacher replay, compressed-skip replay and optimizer groups refused; official-weight throughput pending.'
    if key.startswith(('guidance_loss_','qwen_guidance_loss_')):
        return 'connected','Shared guidance objective; canonical/legacy aliases resolve together; selected-row teacher, ramp and RMS cap.'
    if key=='attention_backend':return 'conditional_attention','Common dense conduit: native/Flash/TQ backward; Sage training and structural SLA refused. Actual CUDA FP16/BF16 native/gated/parent checkpoint off/on tested; quantized output/gradient differences are measured, not quality acceptance.'
    if key in VERIFIED:
        return 'verified_path','Native/shared path exercised; method/dtype combinations remain bounded by the acceptance audit.'
    if key.startswith(('controlnet_','lllite_','condition_','conditioning_mode','outpaint_')):
        if key in {'controlnet_type','controlnet_pretrained_path','lllite_rank','lllite_conditioning_channels'}:
            return 'conditional_control','Native image-token Control artifact only; prepared paired RGB, aligned resize, no disk latent cache. Equipped residual U-Net topology is inherited and bound in artifacts; parent-token Control also inherits its equipped frozen IO. Shared dataset/resume/preview and official packed GPU updates exercised.'
        if key=='controlnet_init_from_unet':return 'not_applicable','Native lightweight Control uses zero-initialized residuals; this SD Standard-ControlNet copy switch has no native source layers.'
        if key in {'condition_preprocessors','condition_cache_mode'}:
            return 'conditional_control_preprocessing','CPU condition generation for unpaired items, registered preprocessors, deterministic seed/item/epoch selection with isolated RNG; paired references take precedence. On-the-fly or per-epoch pre-generated content/version/size-bound atomic PNG cache, metadata/pixel digest verification and cancellation. Native/parent Control continuation and previews verified on CPU; learned detector weight/quality cross-products and GPU student acceptance remain pending.'
        if key=='conditioning_mode':
            return 'conditional_control','Paired/CPU-generated RGB or self-supervised outpaint crop-RGB/known-mask (optional mask ablation); native Control artifact semantics are strict and distinct.'
        return 'conditional_outpaint','Self-supervised deterministic crop/anchor/feather, raw-codec area-coverage weighting, seam rings/continuity and optional normalization; weighted flow guidance/reconstruction, native/residual/parent training, MNT2/GAS4 continuation, PNG/manual previews and HTTP/YAML round trips verified on CPU. Automatic crop-mask and RGB edge-extrapolation generation, feather/corner confidence gates and raw-codec packed corner pin relaxation are CPU-verified. GPU/official-weight quality and full dtype/block-swap cross-products remain pending.'
    if key.startswith(('relora_','restart_warmup','optimizer_reset_strategy','optimizer_pruning_ratio')):
        return 'conditional_relora','FP32 LoRA with floating owned targets and no mixed precision. GAS accumulation merges at the first successful optimizer update after an interval is due; multiple due step intervals coalesce. Epoch cycles likewise wait for the first successful update at or after the due epoch, coalescing crossed intervals. Pending gradients survive exact continuation; state and runtime recipes bind boundary policy, GAS and merge settings. DiT ownership supports native and equipped residual/gated/parent/hybrid bases without topology edits. Body-owned gate/hybrid full payloads retain continuous weights and optimizer slots while only Linear branches merge/reset; FP32 payloads, exact companion-bound restoration, corruption refusals and original-source generation are CPU verified. Structural generation requires strength one and no step modulation; these resident paths do not enable structural Block Swap. Ungated residual body updates, independent dense gradient oracles, packed/floating original-source generation, premerge/postmerge source-bound continuation and public API/YAML are CPU verified. Qwen TE-only/joint ownership is CPU verified; Caption-only or caption+Qwen scopes can retain frozen packed/residual/gated/parent/hybrid bodies without gate/full-module merge payloads. Their caption and optional Qwen Linear factors merge cumulatively; structure/base/conditioner-bound continuation, generation strength/windows and reversible source restoration are CPU verified. Pure-parent legacy continuation remains unchanged. Owned packed TE/DiT targets require full_finetune_dequantize_int8_base=true. Only owned targets expand; packed downstream frozen layers use the recorded decoded-weight execution contract while the adapter contributes. Weight/training/LoRA dtype FP32 and no mixed precision are required; block swap retains GAS1. Cumulative original-base inference export; post-merge continuation needs matching base/tokenizer/scope/recipe, exact merged-base companion and optimizer/state files. All five settings survive public params/edit.'
    if key in {'sample_sampler','sample_schedule_type'}:
        return 'conditional_sampling','Native Euler/uniform preserved; Euler a, Heun, DPM++ 2M/SDE and UniPC plus native-snapped Karras/exponential. Preview sgm_uniform aliases native uniform. Per-image grids/counts are saved; RNG is isolated. Other algorithms remain pending.'
    if key in {'sample_'+name for name in ('cfg_schedule_type','cfg_schedule_min','cfg_schedule_max','cfg_schedule_power','cfg_rescale_snr_alpha','dynamic_threshold_percentile','dynamic_threshold_mimic_scale')}:
        return 'conditional_guidance','Actual native sigma CFG curves, per-image conditional-delta/null SNR adaptation and final FP32 velocity quantile clipping after CFG/SLG; all six flow samplers, previews and edited partial starts. NAG is covered separately.'
    if key in {'sample_'+name for name in ('nag_enable','nag_scale','nag_tau','nag_alpha','nag_sigma_end','nag_negative_prompt')}:
        return 'conditional_nag','Joint image-attention NAG on positive and SLG branches; CFG null unchanged. True-length caption refinement/RoPE and masked padding; native/packed/parent/hybrid execution. Noise/signal sigma cutoff maps to native flow. CPU/CUDA native/packed/parent/hybrid and streaming with LoRA/Control, mutable Full previews/continuation and API/YAML wiring verified. Official-weight quality remains bounded.'
    if key.startswith('sample_'):
        return 'pending_sample_option','Other preview controls are not connected; default/inactive values may be retained.'
    if key=='vae_dtype':return 'fixed_native','Upstream FLUX.2 VAE is loaded/executed in FP32; requested generic VAE dtype is not applied.'
    if key=='bundle_vae':
        return 'method_dependent','Full native and swapped codecs support embedded payloads or external locators. Native FLUX.2 bundles preserve FP32/BN identity and restore single/sharded artifacts without the original VAE directory; TE remains external. LoRA/ReLoRA/Control do not embed codecs.'
    if key.startswith('vae_swap_'):
        return 'conditional_vae_swap','Paired Full swap from an unequipped native base; packed Full requires materialization opt-in. Calibration, preserve-N/D parent IO, bundled/locator codec export, strict reload and continuation exercised at scale2/16. Legacy zero refused. Full calibration-control cross-product and official-weight quality remain unaccepted.'
    if key=='output_dtype':return 'method_dependent','Full export honors output dtype; ordinary LoRA exports its master factor dtype.'
    if key=='min_snr_gamma':return 'not_applicable','Flow-velocity loss does not consume Min-SNR gamma; shared trainer reports this.'
    if key=='train_llm_adapter' or key.startswith(FOREIGN):return 'other_architecture','Foreign architecture control; not a MOSS capability.'
    if key=='repa_latent_stem_path':return 'not_applicable','Existing distilled latent stems are SDXL-codec-bound. MOSS requires pixel teacher targets; a matching MOSS stem would need separate distillation and acceptance.'
    if key.startswith('repa_'):return 'conditional_repa','Frozen fixed-square tagger/SigLIP2 pixel teacher and FP32 projector; actual image-first native/parent/coarse joint grid at the selected depth, excluding guidance null and replay. Live target pixels reach the shared MOSS step; actual projector updates in LoRA/Full/ReLoRA/Control and strict marked continuation are verified. Local refiner joint/base_only is supported, refiner_only refused. Teacher-domain, resolution override and quality/convergence cross-products remain unaccepted.'
    if key.startswith(('dit_partition_','qwen_partition_')) and '_global_' not in key:
        return 'conditional_partition','Native MOSS packed-grid complete coverage with deterministic fixed 2/4 or token-threshold plans, odd/even halo, centered full-canvas four-axis RoPE and independent block checkpoint limits. Non-reentrant RNG-preserving tile replay replaces saved body activations with input checkpoints while retaining ordinary autograd and parameter-hook semantics. Stitched predictions and REPA cores preserve whole-image guidance, reconstruction, physical-grid SNR/Energy, crop-decode and outpaint objectives. LoRA/Full/ReLoRA, caption/Qwen, native paired/outpaint Control, FP32/BF16, packed sources, GAS/MNT/concept exposure, strict continuation, API/YAML and previews are CPU verified. Canonical/legacy conflicts refuse; MOSS alone accepts odd halo. Native full-frame previews/generation remain unchanged. Fixed four regions require at least 2 packed tokens per axis; threshold mode respects minimum geometry. U-Net/parent/hybrid, aligned codecs/refiners, depth transforms and Block Swap remain refused. Global summaries are supported by native Full; their adapter-method payload paths remain pending. GPU peak memory, speed and image-quality acceptance remain pending.'
    if key.startswith(BLOCKED):return 'pending_or_refused','Enabled mechanism is refused by per-run/shared contract; inactive sub-options can be serialized.'
    if key.startswith(('optimizer_','lr_','ema_','use_ema','learning_rate','max_grad_','fused_grad_','per_parameter_',
                       'grad_spike_','grad_timestep_','param_tracking','stratified_','res_','activation_',
                       'cpu_offload_','async_cpu_offload_','crop_','full_crop_','danbooru_')):
        return 'shared_unexhausted','Architecture-neutral trainer/dataset machinery; consumer retained, complete option/dtype cross-product not verified.'
    return 'shared_or_request','Common request/config/dataset lifecycle; see consumer candidates, not an independent numerical acceptance claim.'


def rows(defaults):
    def descend(path,value):
        if isinstance(value,dict):
            for key,item in value.items():yield from descend(path+'.'+key,item)
        elif isinstance(value,list) and value and isinstance(value[0],dict):
            yield from descend(path+'[]',value[0])
        else:yield path,value
    for key,value in defaults.items():
        yield key,value
        if isinstance(value,dict) or isinstance(value,list) and value and isinstance(value[0],dict):
            yield from descend(key,value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT/'backend'))
    defaults=runpy.run_path(str(ROOT/'backend/api/param_defaults.py'))['TRAINING_DEFAULTS']
    candidates={}
    files=[ROOT/'backend/core/training/training_config.py',ROOT/'backend/core/training/train_runner.py',
        ROOT/'backend/core/training/base_trainer.py',ROOT/'backend/core/models/moss_image/training_options.py',
        *sorted((ROOT/'backend/core/training/ops').glob('moss*.py')),
        *sorted((ROOT/'backend/core/models/moss_image').glob('*.py'))]
    for file in dict.fromkeys(files):
        for node in ast.walk(ast.parse(file.read_text(encoding='utf-8-sig'))):
            if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in defaults:
                candidates.setdefault(node.value,set()).add(f'{file.relative_to(ROOT).as_posix()}:{node.lineno}')
    entries=[]
    for key,value in rows(defaults):
        root=key.split('.')[0].removesuffix('[]')
        state,reason=classify(root)
        entries.append(dict(parameter=key,default=value,status=state,assessment=reason,
            consumer_candidates=sorted(candidates.get(root,()))))
    result=dict(scope='TRAINING_DEFAULTS top-level and nested default members; dataset DB-only controls and dynamic mapping keys are separate surfaces',
        top_level_count=len(defaults),entry_count=len(entries),counts=dict(Counter(item['status'] for item in entries)),parameters=entries)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    markdown=['# MOSS training option census','',f'{len(defaults)} top-level defaults; {len(entries)} rows including nested defaults.',
        '', 'Generated by `tools/audit_moss_image_training_options.py`. Source locations are candidate consumers found by AST string lookup, not proof of execution. Status separates accepted paths from shared but unexhausted mechanisms, fixed native behavior and pending features. Arbitrary map entries and dataset DB-only caption/augmentation settings are outside this finite default vocabulary.',
        '', '| Parameter | Status | Assessment |','|---|---|---|']
    markdown += [f"| `{item['parameter']}` | {item['status']} | {item['assessment']} |" for item in entries]
    args.output.with_suffix('.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key!='parameters'}))


if __name__=='__main__':main()
