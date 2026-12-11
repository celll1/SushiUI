"""Display metadata for bespoke, arch/method-specific training metrics.

These are the optional per-step scalars that only some trainers emit (REPA
alignment for MiniT2I, the generate-region-only MSE for outpaint ControlNet,
…). They are stored generically in ``TrainingMetrics.extra_metrics`` (a
``{name: float}`` JSON dict) rather than as dedicated DB columns, so adding a
new one requires NO schema change and NO API/param threading — the trainer just
calls ``self.log_extra_metric(name, value)`` and declares its chart appearance
here.

The ``/training/runs/{run_id}/metrics_db`` endpoint echoes the entries for the
metric names actually present in a run so the loss chart can label/colour the
series without a frontend code change. A metric with no entry here still renders
(falling back to its raw name + a dashed line), so registering is optional — it
only controls presentation.

Fields per entry:
  - label:  human-readable series name shown in the legend/tooltip.
  - color:  hex line colour (optional; the frontend hashes the name if absent).
  - dashed: draw as a dashed overlay line (default True for aux losses — they
            typically live on a different scale than the main loss and should
            not dominate the chart's Y-range pooling).
  - axis:   optional, LEGACY. Set to "right" to render the series against a
            separate, independently-auto-scaled secondary Y-axis instead of
            pooling it into the primary (loss-scale) Y-range. Superseded by
            scale_group below, which the new chart uses; kept because the older
            charts still read it.

Semantic annotation (all optional; the frontend falls back to key heuristics).
A trainer author declares what the metric IS, never which chart preset it
belongs to -- presets select over families, so the backend never learns a
frontend layout name.

  - family:      loss | gradient_norm | learning_rate | bounded_diagnostic |
                 signed_correlation | binary_indicator | count | duration |
                 data_volume | validation | other
  - scale_group: free string. Two series may share a Y-axis iff their groups
                 are equal; different groups never share one.
  - range:       {"kind": "auto", "floor": 0} | {"kind": "fixed", "min", "max"}
  - sampling:    dense (every step) | periodic (every N steps) | event

The profile dicts below are the canonical assignment per family; they are
splatted into the entries and must be treated as read-only.
"""

_AUTO_0 = {"kind": "auto", "floor": 0}
_AUTO = {"kind": "auto"}
_UNIT = {"kind": "fixed", "min": 0, "max": 1}
_SIGNED_UNIT = {"kind": "fixed", "min": -1, "max": 1}

_LOSS = {"family": "loss", "scale_group": "loss_scale", "range": _AUTO_0, "sampling": "dense"}
_GRAD_NORM = {"family": "gradient_norm", "scale_group": "gradient_norm", "range": _AUTO_0, "sampling": "dense"}
_LR = {"family": "learning_rate", "scale_group": "learning_rate", "range": _AUTO_0, "sampling": "dense"}
_BINARY = {"family": "binary_indicator", "scale_group": "unit_interval", "range": _UNIT, "sampling": "dense"}
_UNIT_DIAG = {"family": "bounded_diagnostic", "scale_group": "unit_interval", "range": _UNIT, "sampling": "dense"}
_UNIT_DIAG_PERIODIC = {**_UNIT_DIAG, "sampling": "periodic"}
# A relative-norm ratio is NOT bounded above: two near-orthogonal predictions of
# similar norm already give ~1.41. A fixed range would bypass the auto-scaler and
# clip any excursion past 1.0 off the top of the frame with no indication.
_GUIDANCE_REL = {"family": "bounded_diagnostic", "scale_group": "guidance_relative",
                 "range": _AUTO_0, "sampling": "periodic"}
_SIGNED_PERIODIC = {"family": "signed_correlation", "scale_group": "signed_unit",
                    "range": _SIGNED_UNIT, "sampling": "periodic"}
_DURATION = {"family": "duration", "scale_group": "seconds", "range": _AUTO_0, "sampling": "dense"}
_DATA_VOLUME = {"family": "data_volume", "scale_group": "gibibytes", "range": _AUTO_0, "sampling": "dense"}
# Run-cumulative CUDA high-water, never reset -- same unit as the per-step
# transfer volumes but ~20x their magnitude and a different question. Sharing
# `gibibytes` would flatten the per-step curves onto the axis floor.
_DATA_VOLUME_PEAK = {**_DATA_VOLUME, "scale_group": "gibibytes_peak"}
_COUNT = {"family": "count", "scale_group": "counts", "range": _AUTO_0, "sampling": "dense"}
_ITEM_RATE = {"family": "other", "scale_group": "items_per_second", "range": _AUTO_0, "sampling": "dense"}
_TOKEN_RATE = {"family": "other", "scale_group": "tokens_per_second", "range": _AUTO_0, "sampling": "dense"}

EXTRA_METRIC_DEFS = {
    "anima_mlp_radius_ratio_mean": {
        "label": "MLP candidate / radius (mean)", "color": "#a78bfa", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_mlp_radius_ratio", "range": _AUTO_0, "sampling": "dense",
    },
    "anima_mlp_radius_ratio_max": {
        "label": "MLP candidate / radius (max)", "color": "#c084fc", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_mlp_radius_ratio", "range": _AUTO_0, "sampling": "dense",
    },
    "anima_mlp_radius_limit": {
        "label": "MLP radius boundary (1)", "color": "#f87171", "dashed": True,
        "family": "bounded_diagnostic", "scale_group": "anima_mlp_radius_ratio", "range": _AUTO_0, "sampling": "dense",
    },
    "anima_mlp_projected_fraction": {
        "label": "MLP projected fraction", "color": "#fbbf24", "dashed": False, **_UNIT_DIAG,
    },
    "anima_mlp_updated_count": {
        "label": "MLP updated matrices", "color": "#a78bfa", "dashed": True, **_COUNT,
    },
    "anima_cfg_cap_loss": {
        "label": "CFG cap (unweighted)", "color": "#fb923c", "dashed": True,
        **_LOSS, "scale_group": "anima_cfg_cap",
    },
    "anima_cfg_penalty_loss": {
        "label": "CFG penalty (weighted)", "color": "#f472b6", "dashed": True, **_LOSS,
    },
    "anima_cfg_extra_rms_mean": {
        "label": "CFG displacement RMS (mean)", "color": "#22d3ee", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_displacement", "range": _AUTO_0, "sampling": "event",
    },
    "anima_cfg_extra_rms_max": {
        "label": "CFG displacement RMS (max)", "color": "#67e8f9", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_displacement", "range": _AUTO_0, "sampling": "event",
    },
    "anima_cfg_rms_limit": {
        "label": "CFG displacement limit", "color": "#f87171", "dashed": True,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_displacement", "range": _AUTO_0, "sampling": "dense",
    },
    "anima_cfg_terminal_gap_mean": {
        "label": "Terminal low-frequency CFG gap (mean)", "color": "#22d3ee", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_terminal_gap", "range": _AUTO_0, "sampling": "event",
    },
    "anima_cfg_terminal_gap_max": {
        "label": "Terminal low-frequency CFG gap (max)", "color": "#67e8f9", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_terminal_gap", "range": _AUTO_0, "sampling": "event",
    },
    "anima_terminal_mean_rms": {
        "label": "Shared terminal residual RMS", "color": "#a78bfa", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_terminal_mean", "range": _AUTO_0, "sampling": "event",
    },
    "anima_terminal_mean_fill": {
        "label": "Shared terminal residual fill", "color": "#c4b5fd", "dashed": True, **_UNIT_DIAG, "sampling": "event",
    },
    "anima_null_prior_drift_rms": {
        "label": "Empty-caption terminal drift RMS", "color": "#f472b6", "dashed": False,
        "family": "bounded_diagnostic", "scale_group": "anima_null_prior", "range": _AUTO_0, "sampling": "event",
    },
    "anima_null_prior_reference_fill": {
        "label": "Empty-caption reference fill", "color": "#f9a8d4", "dashed": True, **_UNIT_DIAG, "sampling": "event",
    },
    "anima_cfg_terminal_gap_cap": {
        "label": "Terminal low-frequency CFG gap cap", "color": "#f87171", "dashed": True,
        "family": "bounded_diagnostic", "scale_group": "anima_cfg_terminal_gap", "range": _AUTO_0, "sampling": "dense",
    },
    "anima_cfg_pair_count": {
        "label": "CFG paired images", "color": "#fbbf24", "dashed": True, **_COUNT,
    },
    "anima_partition_batch_size": {
        "label": "Anima input batch size", "color": "#a78bfa", "dashed": True, **_COUNT,
    },
    "anima_global_kv_hold": {
        "label": "Global-KV backbone hold", "color": "#64748b", "dashed": True, **_UNIT_DIAG,
    },
    "anima_global_kv_anchor_gate": {
        "label": "Global-KV anchor gate |tanh|", "color": "#22c55e", "dashed": False, **_UNIT_DIAG,
    },
    "anima_global_kv_kv_gate": {
        "label": "Global-KV KV gate |tanh|", "color": "#14b8a6", "dashed": False, **_UNIT_DIAG,
    },
    "param_update_norm_controlnet": {
        "label": "Update (Control branch)", "color": "#a78bfa", "dashed": False,
        "family": "param_change", "scale_group": "param_update", "range": _AUTO_0, "sampling": "periodic",
    },
    "param_cumulative_drift_controlnet": {
        "label": "Drift (Control branch)", "color": "#a78bfa", "dashed": True,
        "family": "param_change", "scale_group": "param_drift", "range": _AUTO_0, "sampling": "periodic",
    },
    "sn_refiner_delta_rel": {
        "label": "SenseNova refiner Δ/x₀", "color": "#a78bfa",
        "dashed": True, **_GUIDANCE_REL,
    },
    "sn_refiner_gate": {
        "label": "SenseNova refiner gate", "color": "#8b5cf6",
        "dashed": True, **_UNIT_DIAG,
    },
    "loss_flow": {"label": "SenseNova flow loss", "color": "#38bdf8", "dashed": False, **_LOSS},
    "loss_ce": {"label": "SenseNova CE", "color": "#f472b6", "dashed": False, **_LOSS},
    "loss_ce_i2t_caption": {"label": "CE (caption)", "color": "#fb7185", "dashed": True, **_LOSS},
    "loss_ce_i2t_tags": {"label": "CE (tags)", "color": "#c084fc", "dashed": True, **_LOSS},
    "loss_ce_i2t_caption_tags": {"label": "CE (caption + tags)", "color": "#e879f9", "dashed": True, **_LOSS},
    "loss_flow_t2i": {"label": "Flow (T2I)", "color": "#0ea5e9", "dashed": True, **_LOSS},
    "loss_flow_ti2i": {"label": "Flow (TI2I)", "color": "#22d3ee", "dashed": True, **_LOSS},
    "i2t_target_tokens": {"label": "I2T target tokens", "color": "#facc15", "dashed": True, "axis": "right", **_COUNT},
    "task_items_i2t_caption": {"label": "Caption items", "dashed": True, "axis": "right", **_COUNT},
    "task_items_i2t_tags": {"label": "Tag items", "dashed": True, "axis": "right", **_COUNT},
    "task_items_i2t_caption_tags": {"label": "Caption + tag items", "dashed": True, "axis": "right", **_COUNT},
    "task_items_t2i": {"label": "T2I items", "dashed": True, "axis": "right", **_COUNT},
    "task_items_ti2i": {"label": "TI2I items", "dashed": True, "axis": "right", **_COUNT},
    **{
        f"task_draws_{task}": {
            "label": f"{label} cumulative draws", "dashed": True,
            "axis": "right", **_COUNT,
        }
        for task, label in (
            ("i2t_caption", "Caption"), ("i2t_tags", "Tags"),
            ("i2t_caption_tags", "Caption + tags"), ("t2i", "T2I"),
            ("ti2i", "TI2I"),
        )
    },
    **{
        f"task_items_per_second_{task}": {
            "label": f"{label} items/s", "dashed": True,
            "axis": "right", **_ITEM_RATE,
        }
        for task, label in (
            ("i2t_caption", "Caption"), ("i2t_tags", "Tags"),
            ("i2t_caption_tags", "Caption + tags"), ("t2i", "T2I"),
            ("ti2i", "TI2I"),
        )
    },
    **{
        f"task_target_tokens_per_second_{task}": {
            "label": f"{label} target tokens/s", "dashed": True,
            "axis": "right", **_TOKEN_RATE,
        }
        for task, label in (
            ("i2t_caption", "Caption"), ("i2t_tags", "Tags"),
            ("i2t_caption_tags", "Caption + tags"),
        )
    },
    # REPA representation-alignment loss. Formerly the dedicated repa_loss
    # column (backfilled into extra_metrics by auto_migrate).
    "repa_loss": {"label": "REPA", "color": "#f59e0b", "dashed": True, **_LOSS},
    "chimera_clip_hidden_mse": {"label": "Chimera hidden", "color": "#22d3ee", **_LOSS},
    "chimera_clip_hidden_rms_mse": {"label": "Chimera hidden RMS", "color": "#67e8f9", **_LOSS},
    "chimera_clip_pooled_mse": {"label": "Chimera pooled", "color": "#a5f3fc", **_LOSS},
    "chimera_clip_hidden_cosine": {"label": "Chimera hidden cosine", "dashed": True, **_LOSS},
    "chimera_clip_pooled_cosine": {"label": "Chimera pooled cosine", "dashed": True, **_LOSS},
    "chimera_velocity_loss": {"label": "Chimera velocity", "color": "#06b6d4", **_LOSS},
    # Opt-in direct timings from repa_profile_steps. GPU components use CUDA
    # events; teacher pixels and item waits use host monotonic time.
    "repa_profile_teacher_pixels_s": {"label": "REPA teacher pixels (s)", **_DURATION},
    "repa_profile_h2d_s": {"label": "REPA H2D (s)", **_DURATION},
    "repa_profile_teacher_forward_s": {"label": "REPA teacher forward (s)", **_DURATION},
    "repa_profile_projector_s": {"label": "REPA projector (s)", **_DURATION},
    "repa_profile_forward_backward_s": {"label": "Forward + backward (s)", **_DURATION},
    "repa_profile_backward_s": {"label": "Backward (s)", **_DURATION},
    "repa_profile_loss_item_wait_s": {"label": "Loss item wait (s)", **_DURATION},
    "repa_profile_metric_item_wait_s": {"label": "REPA metric item wait (s)", **_DURATION},
    "activation_dispatch_peak_gib": {"label": "Training peak VRAM (GiB)", **_DATA_VOLUME_PEAK},
    "activation_dispatch_predicted_gib": {"label": "Predicted activation (GiB)", **_DATA_VOLUME_PEAK},
    "activation_dispatch_d2h_gib": {"label": "Activation D2H traffic (GiB)", **_DATA_VOLUME},
    "activation_dispatch_h2d_gib": {"label": "Activation H2D traffic (GiB)", **_DATA_VOLUME},
    "activation_dispatch_pack_wait_s": {"label": "Activation pack CPU wait (s)", **_DURATION},
    "activation_dispatch_restore_wait_s": {"label": "Activation restore CPU wait (s)", **_DURATION},
    "activation_dispatch_offload": {"label": "Activation offload active", **_UNIT_DIAG},
    **{
        f"activation_dispatch_{key}_gib": {"label": label + " (GiB)", **_DATA_VOLUME_PEAK}
        for key, label in (
            ("peak_reserved", "Allocator reserved peak"),
            ("reserved_gap", "Reserved peak minus allocated peak"),
            ("allocator_observed", "Allocator overhead excluding prior cache"),
            ("allocator_slack", "Allocator reserve used for admission"),
            ("allocator_slack_next", "Allocator reserve for next admission"),
            ("headroom", "Activation headroom after reserves"),
            ("allocator_cap", "CUDA allocator cap"),
        )
    },
    "activation_dispatch_trim_capacity_delta_gib": {
        "label": "Capacity change after cache trim (GiB)", **_DATA_VOLUME,
        "range": _AUTO, "scale_group": "gibibytes_delta"},
    "activation_dispatch_cache_trim_s": {"label": "Activation cache trim CPU time (s)", **_DURATION},
    "activation_dispatch_cache_trimmed": {"label": "Boundary cache trim", **_UNIT_DIAG},
    "activation_dispatch_oom_retried": {"label": "Activation OOM retry", **_UNIT_DIAG},
    "anima_fusion_calls": {"label": "Anima fused calls", **_COUNT},
    "anima_fusion_dit_calls": {"label": "Anima fused DiT calls", **_COUNT},
    "anima_fusion_dit_backward_calls": {"label": "Anima fused DiT backward calls", **_COUNT},
    "anima_fusion_disabled_kernels": {"label": "Anima fusion kernels using eager", **_COUNT},
    "anima_fusion_signatures": {"label": "Anima fused DiT compiled signatures", **_COUNT},
    "anima_fusion_graphs_compiled": {"label": "Graphs compiled this step", **_COUNT},
    "anima_full_frame_mix": {"label": "Anima mixed band used full frame", **_UNIT_DIAG},
    "anima_full_frame_mix_admission_split": {"label": "Anima mixed band split at admission", **_UNIT_DIAG},
    **{
        f"activation_dispatch_{key}": {"label": label, **_COUNT}
        for key, label in (
            ("primary_batch_size", "Activation primary samples"),
            ("microbatch_primary_size", "Activation microbatch primary samples"),
            ("microbatch_model_rows", "Activation microbatch model rows"),
        )
    },
    **{
        f"{arch}_partition_{key}": {"label": f"{label} {title}", **_COUNT}
        for arch, label in (("anima", "Anima"), ("qwen", "Qwen"), ("ming", "Ming"))
        for key, title in (("unique_inputs", "unique region inputs"),
                           ("executed_input_tokens", "shared input tokens"))
    },
    "qwen_partition_count": {"label": "Qwen regions", **_COUNT},
    "qwen_partition_largest_tokens": {"label": "Qwen largest region tokens", **_COUNT},
    "qwen_partition_total_input_tokens": {"label": "Qwen total input tokens", **_COUNT},
    "qwen_partition_checkpoint_blocks": {"label": "Qwen checkpointed blocks", **_COUNT},
    "qwen_partition_forward_ms": {
        "label": "Qwen partition forward (ms)",
        "family": "duration", "scale_group": "milliseconds", "range": _AUTO_0,
        "sampling": "periodic",
    },
    "qwen_partition_backward_ms": {
        "label": "Qwen partition backward (ms)",
        "family": "duration", "scale_group": "milliseconds", "range": _AUTO_0,
        "sampling": "periodic",
    },
    "qwen_partition_wall_ms": {
        "label": "Qwen partition wall (ms)",
        "family": "duration", "scale_group": "milliseconds", "range": _AUTO_0,
        "sampling": "dense",
    },
    "qwen_partition_peak_allocated_gb": {
        "label": "Qwen partition peak VRAM (GiB)", **_DATA_VOLUME_PEAK,
    },
    "iris_guidance_loss_normal": {"label": "Iris ordinary loss", "color": "#38bdf8", **_LOSS},
    "iris_guidance_loss_guided": {"label": "Iris guided loss", "color": "#fb923c", **_LOSS},
    "iris_guidance_loss_mix_weight": {"label": "Iris guided probability", "color": "#a78bfa", **_UNIT_DIAG},
    "iris_guidance_loss_selected_fraction": {"label": "Iris guided selected", "color": "#e879f9", **_UNIT_DIAG},
    "iris_guidance_loss_effective_scale": {"label": "Iris effective target scale", "family": "bounded_diagnostic",
        "scale_group": "iris_target_scale", "range": {"kind": "fixed", "min": 1, "max": 10}, "sampling": "dense"},
    "iris_guidance_loss_null_clean_rms": {"label": "Iris empty-caption clean RGB RMS", "family": "bounded_diagnostic",
        "scale_group": "iris_clean_rgb_rms", "range": _AUTO_0, "sampling": "dense"},
    "qwen_guidance_loss_normal": {"label": "Qwen ordinary loss", "color": "#38bdf8", **_LOSS},
    "qwen_guidance_loss_guided": {"label": "Qwen guided loss", "color": "#fb923c", **_LOSS},
    "qwen_guidance_loss_mix_weight": {"label": "Qwen guided probability", "color": "#a78bfa", **_UNIT_DIAG},
    "qwen_guidance_loss_selected_fraction": {"label": "Qwen guided selected", "color": "#e879f9", **_UNIT_DIAG},
    "guidance_loss_normal": {"label": "Guidance: ordinary loss", "color": "#38bdf8", **_LOSS},
    "guidance_loss_guided": {"label": "Guidance: guided loss", "color": "#fb923c", **_LOSS},
    "guidance_loss_mix_weight": {"label": "Guidance: guided probability", "color": "#a78bfa", **_UNIT_DIAG},
    "guidance_loss_selected_fraction": {"label": "Guidance: guided selected", "color": "#e879f9", **_UNIT_DIAG},
    # Outpaint ControlNet: MSE over the generate region only (the learning
    # signal that matters for outpaint, isolated from the byte-identical known
    # region which the training masks out).
    "gen_loss": {"label": "Gen region", "color": "#a78bfa", "dashed": True, **_LOSS},
    # Outpaint ControlNet: raw MSE over ONLY the 1-cell generate-side ring
    # adjacent to the known region (~2-3% of generate cells) -- gen_loss
    # averages this away, so this is the dedicated instrument for the seam band.
    "seam_loss": {"label": "Seam", "color": "#f43f5e", "dashed": True, **_LOSS},
    # Outpaint ControlNet: raw MSE over the known (anchored) region only --
    # the loss-vs-timestep instrumentation's live-chart counterpart to
    # gen_loss/seam_loss (full per-sample/per-timestep breakdown goes to the
    # loss_vs_t.jsonl sidecar; see scratchpad "Outpaint ControlNet:
    # loss-vs-timestep instrumentation" design doc).
    "known_loss": {"label": "Known region", "color": "#34d399", "dashed": True, **_LOSS},
    # Aligned-CFG-null split of the step's loss (BaseTrainer._log_cfg_null_loss_
    # split), emitted only by a run with a nonzero cfg_uncond_drop_rate. The
    # null items predict the caption-free marginal, so they sit in their own
    # band and the charted mean is a blend of two populations: at rate 0.1 on
    # run 121 the mean rose ~20% while the median barely moved. Same scale as
    # the main loss, so they pool into the primary Y-range with it.
    "loss_null": {"label": "Loss (null)", "color": "#fb7185", "dashed": False, **_LOSS},
    "loss_cond": {"label": "Loss (cond)", "color": "#4ade80", "dashed": False, **_LOSS},
    # Fraction of the step's batch drawn null. Also the reader's only way to
    # tell a full split from one side of a homogeneous batch, which is all a
    # mixed batch yields when the architecture stashes no per-item loss.
    "host_process_commit_gib": {"label": "Trainer process commit (GiB)", "color": "#fb923c", "dashed": False,
        **_DATA_VOLUME_PEAK, "scale_group": "host_memory_gib", "sampling": "periodic"},
    "host_process_working_set_gib": {"label": "Trainer process working set (GiB)", "color": "#fdba74", "dashed": True,
        **_DATA_VOLUME_PEAK, "scale_group": "host_memory_gib", "sampling": "periodic"},
    "host_system_commit_frac": {"label": "System memory in use (fraction of RAM + page file)", "color": "#f97316",
        "dashed": False, **_UNIT_DIAG_PERIODIC},
    "cfg_null_frac": {"label": "CFG null fraction", "color": "#fbbf24",
                      "dashed": True, "axis": "right", **_BINARY},
    # The optimizer step's total grad norm, labelled by side. A norm is a
    # property of the whole accumulated batch, so this is emitted ONLY when
    # every batch behind it was drawn the same way -- at batch 1 with no
    # accumulation that is every step, and with a mixed window it is none.
    # Their scale_group is NOT loss_scale: at 0.05-0.35 against a 0.01-0.19 loss
    # they dominated the shared left axis, which is what made the loss chart
    # unreadable. The `axis` key stays absent (the legacy charts pool them with
    # loss); the new chart honours the group.
    "gnorm_null": {"label": "Grad norm (null)", "color": "#fb7185", "dashed": False, **_GRAD_NORM},
    "gnorm_cond": {"label": "Grad norm (cond)", "color": "#4ade80", "dashed": False, **_GRAD_NORM},
    # Cosine between the MNT window's noisy-half and clean-half accumulated
    # gradients (probes/grad_timestep_cosine.py), opt-in. Bounded to [-1, 1] and
    # centred on 0, so it belongs on the right axis rather than pooling into the
    # loss range. Near 0 means distant timesteps are merely uncorrelated -- a
    # variance problem that stratified sampling addresses. Negative means real
    # negative transfer, which is the premise the timestep-clustering and
    # gradient-surgery literature rests on and which nothing has established
    # for a MoT whose conditioning tower is a separate weight set.
    # Conditioning strength, measured on the periodic training sample. Both CFG
    # branches already exist at every step of that generation, so these cost no
    # extra forward and nothing at all per training iteration.
    #
    # Measured in x0 SPACE: ||x0_cond - x0_uncond|| / ||x0_uncond||, i.e. how
    # differently the caption makes the model predict the clean image. The
    # velocity-space version of the same ratio is dominated by the noised sample
    # z, which is identical on both branches -- at 1024px it pinned the series
    # near 0.01 with the cosine at 1.000 regardless of conditioning strength.
    # The x0 form has ~6x the dynamic range and a cosine that actually moves.
    "cfg_guidance_rel": {"label": "CFG guidance strength", "color": "#22d3ee",
                         "dashed": False, "axis": "right", **_GUIDANCE_REL},
    "cfg_guidance_rel_early": {"label": "CFG guidance (high noise)", "color": "#67e8f9",
                               "dashed": True, "axis": "right", **_GUIDANCE_REL},
    "cfg_guidance_cos": {"label": "cos(cond, uncond)", "color": "#fda4af",
                         "dashed": True, "axis": "right", **_SIGNED_PERIODIC},
    "grad_cos_t_all": {"label": "Grad cos noisy/clean (all)", "color": "#a78bfa",
                       "dashed": False, "axis": "right", **_SIGNED_PERIODIC},
    "grad_cos_t_unet": {"label": "Grad cos noisy/clean (gen)", "color": "#38bdf8",
                        "dashed": True, "axis": "right", **_SIGNED_PERIODIC},
    "grad_cos_t_te1": {"label": "Grad cos noisy/clean (TE1 / understanding)", "color": "#f472b6",
                       "dashed": True, "axis": "right", **_SIGNED_PERIODIC},
    "grad_cos_t_te": {"label": "Grad cos noisy/clean (TE)", "color": "#f472b6",
                      "dashed": True, "axis": "right", **_SIGNED_PERIODIC},
    # Actually-applied per-step learning rate (optimizer.param_groups[0]['lr']),
    # logged for every trainer (LoRA/full-FT/ControlNet share the same
    # BaseTrainer.train() loop). Schedules can now be non-constant
    # (plateau_cosine_floor), so this is a real curve, not just a flat line --
    # but at ~1e-4 it's 3+ orders of magnitude below loss (~0.03), so it needs
    # its own axis rather than the shared pooled Y-range.
    "lr": {"label": "Learning Rate", "color": "#38bdf8", "dashed": False, "axis": "right", **_LR},
    # Which phase of the runtime LR overlay the run is in: 0 base, 1 decaying,
    # 2 floor, 3 recovering (docs/guides/LR_SCHEDULER_DESIGN.md D19). A step
    # code, not a rate, so it gets a scale group of its own rather than sharing
    # the learning-rate axis it would otherwise flatten.
    "lr_decay_state": {"label": "LR decay state", "color": "#f472b6", "dashed": True,
                       "axis": "right", "family": "other",
                       "scale_group": "lr_decay_state",
                       "range": {"kind": "fixed", "min": 0, "max": 3},
                       "sampling": "dense"},
    # What timestep the run is actually training at, per iteration, and where a
    # resume-time distribution morph stands
    # (docs/guides/TIMESTEP_DISTRIBUTION_MORPH_DESIGN.md). All four live on the
    # sampler's own [0,1] axis, whose ends mean clean/noisy per the
    # architecture's timestep convention.
    "timestep_batch_mean": {"label": "Timestep mean", "color": "#a3e635",
                            "dashed": True, **_UNIT_DIAG},
    "timestep_batch_p10": {"label": "Timestep p10", "color": "#65a30d",
                           "dashed": True, **_UNIT_DIAG},
    "timestep_batch_p90": {"label": "Timestep p90", "color": "#bef264",
                           "dashed": True, **_UNIT_DIAG},
    # 0 = still the pre-resume distribution, 1 = fully the configured one.
    "timestep_morph_lambda": {"label": "Timestep morph lambda", "color": "#facc15",
                              "dashed": True, **_UNIT_DIAG},
    "timestep_adaptive_controls": {"label": "Adaptive controls", "color": "#fb923c",
                                     "dashed": True, "axis": "right", **_COUNT},
    "timestep_adaptive_auto_promoted": {
        "label": "Adaptive auto promoted", "color": "#facc15",
        "dashed": True, "axis": "right", **_BINARY,
    },
    "timestep_adaptive_x0_loss": {"label": "Adaptive x0 loss", "color": "#f472b6",
                                   "dashed": True, **_LOSS},
    "timestep_adaptive_density_max": {
        "label": "Adaptive max density ratio", "color": "#c084fc", "dashed": True,
        "axis": "right", "family": "bounded_diagnostic",
        "scale_group": "timestep_density_ratio", "range": _AUTO_0,
        "sampling": "periodic",
    },
    **{
        f"timestep_adaptive_x0_bin_{index}": {
            "label": f"Adaptive x0 loss bin {index}", "dashed": True, **_LOSS,
        }
        for index in range(32)
    },
    **{
        f"timestep_adaptive_density_bin_{index}": {
            "label": f"Adaptive density bin {index}", "dashed": True,
            "axis": "right", "family": "bounded_diagnostic",
            "scale_group": "timestep_density_ratio", "range": _AUTO_0,
            "sampling": "periodic",
        }
        for index in range(32)
    },
    # Run-cumulative batches abandoned before their backward pass (OOM, unusable
    # item, no valid latents, missing condition image). Monotone staircase: a
    # skip writes no metrics row of its own, so this rides the next completed
    # step and is the only in-chart trace that data is being dropped.
    "batches_skipped": {"label": "Batches skipped", "color": "#f97316",
                        "dashed": True, "axis": "right", **_COUNT},
    # SenseNova shared-prefix four-phase: cumulative count of generation
    # backwards whose understanding gradient a skipped batch threw away. A
    # skip mid-window drops every backward the window had run, whose generation
    # updates already landed, so it is charted rather than only logged. A count,
    # not a loss, hence the secondary axis. Emitted only on a skip.
    "sn_und_grad_dropped": {"label": "SenseNova und grad dropped", "color": "#f87171",
                            "dashed": True, "axis": "right", **_COUNT},
    # SenseNova MoT phase eviction: per-step time and volume of the half swaps,
    # split by direction (see sensenova_phase_eviction's TRANSFER ACCOUNTING).
    # Seconds and GiB are both orders away from the loss scale, so they share
    # the secondary axis for the same reason "lr" does.
    #
    # The SECONDS change unit with sn_swap_overlap below: 0 means host wall time
    # around a blocking copy, and the two buckets sum to the step's transfer
    # term; 1 means CUDA event time on that direction's own stream, where the
    # two directions run concurrently and their sum EXCEEDS the transition's
    # wall. Read the two series against that flag, never across it.
    "sn_d2h_s": {"label": "SenseNova D2H (s)", "color": "#38bdf8", "dashed": False,
                 "axis": "right", **_DURATION},
    "sn_h2d_s": {"label": "SenseNova H2D (s)", "color": "#a78bfa", "dashed": False,
                 "axis": "right", **_DURATION},
    "sn_d2h_gib": {"label": "SenseNova D2H (GiB)", "color": "#22d3ee", "dashed": True,
                   "axis": "right", **_DATA_VOLUME},
    "sn_h2d_gib": {"label": "SenseNova H2D (GiB)", "color": "#c084fc", "dashed": True,
                   "axis": "right", **_DATA_VOLUME},
    # 1 while sensenova_mot_overlap_transfer is running the two-stream path.
    # Not decorative: it is what tells a reader which unit the two seconds
    # series above are in, including mid-run if a pin failure downgrades it.
    # AND-ed over the step's transitions, so the step that straddles such a
    # downgrade -- whose seconds are part event time, part host wall -- reads 0
    # rather than claiming a unit half of its total is not in.
    "sn_swap_overlap": {"label": "SenseNova swap overlapped", "color": "#facc15",
                        "dashed": True, "axis": "right", **_BINARY},
    # RUN-CUMULATIVE CUDA high-water (never reset), so these are monotone step
    # curves, not per-step usage: they say when the peak last moved, not what a
    # step cost. Emitted only alongside the swap counters above.
    "sn_peak_alloc_gib": {"label": "SenseNova peak allocated (GiB)", "color": "#34d399",
                          "dashed": False, "axis": "right", **_DATA_VOLUME_PEAK},
    "sn_peak_resv_gib": {"label": "SenseNova peak reserved (GiB)", "color": "#fb923c",
                         "dashed": False, "axis": "right", **_DATA_VOLUME_PEAK},
    # Per-component actual LRs (only emitted when a run trains more than one
    # optimizer param group at potentially-different LRs, e.g. UNet+TE1/TE2 or
    # +VisionEncoder runs -- see base_trainer.py's per-step logging site next
    # to "lr"). Keys are derived from _build_component_lr_list()'s component
    # names lowercased/stripped of non-alnum (see that method's docstring for
    # the exact name strings: "U-Net", "TE1", "TE2", "VisionEncoder",
    # "ControlNet"). Share the same secondary right axis as "lr" since they're
    # the same unit and often overlapping magnitude. Any component not listed
    # here (e.g. lr_controlnet) still renders via the frontend's generic
    # lr*-prefix -> secondary-axis fallback, just without a curated label.
    "lr_unet": {"label": "LR (U-Net)", "color": "#38bdf8", "dashed": False, "axis": "right", **_LR},
    "lr_te1": {"label": "LR (TE1)", "color": "#fb923c", "dashed": False, "axis": "right", **_LR},
    "lr_te2": {"label": "LR (TE2)", "color": "#c084fc", "dashed": False, "axis": "right", **_LR},
    "lr_visionencoder": {"label": "LR (Vision Encoder)", "color": "#4ade80", "dashed": False, "axis": "right", **_LR},
    # ---- VAE decoder fine-tune (network.type == "vae_decoder") ------------
    # Per-step loss components. The chart's primary Y-range is the total loss,
    # which these sum into (times their weights), so they stay on the main axis.
    "vae_recon_loss": {"label": "VAE recon (MSE+L1)", "color": "#60a5fa", "dashed": True, **_LOSS},
    "vae_lpips_loss": {"label": "VAE LPIPS", "color": "#f472b6", "dashed": True, **_LOSS},
    "vae_dc_loss": {"label": "VAE YCbCr DC", "color": "#facc15", "dashed": True, **_LOSS},
    # Only emitted when pattern_weight > 0 (opt-in; see param_defaults.py).
    "vae_pattern_loss": {"label": "VAE pattern", "color": "#c084fc", "dashed": True, **_LOSS},
    # Only emitted when l_invented_weight > 0 (opt-in; see param_defaults.py).
    # The UNWEIGHTED term, in (8-bit levels)^2 inside flat windows. Its square
    # root is a RELATIVE TREND INDICATOR, NOT an absolute level: the value
    # carries the term's Weber photometric weight (0.16 bright .. 0.98 black)
    # and its channel weights, so it under-reads true invented luma by ~1.1x in
    # dark windows and ~2.5x in bright ones. Absolute levels against the 1/255
    # visibility bar come from the frozen g1flat harness only.
    "vae_invented_loss": {"label": "VAE invented HF", "color": "#22d3ee", "dashed": True, **_LOSS},
    # Fraction of candidate windows that passed the flat test on that step.
    # Charted next to the term because the two are only interpretable together:
    # a falling loss with a collapsing coverage means the term stopped firing,
    # not that the decoder stopped inventing. It is a 0..1 fraction, so it goes
    # on the secondary axis rather than into the loss-scale pooled range.
    "vae_invented_cov": {"label": "VAE invented coverage", "color": "#818cf8",
                         "dashed": False, "axis": "right", **_UNIT_DIAG},
    # Only emitted when the ENCODER is trainable: under a frozen encoder the
    # posterior KL is constant w.r.t. every trainable parameter and the term is
    # not constructed at all.
    #
    # This is the WEIGHTED contribution to the total loss, not the raw KL. The
    # raw value is 1e4-1e5, and charting it anywhere would wreck whichever axis
    # it landed on -- on the right axis in particular it would flatten
    # vae_val_psnr (~30) and vae_val_blockiness (~1.0), which are the only
    # signals that a fine-tune is going wrong. The weighted contribution shares
    # the magnitude of the other loss components, so it belongs with them on the
    # main axis; the raw KL stays in the per-step console log.
    "vae_kl_loss": {"label": "VAE KL (weighted)", "color": "#a3e635", "dashed": True, **_LOSS},
    # Periodic held-out validation. These are the user's only signal that a
    # fine-tune is going wrong (PSNR falling = the decoder is drifting off the
    # data; blockiness rising above ~1.0 = it is manufacturing latent-cell grid
    # structure). Both live on the secondary axis: PSNR is ~25-35 dB and
    # blockiness ~1.0, orders of magnitude away from the loss scale.
    # Separate scale groups: dB (~25-35) and a ~1.0 ratio must never be forced
    # onto one axis just because both are "validation".
    "vae_val_psnr": {"label": "Val PSNR (dB)", "color": "#34d399", "dashed": False, "axis": "right",
                     "family": "validation", "scale_group": "decibels",
                     "range": _AUTO, "sampling": "periodic"},
    "vae_val_blockiness": {"label": "Val blockiness", "color": "#fb923c", "dashed": False, "axis": "right",
                           "family": "validation", "scale_group": "blockiness",
                           "range": _AUTO_0, "sampling": "periodic"},
    "h3_video_loss": {"label": "H3 video loss", "color": "#60a5fa", "dashed": True, **_LOSS},
    "h3_audio_loss": {"label": "H3 audio loss", "color": "#f472b6", "dashed": True, **_LOSS},
    # Fraction of the batch whose item carried a real audio track this step (vs.
    # the noise-filled, zero-weighted fallback rows). A flat 0 for the whole run
    # means the audio term never actually saw data.
    "h3_audio_present": {"label": "H3 audio present", "color": "#facc15",
                         "dashed": False, "axis": "right", **_BINARY},
    # ---- Convergence Diagnostics (Phase 1) -------------------------------
    # Instrumentation for symptoms A (global drift/graying) and B (8px grid noise).
    # LIMITATION: Statistical consistency does not guarantee spatial structure, semantics,
    # or future convergence. Do NOT decide convergence on these numbers alone; inspect
    # the companion snapshot images (diag_single_x0, diag_rollout, diag_gt_roundtrip).
    "diag_latent_mean_err": {"label": "Diag: Latent mean err", "color": "#e11d48",
                             "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    "diag_latent_std_err": {"label": "Diag: Latent std err", "color": "#f97316",
                            "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    "diag_low_freq_power_ratio": {"label": "Diag: Low-freq power", "color": "#06b6d4",
                                  "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    "diag_pixel_luminance_err": {"label": "Diag: Pixel lum err", "color": "#8b5cf6",
                                 "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    "diag_cell_periodicity_power": {"label": "Diag: 8px grid power", "color": "#ec4899",
                                    "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    "diag_trajectory_gap": {"label": "Diag: Trajectory gap", "color": "#14b8a6",
                            "dashed": True, "axis": "right", **_UNIT_DIAG_PERIODIC},
    # ---- Crop Decode Auxiliary Loss (Phase 3) ----------------------------
    # Auxiliary pixel-space reconstruction loss on context-padded crop to eliminate grid artifacts.
    "crop_decode_loss": {"label": "Crop decode loss", "color": "#10b981",
                         "dashed": True, **_LOSS},
    # Gradient norm ratio: ||grad_aux|| / ||grad_main||. Critical diagnostic to balance
    # auxiliary loss weight without overwhelming main diffusion task gradient.
    "crop_decode_grad_norm_ratio": {"label": "Crop/Main grad norm ratio", "color": "#84cc16",
                                    "dashed": True, "axis": "right",
                                    "family": "bounded_diagnostic", "scale_group": "grad_ratio",
                                    "range": _AUTO_0, "sampling": "dense"},
}


# Native Ming metrics share chart units with their Qwen counterparts.
for _name,_definition in tuple(EXTRA_METRIC_DEFS.items()):
    if _name.startswith(('qwen_partition_', 'qwen_guidance_')):
        EXTRA_METRIC_DEFS[_name.replace('qwen_', 'ming_', 1)]={
            **_definition,'label':_definition['label'].replace('Qwen','Ming',1)}
EXTRA_METRIC_DEFS['ming_partition_largest_tokens']['label']='Ming largest target tokens (all frames)'
EXTRA_METRIC_DEFS['ming_partition_total_input_tokens']['label']='Ming total target tokens (all frames)'
