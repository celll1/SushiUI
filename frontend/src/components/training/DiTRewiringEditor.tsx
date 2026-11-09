"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { addHybridDiTRewiring, inspectDiTRewiring, previewDiTRewiring, temporalRewiringGrid } from "@/utils/api";
import type { DiTRewiringModelInfo, DiTRewiringPlan, DiTRewiringSpec, TrainingRunCreateRequest, RewiringTrainingResume } from "@/utils/api";
import DiTRewiringGraph from "../common/DiTRewiringGraph";
import MingGlobalSummary from "../common/MingGlobalSummary";
import DiTParameterSummary from "../common/DiTParameterSummary";
import HybridDiTModuleEditor from "./HybridDiTModuleEditor";
import HybridInitializationPanel from "./HybridInitializationPanel";
import VaeSwapTokenPolicySelector from "./VaeSwapTokenPolicySelector";
import DepthConversionPanel from "./DepthConversionPanel";

interface Props {
  modelPath: string; resolution: number;
  trainingResume?: RewiringTrainingResume;
  mode: "inherit" | "configure" | undefined; spec: DiTRewiringSpec | null | undefined;
  transition?: boolean;
  onTransition?: (enabled: boolean) => void;
  tokenPolicy?: TrainingRunCreateRequest["vae_swap_token_policy"];
  onTokenPolicyChange?: (value: TrainingRunCreateRequest["vae_swap_token_policy"]) => void;
  onChange: (mode: "inherit" | "configure", spec: DiTRewiringSpec | null) => void;
  onValidated?: (spec: DiTRewiringSpec | null) => void;
  onInitialized?: (path: string) => void | Promise<void>;
  onInspected?: (info: DiTRewiringModelInfo | null) => void;
  onInspectionStatus?: (status: "loading" | "ready" | "error", error?: string) => void;
  onUseLatestCheckpoint?: () => void;
  inheritOnly?: boolean;
}
const message = (error: unknown): string => {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  return typeof detail === "string" ? detail : error instanceof Error ? error.message : "Topology validation failed";
};

export default function DiTRewiringEditor({ modelPath, trainingResume, resolution, mode, spec, transition, onTransition, tokenPolicy, onTokenPolicyChange, onChange, onValidated, onInitialized, onInspected, onInspectionStatus, onUseLatestCheckpoint, inheritOnly = false }: Props) {
  const [info, setInfo] = useState<DiTRewiringModelInfo | null>(null);
  const [plan, setPlan] = useState<DiTRewiringPlan | null>(null);
  const [validatedSpec, setValidatedSpec] = useState<DiTRewiringSpec | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [conversionError, setConversionError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string>("");
  const [selectedStream, setSelectedStream] = useState<string>("");
  const [pixels, setPixels] = useState({ height: resolution, width: resolution });
  const [frames, setFrames] = useState<number | null>(null);
  const [pending, setPending] = useState(false);
  const [inspectionRevision, setInspectionRevision] = useState(0);
  const [hybridEditing, setHybridEditing] = useState(false);
  const hybridEditingRef = useRef(false);
  const onHybridEditingChange = useCallback((editing: boolean) => {
    hybridEditingRef.current = editing;
    setHybridEditing(editing);
    if (editing) onValidated?.(null);
  }, [onValidated]);
  useEffect(() => { hybridEditingRef.current = false; setHybridEditing(false); }, [modelPath, trainingResume, mode]);
  useEffect(() => { setPixels({ height: resolution, width: resolution }); }, [resolution]);
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    onValidated?.(null);
    onInspected?.(null);
    onInspectionStatus?.("loading");
    setInfo(null); setPlan(null); setValidatedSpec(null); setSelected(""); setSelectedStream(""); setFrames(null); setError(null); setPending(true);
    inspectDiTRewiring(modelPath, controller.signal, trainingResume).then(value => {
      if (!cancelled) { setInfo(value); onInspected?.(value); onInspectionStatus?.("ready"); setFrames(value.temporal_geometry?.preview_frames ?? null); }
    }).catch(err => { if (!cancelled) { setError(message(err)); onInspectionStatus?.("error", message(err)); } })
      .finally(() => { if (!cancelled) setPending(false); });
    return () => { cancelled = true; controller.abort(); };
  }, [modelPath, trainingResume, onValidated, onInspected, onInspectionStatus, inspectionRevision]);
  const configuring = mode === "configure" && !inheritOnly;
  const current = configuring ? (transition ? spec ?? null : spec ?? info?.default_spec ?? null) : (spec ?? info?.topology ?? null);
  const inspectedModelPath = info?.resolved_model_path ?? modelPath;
  const conversion = useRef(0);
  const conversionSource = useRef({ current, modelPath, trainingResume, mode });
  conversionSource.current = { current, modelPath, trainingResume, mode };
  useEffect(() => {
    conversion.current++; setConversionError(null);
    hybridEditingRef.current = false; setHybridEditing(false);
  }, [modelPath, trainingResume, mode, current]);
  useEffect(() => () => { conversion.current++; }, []);
  const addHybrid = async () => {
    if (!current || !info?.hybrid_default_spec) return;
    const original = current;
    const stamp = ++conversion.current;
    const isCurrent = () => stamp === conversion.current && conversionSource.current.current === original
      && conversionSource.current.modelPath === modelPath && conversionSource.current.mode === mode
      && conversionSource.current.trainingResume === trainingResume;
    setPending(true); setConversionError(null); onHybridEditingChange(true);
    try {
      const value = await addHybridDiTRewiring(original, info.hybrid_default_spec.stream_widths);
      if (!isCurrent()) return;
      setPlan(null); onValidated?.(null); onChange("configure", value.spec);
    } catch (failure) {
      if (isCurrent()) setConversionError(message(failure));
    } finally {
      if (isCurrent()) {
        setPending(false); onHybridEditingChange(false);
      }
    }
  };
  const editable = configuring && current?.method !== "hybrid_unet_ssdit";
  useEffect(() => {
    let cancelled = false;
    onValidated?.(null);
    if (!info) return;
    setPending(false);
    if (inheritOnly && mode === "configure") {
      setError("Control must inherit its frozen base topology. Use the checkpoint topology before saving.");
      setPlan(null); return;
    }
    if (hybridEditing) return;
    if (configuring && !current && !info.initial_spec) {
      setPlan(null); setError("This model has no configurable U-Net template. Use Inherit checkpoint for native training."); return;
    }
    if (!current) { setPlan(null); setError(null); return; }
    if ((current.base_config_sha256 !== info.base_config_sha256 && current.base_config_sha256 !== info.topology?.base_config_sha256) || current.block_layout_sha256 !== info.block_layout_sha256) {
      setError("This topology belongs to a different model configuration. Select the model preset to start a new topology.");
      setPlan(null); return;
    }
    if (!configuring && spec && !info.topology) {
      setError("The inherited topology assertion differs from the checkpoint."); setPlan(null); return;
    }
    const lift = current.token_lift ? 2 : current.parent_grid ? current.parent_grid.target_stride / current.parent_grid.source_stride : 1;
    const heightScale = (info.video_geometry?.height_scale_factor ?? info.latent_scale_factor) / lift;
    const widthScale = (info.video_geometry?.width_scale_factor ?? info.latent_scale_factor) / lift;
    if (!info.temporal_geometry && (pixels.height % (info.video_geometry ? heightScale : info.pixel_alignment) || pixels.width % (info.video_geometry ? widthScale : info.pixel_alignment))) {
      setError(`Spatial dimensions must align to the native grid (${heightScale}×${widthScale}px per token).`); setPlan(null); return;
    }
    let tokenHeight = pixels.height / heightScale;
    let tokenWidth = pixels.width / widthScale;
    if (info.temporal_geometry) {
      try {
        tokenHeight = temporalRewiringGrid(current, frames ?? info.temporal_geometry.preview_frames,
          info.temporal_geometry, info.base_config_sha256).padded * lift;
        tokenWidth = 1;
      } catch (err) { setError(message(err)); setPlan(null); return; }
    }
    setError(null); setPending(true);
    const timer = setTimeout(() => {
      previewDiTRewiring(current, tokenHeight, tokenWidth)
         .then(value => {
          if (cancelled || hybridEditingRef.current) return;
          if (!configuring && info.topology_sha256 !== value.spec_sha256) {
            setError("The inherited topology assertion differs from the checkpoint."); setPlan(null); return;
          }
          setValidatedSpec(current); setPlan(value.plan); setError(null);
          onValidated?.(value.spec);
        })
        .catch(err => { if (!cancelled) { setError(message(err)); setPlan(null); } })
        .finally(() => { if (!cancelled) setPending(false); });
    }, 120);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [current, info, configuring, mode, inheritOnly, spec, pixels, frames, onValidated, hybridEditing]);
  let timeGrid: { native: number; padded: number } | null = null;
  if (current && info?.temporal_geometry) {
    try { timeGrid = temporalRewiringGrid(current, frames ?? info.temporal_geometry.preview_frames,
      info.temporal_geometry, info.base_config_sha256); } catch { /* Validation effect reports the error. */ }
  }
  const streams = current?.streams ?? info?.streams ?? [];
  const stream = streams.find(s => s.name === selectedStream) ?? streams[0];
  const regions = current?.regions.filter(r => r.stream === stream?.name) ?? [];
  const region = regions.find(r => r.id === selected) ?? regions[0];
  const selectRegion = (id: string) => {
    const chosen = current?.regions.find(r => r.id === id);
    if (!chosen) return;
    setSelectedStream(chosen.stream); setSelected(id);
  };
  const customLayout = (): DiTRewiringSpec | null => {
    if (!info?.initial_spec || !stream) return null;
    const template = info.initial_spec.regions[0];
    return { ...info.initial_spec, regions: [{ ...template, stream: stream.name, parent: null,
      start_block: template.start_block, end_block: stream.block_count - template.start_block }] };
  };
  const gridSummary = new Map<string, { stream: string; height: number; width: number; tokens: number; count: number }>();
  for (const block of plan?.blocks ?? []) {
    const key = `${block.stream}/${block.height}/${block.width}`;
    const value = gridSummary.get(key);
    if (value) value.count++;
    else gridSummary.set(key, { stream: block.stream, height: block.height, width: block.width, tokens: block.tokens, count: 1 });
  }
  const editRegion = (id: string, patch: Partial<NonNullable<typeof region>>) => {
    if (!current || !editable) return;
    onChange("configure", { ...current, regions: current.regions.map(r => r.id === id ? { ...r, ...patch } : r) });
  };
  const freeInterval = (parent: string | null): [number, number] | null => {
    if (!current || !info?.initial_spec || current.regions.length >= 64) return null;
    const template = info.initial_spec.regions[0];
    const owner = parent ? current.regions.find(r => r.id === parent) : null;
    const streamName = owner?.stream ?? stream?.name;
    const count = current.streams.find(s => s.name === streamName)?.block_count;
    if (count === undefined) return null;
    let cursor = owner ? owner.start_block + 1 : template.start_block;
    const end = owner ? owner.end_block - 1 : count - template.start_block;
    const siblings = current.regions.filter(r => r.parent === parent && r.stream === streamName)
      .sort((a, b) => a.start_block - b.start_block);
    for (const sibling of siblings) {
      if (cursor < Math.min(sibling.start_block, end)) return [cursor, Math.min(sibling.start_block, end)];
      cursor = Math.max(cursor, sibling.end_block);
    }
    return cursor < end ? [cursor, end] : null;
  };
  const addRegion = (parent: string | null) => {
    if (!info?.initial_spec || !stream || !editable) return;
    if (!current) {
      const layout = customLayout();
      if (layout) { onChange("configure", layout); setSelected(layout.regions[0].id); }
      return;
    }
    const interval = freeInterval(parent);
    if (!interval) return;
    let index = 0; while (current.regions.some(r => r.id === `r${index}`)) index++;
    const added = { ...info.initial_spec.regions[0], id: `r${index}`, parent,
      stream: stream.name,
      start_block: interval[0], end_block: interval[1] };
    onChange("configure", { ...current, regions: [...current.regions, added] });
    setSelected(added.id);
  };
  const removedIds = new Set(region ? [region.id] : []);
  if (current) for (let i = 0; i < current.regions.length; i++)
    current.regions.forEach(r => { if (r.parent && removedIds.has(r.parent)) removedIds.add(r.id); });
  const canRemove = !!current && current.regions.some(r => !removedIds.has(r.id));
  const removeRegion = () => {
    if (!current || !region || !canRemove) return;
    onChange("configure", { ...current, regions: current.regions.filter(r => !removedIds.has(r.id)) });
    setSelected("");
  };
  return <section className="space-y-3 rounded border border-gray-700 p-3 text-xs">
    <h4 className="font-medium text-gray-200">{transition && !current ? "Flat ssDiT (selected token policy)" : `${current?.method === "hybrid_unet_ssdit" ? "Hybrid" : "Residual"} U-Net topology`}</h4>
    {info?.resolved_model_path && <p className="break-all text-gray-400">Inspected source: {info.resolved_model_path}</p>}
    {onTransition && <label className="block"><input type="checkbox" checked={transition === true}
      onChange={event => onTransition(event.target.checked)} /> Convert checkpoint structure on resume (full parameter)</label>}
    {transition && <p className="text-amber-300">Keeps native DiT width and compatible named optimizer moments. Removing learned branches can change the output; resume requires a saved optimizer boundary.</p>}
    {transition && onTokenPolicyChange && <VaeSwapTokenPolicySelector value={tokenPolicy} onChange={onTokenPolicyChange} />}
    {transition && <p className="text-gray-400">The preview describes the supplied topology. The target token grid is resolved against the checkpoint&apos;s codec on resume.</p>}
    {info?.architecture === "iris_3b" && <p className="text-gray-400">
      Main controls the text-conditioned patch trunk. Pixel controls the pixel head;
      both use the image patch grid, keeping each patch&apos;s pixels together.
      {" "}Standard and LLLite Control also support these structures while keeping the RGB base frozen.
    </p>}
    {info && !info.initial_spec && <p className="text-gray-400">
      Native model inspection is available. Configurable U-Net layouts require 3–4096 blocks in every stream.
    </p>}
    <div className="flex flex-wrap items-center gap-3">
      <select aria-label="Topology source" value={mode ?? ""} disabled={!info}
        className="rounded bg-gray-800 p-2" onChange={e => onChange(e.target.value as "inherit" | "configure",
          e.target.value === "configure" ? (spec ?? info?.topology ?? info?.default_spec ?? null) : null)}>
        {mode === undefined && <option value="">Loading training defaults…</option>}
        <option value="inherit">Inherit checkpoint</option>
        {!inheritOnly && <option value="configure" disabled={!info?.initial_spec}>Configure a new U-Net</option>}
        {inheritOnly && mode === "configure" && <option value="configure" disabled>Configured draft requires a Full base</option>}
      </select>
      {inheritOnly && <button type="button" disabled={!info || pending}
        className="rounded bg-gray-700 px-3 py-2"
        onClick={() => onChange("inherit", null)}>Use checkpoint topology</button>}
      {transition && <button type="button" className="rounded bg-gray-700 px-3 py-2"
        onClick={() => onChange("configure", null)}>Flatten (keep selected token policy)</button>}
      {configuring && <button type="button" disabled={!info?.default_spec} className="rounded bg-gray-700 px-3 py-2"
        onClick={() => onChange("configure", info?.default_spec ?? null)}>Model preset</button>}
      {current?.method === "residual_delta_unet" && info?.hybrid_default_spec && <button type="button" disabled={pending || hybridEditing}
        className="rounded bg-gray-700 px-3 py-2" onClick={addHybrid}>
        Add SDXL-like modules (keep topology)</button>}
      {configuring && info?.hybrid_candidates?.map(candidate => <button key={candidate.id} type="button"
        disabled={pending} title={candidate.description} className="rounded bg-gray-700 px-3 py-2"
        onClick={() => { onValidated?.(null); onChange("configure", candidate.spec); }}>
        {candidate.label}</button>)}
      {info && <span>{info.architecture}</span>}
      {streams.length > 0 && <label>Stream
        <select aria-label="DiT stream" value={stream?.name ?? ""} className="ml-2 rounded bg-gray-800 p-1"
          onChange={e => { setSelectedStream(e.target.value); setSelected(""); }}>
          {streams.map(s => <option key={s.name} value={s.name}>{s.name} / {s.block_count} blocks</option>)}
        </select>
      </label>}
      {editable && info && <button type="button" className="rounded bg-gray-700 px-3 py-2"
        disabled={!info.initial_spec || (!!current && !freeInterval(null))} onClick={() => addRegion(null)}>
        {current ? "Add independent region" : "Create first region"}</button>}
      {editable && info && current && <button type="button" className="rounded bg-gray-700 px-3 py-2"
        disabled={!info.initial_spec} title="Replace the topology with one editable region in the selected stream" onClick={() => {
          const layout = customLayout();
          if (layout) { onChange("configure", layout); setSelected(layout.regions[0].id); }
        }}>Start custom layout</button>}
    </div>
    {conversionError && <p role="alert" className="text-red-400">{conversionError}</p>}
    {current && info?.initial_spec?.detail_skip && <label className="block">Boundary detail skip
      <select aria-label="Boundary detail skip" value={current.detail_skip ?? "identity"}
        disabled={!configuring || pending || hybridEditing}
        className="ml-2 rounded bg-gray-800 p-1" onChange={event => {
          onValidated?.(null);
          onChange("configure", { ...current, detail_skip: event.target.value as "identity" | "adaptive_parent_v1" });
        }}>
        <option value="adaptive_parent_v1">{current.architecture === "moss_image" ? "Adaptive parent detail (structural weights)" : "Adaptive parent detail (full parameter)"}</option>
        <option value="identity">Fixed identity (legacy)</option>
      </select>
    </label>}
    {current?.detail_skip === "adaptive_parent_v1" && <p className="text-gray-400">
      Learned detail gain uses encoder and decoder features, preserving each parent mean.
      Starts at gain 1 to retain the current output; can attenuate detail toward 0 or amplify it toward 2.
      {plan?.detail_skip_parameters !== undefined && <> Adds {plan.detail_skip_parameters} parameters.</>}
      {" "}Existing checkpoints require an explicit structure transition. Quality improvement requires training.
    </p>}
    <MingGlobalSummary info={info?.ming_partition_global} />
    {current && !current.token_lift && !current.parent_grid && !current.phase_regions?.length && !current.multiscale_regions?.length && <label className="block">
      <input type="checkbox" checked={Boolean(current.preserve_output)}
        disabled={!configuring || pending || hybridEditing}
        onChange={event => {
          const next = { ...current };
          if (event.target.checked) next.preserve_output = "gated_teacher_v1";
          else delete next.preserve_output;
          onValidated?.(null);
          onChange("configure", next);
        }} /> Exact native replay during initialization (extra compute; optional)
    </label>}
    {current && current.regions.length > 0 && !current.token_lift && !current.parent_grid && !current.preserve_output && <p className="text-gray-400">
      The native coarse path runs immediately. Pooling independent tokens changes the original function;
      output preservation is approximate and needs calibration and held-out generation review.
    </p>}
    {current?.preserve_output && <p className="text-gray-400">
      Zero region gates preserve the initial native prediction, including text and audio paths.
      Active replay runs both grids and adds computation, including nested pooling. Retirement requires held-out prediction and generation checks.
      Saved checkpoints keep their gates and retirement flags. Full-parameter teacher replay requires Block Swap off.
    </p>}
    {current?.token_lift && <p className="text-gray-400">
      Parent-token lift: fine blocks keep the original Anima token density; the middle region processes parent tokens.
      New fine inputs and phase/position paths start at zero. Full-parameter training is supported.
      Nearest residual restoration preserves child differences through the skip. Additional pooling levels require calibration.
    </p>}
    {current?.parent_grid && <p className="text-gray-400">
      Native VAE diffusion; hidden features use {current.parent_grid.source_stride} {current.parent_grid.dimensions === 1 ? "samples" : "px"} source stride.
      The coarse middle runs immediately. Initial output is preserved for uniform parent copies;
      pooling independent tokens or changing the stride by a fractional ratio uses an approximation.
    </p>}
    {current?.method === "hybrid_unet_ssdit" && (current.token_lift || current.parent_grid) && <p className="text-gray-400">
      SDXL-like additions retain this parent topology. New down/up, local and skip projections start at zero;
      adding modules preserves the preceding U-Net prediction without teacher replay. Changing regions or operators changes that baseline.
    </p>}
    {configuring && info?.hybrid_candidates?.map(candidate => <p key={candidate.id} className="text-gray-400">
      {candidate.label}: {candidate.description}
    </p>)}
    {!inheritOnly && configuring && info?.hybrid_candidates?.map(candidate => <p key={candidate.id} className="text-gray-400">
      {candidate.label}: {candidate.description}
    </p>)}
    {info?.iris_partition_global && <p className="text-xs text-gray-400">
      Saved Iris RGB summaries: rank {info.iris_partition_global.metadata.rank}, tokens {info.iris_partition_global.metadata.summary_tokens};
      {" "}{info.iris_partition_global.parameters.toLocaleString()} logical parameters,
      {" "}{info.iris_partition_global.storage_bytes.toLocaleString()} saved bytes.
      {info.iris_partition_global.packed_output ? " Packed output projection." : " Floating output projection."}
      {" "}Header inspection does not load or validate tensor values.
    </p>}
    {inheritOnly && <p className="text-gray-400">
      Control inherits the saved RGB base structure. Create and save a new structure with Full training first,
      then select that checkpoint as the Control base. Using the checkpoint topology clears the current draft.
    </p>}
    {!inheritOnly && onInitialized && info && !info.topology && !current?.token_lift && !current?.parent_grid &&
      <HybridInitializationPanel key={inspectedModelPath} modelPath={inspectedModelPath} architecture={info.architecture}
        spec={!pending && !error && !hybridEditing && validatedSpec?.method === "hybrid_unet_ssdit" ? validatedSpec : null}
        onUse={onInitialized} />}
    {info?.topology?.method === "hybrid_unet_ssdit" && <p className="my-2 text-gray-400">
      {info.initialization
        ? `Checkpoint initialized with a native teacher: ${info.initialization.sample_count} samples, ${info.initialization.phases.reduce((total, phase) => total + phase.updates, 0)} updates, seed ${info.initialization.seed}. This records its origin; weights may have been fine-tuned since initialization.`
        : "Checkpoint initialization lineage is unknown."}
    </p>}
    {current?.method === "hybrid_unet_ssdit" && <p className="text-gray-400">Experimental learned spatial convolutions and compressed skips. {current.architecture === "moss_image" && (current.parent_grid || current.detail_skip === "adaptive_parent_v1") ? "MOSS supports full-parameter training and complete structural LoRA/ReLoRA weights; parent IO requires equipped inheritance, and Control keeps base gates fixed." : current.token_lift || current.parent_grid || current.detail_skip === "adaptive_parent_v1" ? "Parent-token and adaptive detail-skip topologies require full-parameter training." : "Full-parameter and LoRA training are supported; LoRA checkpoints also save the complete spatial and skip weights."} {current.architecture === "moss_image" ? "Conventional MOSS block streaming supports partitions, accumulation, EMA and replay; plain fused paths retain their checkpoint and optimizer restrictions. Structural corrections stay resident." : current.architecture === "anima" ? "Training Block Swap supports full-frame execution without EMA; partition training and encoder replay require Block Swap disabled." : current.architecture === "iris_3b" ? "Training Block Swap supports Full/LoRA and inherited Standard/LLLite Control full-frame or region training with conventional backward and zero optimizer groups. Encoder replay and ReLoRA/fused updates are refused." : "Training Block Swap must be disabled (0 blocks)."} Activation offload is supported. Partition halos may expand to cover the learned convolutions. {transition ? "Explicit conversion retains compatible optimizer moments when the layout changes." : "Ordinary optimizer resume requires the saved layout; enable explicit conversion to change it."}</p>}
    {info && <DiTParameterSummary counts={info.parameter_counts} plan={plan} spec={current} />}
    {current && <>
      {info?.video_geometry && <p className="my-2 text-gray-400">Spatial grids and skip connections apply independently to each video frame. Frame count and audio tokens stay at native resolution.</p>}
      <div className="flex flex-wrap items-center gap-3">
        {info?.temporal_geometry ? <label>Clip frames ({info.temporal_geometry.frame_rate}/s)
          <input type="number" aria-label="Preview audio frames" min={1} step={1}
            value={frames ?? info.temporal_geometry.preview_frames} className="ml-2 w-24 rounded bg-gray-800 p-1"
            onChange={e => setFrames(Number(e.target.value))} />
        </label> : (["height", "width"] as const).map(axis => <label key={axis}>{axis} (px)
          <input type="number" aria-label={`Preview ${axis}`} min={info?.video_geometry ? (axis === "height" ? info.video_geometry.height_scale_factor : info.video_geometry.width_scale_factor) : info?.pixel_alignment} step={info?.video_geometry ? (axis === "height" ? info.video_geometry.height_scale_factor : info.video_geometry.width_scale_factor) : info?.pixel_alignment}
            value={pixels[axis]} className="ml-2 w-24 rounded bg-gray-800 p-1"
            onChange={e => setPixels(p => ({ ...p, [axis]: Number(e.target.value) }))} />
        </label>)}
        {info?.temporal_geometry ? <span>{timeGrid ? `${timeGrid.native} native tokens → ${timeGrid.padded} transport tokens (${timeGrid.padded - timeGrid.native} tail tokens)` : "…"}; final audio length is preserved.</span>
          : <span>Base token grid: {info ? `${pixels.height / (current.parent_grid?.source_stride ?? (info.video_geometry?.height_scale_factor ?? info.latent_scale_factor) / (current.token_lift ? 2 : 1))} × ${pixels.width / (current.parent_grid?.source_stride ?? (info.video_geometry?.width_scale_factor ?? info.latent_scale_factor) / (current.token_lift ? 2 : 1))}` : "…"}</span>}
      </div>
      {plan && <DiTRewiringGraph spec={validatedSpec ?? current} plan={plan} selected={region?.id} onSelect={selectRegion}
        onBoundaryChange={editable ? (id, side, value) => editRegion(id, { [side]: value }) : undefined} />}
      {plan && <div className="flex flex-wrap gap-3">{Array.from(gridSummary.entries()).map(([key, grid]) =>
        <span key={key}>{grid.stream} / {grid.height}×{grid.width}: {grid.tokens} tokens × {grid.count} blocks</span>)}</div>}
      {configuring && current.method === "hybrid_unet_ssdit" && <HybridDiTModuleEditor
        key={`${inspectedModelPath}:${mode}`} spec={current} onEditingChange={onHybridEditingChange}
        onApply={value => onChange("configure", value)} />}
      {region && editable && <div className="flex flex-wrap items-center gap-3">
        <select aria-label="Region" className="rounded bg-gray-800 p-1" value={region.id} onChange={e => setSelected(e.target.value)}>
          {regions.map(r => <option key={r.id} value={r.id}>{r.id}</option>)}
        </select>
        {(["start_block", "end_block"] as const).map(side => <label key={side}>{side === "start_block" ? "Start" : "End boundary"}
          <input type="number" value={region[side]} min={1} max={(stream?.block_count ?? 1) - 1}
            className="ml-2 w-16 rounded bg-gray-800 p-1" onChange={e => editRegion(region.id, { [side]: Number(e.target.value) })} />
        </label>)}
        {([0, 1] as const).filter(axis => !info?.temporal_geometry || axis === 0).map(axis => <label key={axis}>{info?.temporal_geometry ? "Time" : axis === 0 ? "Height" : "Width"} downsample
          <select aria-label={`${info?.temporal_geometry ? "Time" : axis === 0 ? "Height" : "Width"} downsample`} value={region.down_factor[axis]}
            className="ml-2 rounded bg-gray-800 p-1" onChange={e => {
              const factor: [number, number] = [...region.down_factor]; factor[axis] = Number(e.target.value);
              editRegion(region.id, { down_factor: factor });
            }}>{[1,2,4,8].filter(f => !info?.temporal_geometry || f > 1).map(f => <option key={f} value={f}>{f === 1 ? "Keep parent size" : `1/${f} of parent`}</option>)}</select>
        </label>)}
        <label>Pooling
          <select aria-label="Downsample pooling" className="ml-2 rounded bg-gray-800 p-1" value={region.down}
            onChange={e => editRegion(region.id, { down: e.target.value as typeof region.down })}>
            <option value="avg_pool">Average</option>
            <option value="rms_pool">Preserve local RMS (experimental)</option>
          </select>
        </label>
        <label>Restore
          <select aria-label="Residual restore" className="ml-2 rounded bg-gray-800 p-1" value={region.up}
            onChange={e => editRegion(region.id, { up: e.target.value as typeof region.up })}>
            <option value="nearest">Nearest parent</option>
            <option value="bilinear">Bilinear</option>
          </select>
        </label>
        {current.architecture === "anima" && <label>Positions
          <select aria-label="Coarse positions" className="ml-2 rounded bg-gray-800 p-1" value={region.position_policy}
            onChange={e => editRegion(region.id, { position_policy: e.target.value as typeof region.position_policy })}>
            <option value="parent_average">Parent RoPE</option>
            <option value="coarse_integer">Coarse integer</option>
          </select>
        </label>}
        <label>Parent
          <select aria-label="Parent region" value={region.parent ?? ""} className="ml-2 rounded bg-gray-800 p-1"
            onChange={e => editRegion(region.id, { parent: e.target.value || null })}>
            <option value="">Full grid</option>
            {regions.filter(r => !removedIds.has(r.id)).map(r => <option key={r.id} value={r.id}>{r.id}</option>)}
          </select>
        </label>
        <span>{region.stream} skip: {region.start_block} → {region.end_block}; parent: {region.parent ?? "full grid"}</span>
        <span>Restore: {region.up}; positions: {region.position_policy}</span>
        <button type="button" className="rounded bg-gray-700 px-2 py-1" disabled={!freeInterval(region.id)} onClick={() => addRegion(region.id)}>Add nested region</button>
        <button type="button" className="rounded bg-gray-700 px-2 py-1" disabled={!canRemove} onClick={removeRegion}>Remove region and children</button>
      </div>}
      <p className="text-gray-400">Block indices start at 0; end boundaries are exclusive. {current.method === "hybrid_unet_ssdit"
        ? "Pink spatial modules and yellow compressed skips add trainable parameters. Edit their placements and widths below the applied diagram."
        : "Drag skip endpoints or edit the interval and per-axis shrink factors. Pooling and residual update addition preserve parameter count. RMS pooling preserves local feature magnitude; quality may still degrade without calibration."}</p>
    </>}
    {info && !current && <p className="text-gray-400">{configuring ? "No model preset is available. Create a region and edit its interval and shrink factors." : "The checkpoint uses the native DiT sequence."}</p>}
    {info && <DepthConversionPanel modelPath={inspectedModelPath} architecture={info.architecture} onUse={onInitialized} />}
    {pending && <p className="text-gray-400">Validating topology…{plan && " The graph shows the last validated configuration."}</p>}
    {error && <p role="alert" className="text-red-400">{error}</p>}
    {error && !info && <div className="flex flex-wrap gap-2">
      <button type="button" disabled={pending} className="rounded bg-gray-700 px-3 py-2"
        onClick={() => setInspectionRevision(value => value + 1)}>Retry model inspection</button>
      {onUseLatestCheckpoint && trainingResume?.checkpoint && error.startsWith("Resume checkpoint does not exist:") &&
        <button type="button" disabled={pending} className="rounded bg-gray-700 px-3 py-2"
          onClick={onUseLatestCheckpoint}>Use latest checkpoint</button>}
    </div>}
  </section>;
}
