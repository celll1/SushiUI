import {
  getTrainingRun, getTrainingRunParams, inspectDiTRewiring, previewDiTRewiring, temporalRewiringGrid,
  type TrainingRun, type TrainingRunCreateRequest, type DiTRewiringModelInfo,
  type DiTRewiringSpec,
} from "./api";

export interface RunArchitecture {
  architecture: string; kind: "dit" | "unet" | "vae" | "planner";
  source: string; modelPath: string; spec: DiTRewiringSpec | null;
  info: DiTRewiringModelInfo | null; resolutions: number[];
}

export function runInspectionPath(run: TrainingRun, params: TrainingRunCreateRequest): string {
  if (run.training_method === "full_finetune" && params.resume_from_checkpoint && params.resume_from_checkpoint !== "latest") {
    const resume = params.resume_from_checkpoint;
    if (/^(?:[A-Za-z]:[\\/]|\/|\\\\)/.test(resume)) return resume;
    const matches = (run.checkpoint_paths ?? []).filter(path => path.split(/[\\/]/).pop() === resume);
    if (matches.length === 1) return matches[0];
    throw new Error("Full resume checkpoint cannot be resolved from this run; inspect its saved configuration.");
  }
  if (run.training_method === "full_finetune" && params.resume_from_checkpoint === "latest") {
    const candidates = (run.checkpoint_paths ?? []).map(path => ({ path, step: Number(path.match(/[_-]step[_-]?(\d+)(?:\.|$)/i)?.[1] ?? -1) }))
      .filter(item => item.step >= 0 && (/\.safetensors$/i.test(item.path) || !/\.[^\\/]+$/.test(item.path)))
      .sort((a, b) => b.step - a.step);
    if (candidates[0]) return candidates[0].path;
  }
  return params.base_model_path || run.base_model_path;
}

export function runTopology(params: TrainingRunCreateRequest, info: DiTRewiringModelInfo): DiTRewiringSpec | null {
  return params.dit_rewiring_mode === "configure" ? params.dit_rewiring_spec ?? null
    : info.topology ?? params.dit_rewiring_spec ?? null;
}

export async function loadRunArchitecture(run: TrainingRun, architecture: string | undefined, signal: AbortSignal): Promise<RunArchitecture> {
  const params = await getTrainingRunParams(run.id, signal);
  const resolutions = [...new Set((params.base_resolutions ?? []).filter(value => Number.isInteger(value) && value > 0))];
  const base = { modelPath: params.base_model_path || run.base_model_path, spec: null, info: null, resolutions };
  if (run.training_method === "vae_decoder") return { ...base, architecture: architecture ?? "VAE", kind: "vae", source: "Saved VAE training configuration" };
  const resolvedArchitecture = params.dit_rewiring_spec?.architecture ?? architecture;
  if (["sd15", "sd", "sdxl", "sensenova_sdxl_chimera"].includes(resolvedArchitecture ?? ""))
    return { ...base, architecture: resolvedArchitecture!, kind: "unet", source: "Native U-Net schematic (stage groups, not inferred block counts)" };
  if (resolvedArchitecture === "yue2") return { ...base, architecture: resolvedArchitecture, kind: "planner", source: "Phase-A ABC planner training; acoustic decoder is outside this training scope" };
  const sourceRun = run.training_method === "full_finetune" && params.resume_from_checkpoint
    ? await getTrainingRun(run.id, signal) : run;
  const modelPath = runInspectionPath(sourceRun, params);
  const info = await inspectDiTRewiring(modelPath, signal);
  const spec = runTopology(params, info);
  if (spec && spec.architecture !== info.architecture) throw new Error("Saved topology and checkpoint architecture differ; inspect the run configuration.");
  if (params.dit_rewiring_mode === "configure" && !spec) throw new Error("Saved configure mode has no topology; inspect the run configuration.");
  return { architecture: spec?.architecture ?? info.architecture, kind: "dit", modelPath, info, spec, resolutions,
    source: params.dit_rewiring_mode === "configure" ? "Saved run topology" : info.topology ? "Checkpoint topology" : spec ? "Saved checkpoint topology snapshot" : "Native checkpoint block layout" };
}

export function runPreviewGrid(data: RunArchitecture, resolution: number | null): { height: number; width: number; label: string } | null {
  const { info, spec } = data;
  if (!info || !spec) return null;
  const lift = spec.token_lift ? 2 : spec.parent_grid ? spec.parent_grid.target_stride / spec.parent_grid.source_stride : 1;
  if (info.temporal_geometry) {
    const geometry = info.temporal_geometry;
    const grid = temporalRewiringGrid(spec, geometry.preview_frames, geometry, info.base_config_sha256);
    return { height: grid.padded * lift, width: 1, label: `Temporal preview: ${geometry.preview_frames} native frames; actual training windows may differ.` };
  }
  if (!resolution) return null;
  const heightScale = (info.video_geometry?.height_scale_factor ?? info.latent_scale_factor) / lift;
  const widthScale = (info.video_geometry?.width_scale_factor ?? info.latent_scale_factor) / lift;
  if (![heightScale, widthScale].every(value => Number.isFinite(value) && value > 0)) throw new Error("Checkpoint token geometry is unavailable.");
  return { height: resolution / heightScale, width: resolution / widthScale,
    label: `${resolution}×${resolution}px saved base-resolution preview${info.video_geometry ? ", per frame" : ""}. Actual bucket/crop geometry may differ.` };
}

export async function loadRunArchitecturePlan(data: RunArchitecture, resolution: number | null, signal: AbortSignal) {
  const grid = runPreviewGrid(data, resolution);
  if (!data.spec || !grid) return null;
  const result = await previewDiTRewiring(data.spec, grid.height, grid.width, signal);
  return { plan: result.plan, label: grid.label };
}
