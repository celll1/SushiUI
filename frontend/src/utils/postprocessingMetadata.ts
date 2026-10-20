/** Read effective image-operation status without changing saved request parameters. */
function operationRecord(parameters: unknown, path: readonly string[]): Record<string, unknown> | undefined {
  const record = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : undefined;
  let actual = record(parameters)?.moss_image_actual;
  if (typeof actual === "string") {
    try { actual = JSON.parse(actual); } catch { return undefined; }
  }
  let operation: unknown = actual;
  for (const key of path) operation = record(operation)?.[key];
  return record(operation);
}

function appliedStatus(parameters: unknown, path: readonly string[]): boolean | undefined {
  const applied = operationRecord(parameters, path)?.applied;
  return typeof applied === "boolean" ? applied : undefined;
}

export function colorFlattenWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["postprocessing", "color_flatten"]);
}

export function vaeDriftCorrectionWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["postprocessing", "vae_drift_correction"]);
}

export function inpaintFillWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["inpaint_fill"]);
}

export function generationCompileWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["torch_compile"]);
}

export function inLoopFlattenWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["postprocessing", "flatten_in_loop"]);
}

export function seamStructureWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["seam_structure"]);
}

export function regionalPromptWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["regional_prompt"]);
}

export function regionalEffectiveMethod(parameters: unknown): string | undefined {
  const value = operationRecord(parameters, ["regional_prompt"])?.effective_method;
  return value === "cfg" || value === "attention" ? value : undefined;
}

export function boundaryRelaxationWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["boundary_relaxation"]);
}

export function outpaintReconciliationWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["outpaint_reconciliation"]);
}

export function outpaintEffectivePreserveMode(parameters: unknown): string | undefined {
  const value=operationRecord(parameters,["outpaint_reconciliation"])?.effective_preserve_mode;
  return value==="exact" || value==="vae_reconstruct" || value==="vae_reconstruct_hf" ? value : undefined;
}

export function outpaintContinuityWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["outpaint_continuity"]);
}

export function outpaintUnpinnedPreviewWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["outpaint_continuity", "preview"]);
}

export function outpaintResamplingWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, ["outpaint_resampling"]);
}

export function outpaintResamplingVisits(parameters: unknown): string | undefined {
  const record=operationRecord(parameters,["outpaint_resampling"]);
  const completed=record?.completed_visits, planned=record?.planned_visits;
  if(typeof completed!=="number" || typeof planned!=="number" || !Number.isSafeInteger(completed) || !Number.isSafeInteger(planned) || completed<0 || planned<completed) return undefined;
  return `${completed}/${planned}`;
}

export function outpaintCommitFrontWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters,["commit_front"]);
}

export function outpaintReferenceWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters,["outpaint_reference"]);
}

export function outpaintReferenceCaptureCount(parameters: unknown): number | undefined {
  const count=operationRecord(parameters,["outpaint_reference"])?.capture_evaluations;
  return typeof count==="number" && Number.isSafeInteger(count) && count>=0 ? count : undefined;
}
