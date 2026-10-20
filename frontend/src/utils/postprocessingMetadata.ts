/** Read effective image-operation status without changing saved request parameters. */
function appliedStatus(parameters: unknown, path: readonly string[]): boolean | undefined {
  const record = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : undefined;
  let actual = record(parameters)?.moss_image_actual;
  if (typeof actual === "string") {
    try { actual = JSON.parse(actual); } catch { return undefined; }
  }
  let operation: unknown = actual;
  for (const key of path) operation = record(operation)?.[key];
  const applied = record(operation)?.applied;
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
