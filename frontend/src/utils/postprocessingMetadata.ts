/** Read effective decode status without changing saved request parameters. */
function appliedStatus(parameters: unknown, key: string): boolean | undefined {
  const record = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : undefined;
  let actual = record(parameters)?.moss_image_actual;
  if (typeof actual === "string") {
    try { actual = JSON.parse(actual); } catch { return undefined; }
  }
  const post = record(record(actual)?.postprocessing);
  const applied = record(post?.[key])?.applied;
  return typeof applied === "boolean" ? applied : undefined;
}

export function colorFlattenWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, "color_flatten");
}

export function vaeDriftCorrectionWasApplied(parameters: unknown): boolean | undefined {
  return appliedStatus(parameters, "vae_drift_correction");
}
