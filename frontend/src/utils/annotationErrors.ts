export function annotationError(error: unknown, fallback: string): string {
  const candidate = error as { response?: { data?: { detail?: unknown } }; message?: unknown } | null;
  const detail = candidate?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  return typeof candidate?.message === "string" ? candidate.message : fallback;
}
