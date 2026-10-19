export function checkpointFilename(path: string): string {
  return path.split(/[/\\]/).pop() || path;
}

export function checkpointDownloadUrl(runId: number, filename: string, variant?: "evaluation"): string {
  const base = `/api/training/runs/${runId}/checkpoints/${encodeURIComponent(filename)}`;
  return variant ? `${base}?variant=${variant}` : base;
}
