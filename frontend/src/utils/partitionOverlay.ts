export interface PartitionCore {
  top: number;
  left: number;
  bottom: number;
  right: number;
}

export interface AnimaPartitionLayout {
  patch_height: number;
  patch_width: number;
  regions: Array<{ core: PartitionCore }>;
}

function object(value: unknown): Record<string, unknown> | null {
  if (typeof value === "string") {
    try { value = JSON.parse(value); } catch { return null; }
  }
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : null;
}

/** Accept executed metadata only; the auto configuration is not a layout. */
export function animaPartitionLayout(value: unknown): AnimaPartitionLayout | null {
  let data = object(value);
  if (data && "anima_partition_actual" in data) data = object(data.anima_partition_actual);
  if (!data) return null;
  const height = data.patch_height as number;
  const width = data.patch_width as number;
  if (!Number.isSafeInteger(height) || height <= 0 || !Number.isSafeInteger(width) || width <= 0
    || !Array.isArray(data.regions) || data.regions.length < 2 || data.regions.length > 64) return null;
  const cores: PartitionCore[] = [];
  for (const region of data.regions) {
    const core = object(object(region)?.core) as unknown as PartitionCore | null;
    if (!core || ![core.top, core.left, core.bottom, core.right].every(Number.isSafeInteger)
      || core.top < 0 || core.left < 0 || core.bottom > height || core.right > width
      || core.bottom <= core.top || core.right <= core.left) return null;
    if (cores.some(other => core.left < other.right && core.right > other.left
      && core.top < other.bottom && core.bottom > other.top)) return null;
    cores.push(core);
  }
  if (cores.reduce((area, core) => area + (core.bottom-core.top)*(core.right-core.left), 0) !== height*width) return null;
  return { patch_height: height, patch_width: width, regions: cores.map(core => ({ core })) };
}

export function partitionResultParameters(result: { image?: { parameters?: unknown } }): Record<string, unknown> {
  const parameters = object(result.image?.parameters);
  // Clear inherited execution metadata when this result used the full canvas.
  return { anima_partition_actual: parameters?.anima_partition_actual ?? null };
}

export function partitionLines(layout: AnimaPartitionLayout): Array<[number, number, number, number]> {
  const groups = new Map<string, Array<[number, number]>>();
  const add = (axis: string, at: number, start: number, end: number) => {
    const key = `${axis}:${at}`;
    groups.set(key, [...(groups.get(key) ?? []), [start, end]]);
  };
  for (const { core: c } of layout.regions) {
    if (c.left > 0) add("v", c.left, c.top, c.bottom);
    if (c.right < layout.patch_width) add("v", c.right, c.top, c.bottom);
    if (c.top > 0) add("h", c.top, c.left, c.right);
    if (c.bottom < layout.patch_height) add("h", c.bottom, c.left, c.right);
  }
  const lines: Array<[number, number, number, number]> = [];
  for (const [key, ranges] of groups) {
    const [axis, position] = key.split(":");
    const at = Number(position);
    const merged: Array<[number, number]> = [];
    for (const [start, end] of ranges.sort((a, b) => a[0]-b[0])) {
      const last = merged[merged.length-1];
      if (last && start <= last[1]) last[1] = Math.max(last[1], end);
      else merged.push([start, end]);
    }
    for (const [start, end] of merged) lines.push(axis === "v" ? [at, start, at, end] : [start, at, end, at]);
  }
  return lines;
}

export function containedImageRect(width: number, height: number, naturalWidth: number, naturalHeight: number) {
  const scale = Math.min(width/naturalWidth, height/naturalHeight);
  const w = naturalWidth*scale, h = naturalHeight*scale;
  return { left: (width-w)/2, top: (height-h)/2, width: w, height: h };
}
