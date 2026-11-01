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

export function imagePartitionMode(parameters: unknown, architecture?: string, defaults?: unknown): string {
  const key = architecture === "sd15" || architecture === "sdxl" ? "sd_partition"
    : architecture === "anima" ? "anima_partition" : architecture === "qwen_image_21" ? "qwen_image_21_partition"
    : architecture === "ming_image_01" ? "ming_image_01_partition" : undefined;
  if (!key) return "off";
  return String(object(object(parameters)?.[key] ?? object(defaults)?.[key])?.mode ?? "off");
}

export function unavailablePartitionConditions(entries: Array<{is_style_transfer?: boolean; is_reference_guide?: boolean; is_lllite?: boolean}>,
  capabilities: {controlnet: boolean; reference_guide: boolean; style_transfer: boolean}) {
  return [...new Set(entries.map<keyof typeof capabilities | 'lllite'>(entry => entry.is_style_transfer ? "style_transfer" : entry.is_reference_guide ? "reference_guide" : entry.is_lllite ? 'lllite' : "controlnet")
    .filter(key => key === 'lllite' || !capabilities[key]))];
}

/** Accept executed metadata only; the auto configuration is not a layout. */
export function animaPartitionLayout(value: unknown): AnimaPartitionLayout | null {
  let data = object(value);
  if (data) {
    const key = ["partition_actual", "anima_partition_actual", "sd_partition_actual", "qwen_image_21_partition_actual", "ming_image_01_partition_actual"].find(key => key in data!);
    if (key) data = object(data[key]);
  }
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
  const keys = ["anima_partition_actual", "sd_partition_actual", "qwen_image_21_partition_actual", "ming_image_01_partition_actual"];
  const metadata = Object.fromEntries(keys.map(key => [key, parameters?.[key] ?? null]));
  return { ...metadata, partition_actual: parameters?.partition_actual ?? keys.map(key => parameters?.[key]).find(value => value != null) ?? null };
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
