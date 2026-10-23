import type { MossImageOptions } from "./api";

const numeric = ["max_sequence_length", "shift", "slg_scale", "slg_start", "slg_stop"] as const;
const layers = ["uncond_skip_layers", "slg_layers"] as const;
const keys = new Set<string>([...numeric, ...layers, "fuse_qkv"]);

function object(value: unknown): Record<string, unknown> | undefined {
  if (typeof value === "string") {
    try { value = JSON.parse(value); } catch { return undefined; }
  }
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

export function readMossImageOptions(value: unknown): Partial<MossImageOptions> | undefined {
  const input = object(value);
  if (!input || Object.keys(input).some(key => !keys.has(key))) return undefined;
  if ("fuse_qkv" in input && typeof input.fuse_qkv !== "boolean") return undefined;
  for (const key of numeric) {
    if (!(key in input)) continue;
    const number = input[key];
    if (typeof number !== "number" || !Number.isFinite(number)) return undefined;
    if (key === "max_sequence_length" && (!Number.isInteger(number) || number < 1 || number > 4096)) return undefined;
    if (key === "shift" && number <= 0 || key === "slg_scale" && number < 0) return undefined;
    if ((key === "slg_start" || key === "slg_stop") && (number < 0 || number > 1)) return undefined;
  }
  if (typeof input.slg_start === "number" && typeof input.slg_stop === "number" && input.slg_start > input.slg_stop) return undefined;
  for (const key of layers) {
    if (!(key in input)) continue;
    const indices = input[key];
    if (!Array.isArray(indices) || [...indices].some(index => !Number.isSafeInteger(index) || index < 0)
        || new Set(indices).size !== indices.length) return undefined;
  }
  return Object.fromEntries(Object.entries(input).map(([key, value]) => [key, Array.isArray(value) ? [...value] : value]));
}

export function resolveMossImageOptions(defaults: MossImageOptions, value: unknown, depth?: number): MossImageOptions {
  const result = { ...defaults, ...readMossImageOptions(value) };
  for (const key of layers) {
    const indices = result[key];
    const inherited = indices.length === defaults[key].length && indices.every((index, i) => index === defaults[key][i]);
    result[key] = Number.isSafeInteger(depth) && depth! > 0 && inherited
      ? indices.filter(index => index < depth!) : [...indices];
  }
  return result;
}

export function mossImageOptionsFromMetadata(parameters: Record<string, unknown>): Partial<MossImageOptions> | undefined {
  const actual = object(parameters.moss_image_actual);
  return readMossImageOptions(actual?.options) ?? readMossImageOptions(parameters.moss_image_options);
}

export function appendMossImageOptions(form: FormData, value: unknown): void {
  if (value === undefined) return;
  const options = readMossImageOptions(value);
  if (!options) throw new Error("Invalid MOSS sampling options. Reset to model defaults before generating.");
  form.append("moss_image_options", JSON.stringify(options));
}
