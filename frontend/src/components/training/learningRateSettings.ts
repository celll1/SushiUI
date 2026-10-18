import type { TrainingRunCreateRequest, LrSchedulePreview } from "@/utils/api";

export interface LearningRateSettings {
  lr_scheduler: string;
  lr_warmup_steps: number;
  lr_decay_start_ratio: number;
  lr_floor_ratio: number;
  lr_decay_start_step: number;
  lr_decay_steps: number;
  lr_decay_shape: string;
  lr_cycle_steps: number;
  lr_cycle_peak_decay: number;
  lr_group_schedules: Record<string, string> | null;
  lr_layer_decay: number;
  rewarmup_on_optimizer_reset: boolean;
}

export const LR_SETTING_KEYS = [
  "lr_scheduler", "lr_warmup_steps", "lr_decay_start_ratio", "lr_floor_ratio",
  "lr_decay_start_step", "lr_decay_steps", "lr_decay_shape", "lr_cycle_steps",
  "lr_cycle_peak_decay", "lr_group_schedules", "lr_layer_decay", "rewarmup_on_optimizer_reset",
] as const satisfies readonly (keyof LearningRateSettings)[];

export function resolveLearningRateSettings(
  params: Partial<TrainingRunCreateRequest>, defaults?: Partial<TrainingRunCreateRequest> | null,
): LearningRateSettings | undefined {
  const values = Object.fromEntries(LR_SETTING_KEYS.map(key => [key,
    params[key] !== undefined ? params[key] : defaults?.[key],
  ]));
  for (const key of LR_SETTING_KEYS) {
    const value = values[key];
    if (key === "lr_group_schedules") {
      if (value !== null && (typeof value !== "object" || Array.isArray(value))) return undefined;
    } else if (key === "rewarmup_on_optimizer_reset") {
      if (typeof value !== "boolean") return undefined;
    } else if (key === "lr_scheduler" || key === "lr_decay_shape") {
      if (typeof value !== "string") return undefined;
    } else if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  }
  return values as unknown as LearningRateSettings;
}

export function preserveLearningRateOverrides<T extends Partial<TrainingRunCreateRequest>>(base: T, previous: Partial<TrainingRunCreateRequest>): T {
  const next = { ...base } as Record<string, unknown>;
  for (const key of ["learning_rate", ...LR_SETTING_KEYS] as const) {
    if (previous[key] !== undefined) next[key] = previous[key];
  }
  return next as T;
}

export function learningRateText(draft: string | null, params: Partial<TrainingRunCreateRequest>, defaults?: Partial<TrainingRunCreateRequest> | null): string {
  if (draft !== null) return draft;
  const value = params.learning_rate ?? defaults?.learning_rate;
  return value === undefined ? "" : String(value);
}

function decimalRate(text: string, allowZero: boolean): number | undefined {
  const trimmed = text.trim();
  if (!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(trimmed)) return undefined;
  const value = Number(trimmed);
  return Number.isFinite(value) && (allowZero ? value >= 0 : value > 0) ? value : undefined;
}

export function parseLearningRate(text: string): number | undefined {
  return decimalRate(text, false);
}

export function parseComponentLearningRate(text: string): number | null | undefined {
  return text.trim() === "" ? null : decimalRate(text, true);
}

export function learningRateInputError(base: string, components: ReadonlyArray<readonly [string, string]>): string | null {
  if (parseLearningRate(base) === undefined) return "Learning Rate must be a positive number greater than 0.";
  for (const [label, text] of components) {
    if (parseComponentLearningRate(text) === undefined) return `${label} must be zero or a positive number (leave empty to use the base learning rate).`;
  }
  return null;
}

export function usesLearningRateSchedule(settings: LearningRateSettings, name: string): boolean {
  return settings.lr_scheduler === name || Object.values(settings.lr_group_schedules ?? {}).includes(name);
}

export function hasLearningRateDecay(settings: LearningRateSettings): boolean {
  return [settings.lr_scheduler, ...Object.values(settings.lr_group_schedules ?? {})]
    .some(name => name !== "constant" && name !== "constant_with_warmup");
}

export interface LearningRatePreviewQuery {
  label: string;
  query: Record<string, string | number>;
}
export interface LearningRatePreviewCurve { label: string; preview: LrSchedulePreview }

export function learningRatePreviewQueries(settings: LearningRateSettings | undefined,
  params: Partial<TrainingRunCreateRequest>, defaults?: Partial<TrainingRunCreateRequest> | null,
  method?: string): LearningRatePreviewQuery[] {
  if (!settings || method === "relora") return [];
  const total = params.total_steps ?? defaults?.total_steps;
  const gas = params.gradient_accumulation_steps ?? defaults?.gradient_accumulation_steps;
  if (total === undefined || gas === undefined) return [];
  const { lr_scheduler, lr_group_schedules, lr_layer_decay, rewarmup_on_optimizer_reset, ...numeric } = settings;
  const labels = new Map<string, string[]>([[lr_scheduler, ["Run"]]]);
  for (const [component, schedule] of Object.entries(lr_group_schedules ?? {})) {
    labels.set(schedule, [...(labels.get(schedule) ?? []), component]);
  }
  return [...labels].map(([schedule, components]) => ({ label: components.join(", "),
    query: { ...numeric, lr_scheduler: schedule, total_steps: total, gradient_accumulation_steps: gas },
  }));
}
