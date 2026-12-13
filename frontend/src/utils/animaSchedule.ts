export interface ScheduleOption {
  value: string;
  label: string;
}

export const ANIMA_SCHEDULE_OPTIONS: ScheduleOption[] = [
  { value: "uniform", label: "Uniform (Fixed Shift)" },
  { value: "adaptive_dual", label: "Adaptive Dual (Resolution Auto)" },
];

const ADAPTIVE_DUAL_BASE_TOKENS = 4096;
const ADAPTIVE_DUAL_EXP = 0.35;
const ADAPTIVE_DUAL_MIN_SHIFT = 1.5;
const ADAPTIVE_DUAL_MAX_SHIFT = 5.5;

export function scheduleOptionsForArch(
  arch: string | null | undefined,
  scheduleTypes: Array<{ id: string; name: string }>
): ScheduleOption[] {
  if (arch === "anima") return ANIMA_SCHEDULE_OPTIONS;
  return scheduleTypes.map((s) => ({ value: s.id, label: s.name }));
}

export function normalizeScheduleValueForArch(
  arch: string | null | undefined,
  value: string | undefined
): string {
  if (arch === "anima") {
    return value === "adaptive_dual" ? "adaptive_dual" : "uniform";
  }
  return value || "uniform";
}

export function resolveAnimaEffectiveShift(
  baseShift: number,
  scheduleType: string | undefined,
  width: number | undefined,
  height: number | undefined
): number | null {
  if (!Number.isFinite(baseShift) || baseShift <= 0) return null;
  if (scheduleType !== "adaptive_dual") return baseShift;
  if (!width || !height || width < 16 || height < 16) return null;
  const tokens = Math.max(1, Math.floor(width / 16) * Math.floor(height / 16));
  const scale = Math.pow(tokens / ADAPTIVE_DUAL_BASE_TOKENS, ADAPTIVE_DUAL_EXP);
  return Math.min(ADAPTIVE_DUAL_MAX_SHIFT, Math.max(ADAPTIVE_DUAL_MIN_SHIFT, baseShift * scale));
}
