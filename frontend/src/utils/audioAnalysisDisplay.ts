// Pure mapping/formatting for components/media SpectrogramLane, LoudnessLane and AnalysisSummary.

export const MISSING_VALUE = "—";

export function formatLevel(value: number | null | undefined, unit: string, digits = 1): string {
  return value != null && Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : MISSING_VALUE;
}

export function formatHz(hz: number): string {
  if (hz >= 1000) {
    const k = hz / 1000;
    return `${Number.isInteger(k) ? k : k.toFixed(1)} kHz`;
  }
  return `${Math.round(hz)} Hz`;
}

export function channelLabel(index: number, count: number): string {
  if (count === 2) return index === 0 ? "L" : "R";
  return count === 1 ? "Mono" : `Ch ${index + 1}`;
}

/** Log scale needs a positive lower bound; 1 Hz stands in for 0. */
export function frequencyBounds(minFreq: number, maxFreq: number, scale: "log" | "linear"): { min: number; max: number } {
  const min = scale === "log" ? Math.max(1, minFreq) : Math.max(0, minFreq);
  return { min, max: Math.max(min + 1, maxFreq) };
}

/** Y of `hz` in a lane of `height` px with low frequencies at the bottom. */
export function frequencyToY(hz: number, minFreq: number, maxFreq: number, scale: "log" | "linear", height: number): number {
  const { min, max } = frequencyBounds(minFreq, maxFreq, scale);
  const fraction = scale === "log"
    ? (Math.log(Math.max(hz, min)) - Math.log(min)) / (Math.log(max) - Math.log(min))
    : (hz - min) / (max - min);
  return height * (1 - fraction);
}

const LOG_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000];
const LINEAR_STEPS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000];

export function frequencyAxisTicks(
  minFreq: number,
  maxFreq: number,
  scale: "log" | "linear",
  height: number,
  minSpacingPx = 14,
): Array<{ hz: number; y: number; label: string }> {
  const { min, max } = frequencyBounds(minFreq, maxFreq, scale);
  let candidates: number[];
  if (scale === "log") {
    candidates = LOG_TICKS.filter((hz) => hz >= min && hz <= max);
  } else {
    const maxTicks = Math.max(1, Math.floor(height / minSpacingPx));
    const step = LINEAR_STEPS.find((s) => (max - min) / s <= maxTicks) ?? LINEAR_STEPS[LINEAR_STEPS.length - 1];
    candidates = [];
    for (let hz = Math.ceil(min / step) * step; hz <= max; hz += step) candidates.push(hz);
  }
  const ticks: Array<{ hz: number; y: number; label: string }> = [];
  for (const hz of candidates) {
    const y = frequencyToY(hz, min, max, scale, height);
    if (ticks.length && Math.abs(ticks[ticks.length - 1].y - y) < minSpacingPx) continue;
    ticks.push({ hz, y, label: formatHz(hz) });
  }
  return ticks;
}

export interface SpectrogramRequestDefaults {
  start: number;
  end: number | null;
  spectrogram_width: number;
  spectrogram_height: number;
  spectrogram_scale: "log" | "linear";
  spectrogram_min_freq: number;
  spectrogram_max_freq: number | null;
}

export interface SpectrogramRequestPlan {
  query: { start: number; end?: number; width: number; height: number; scale: "log" | "linear"; min_freq: number; max_freq?: number };
  /** Time span the image covers. */
  start: number;
  end: number;
  axis: { scale: "log" | "linear"; minFreq: number; maxFreq: number };
  fullSpan: boolean;
}

// Tolerance for treating a fitted view as the whole clip.
const FULL_SPAN_EPSILON = 1e-6;

/**
 * The full-span view requests exactly the schema defaults (the one rendering
 * the backend persists, stretched by CSS); zoomed views request the lane's
 * device-pixel size within `limits`.
 */
export function planSpectrogramRequest(
  view: { start: number; span: number },
  duration: number,
  lane: { width: number; height: number; dpr: number },
  defaults: SpectrogramRequestDefaults,
  limits: { max_spectrogram_width: number; max_spectrogram_height: number },
  nyquist: number,
): SpectrogramRequestPlan | null {
  if (!(view.span > 0) || !(lane.width > 0) || !(lane.height > 0)) return null;
  const scale = defaults.spectrogram_scale;
  const minFreq = defaults.spectrogram_min_freq;
  const maxFreq = defaults.spectrogram_max_freq ?? undefined;
  const axis = { scale, minFreq, maxFreq: maxFreq ?? nyquist };
  const fullSpan = duration > 0 && view.start <= FULL_SPAN_EPSILON && view.start + view.span >= duration - FULL_SPAN_EPSILON;
  if (fullSpan) {
    return {
      query: { start: defaults.start, end: defaults.end ?? undefined, width: defaults.spectrogram_width,
        height: defaults.spectrogram_height, scale, min_freq: minFreq, max_freq: maxFreq },
      start: defaults.start,
      end: defaults.end ?? duration,
      axis,
      fullSpan,
    };
  }
  const start = Math.round(view.start * 1e6) / 1e6;
  const end = Math.round((view.start + view.span) * 1e6) / 1e6;
  return {
    query: {
      start, end,
      width: Math.min(limits.max_spectrogram_width, Math.max(1, Math.round(lane.width * lane.dpr))),
      height: Math.min(limits.max_spectrogram_height, Math.max(1, Math.round(lane.height * lane.dpr))),
      scale, min_freq: minFreq, max_freq: maxFreq,
    },
    start,
    end,
    axis,
    fullSpan,
  };
}

/** Y of a dB value in [floor, ceiling] (values outside are clamped). */
export function levelToY(db: number, floor: number, ceiling: number, height: number): number {
  const fraction = (Math.min(Math.max(db, floor), ceiling) - floor) / (ceiling - floor);
  return height * (1 - fraction);
}

/** Time of short-term value `index`: its window is centred on index·hop (§2 contract). */
export function shortTermBlockTime(index: number, hopSeconds: number): number {
  return index * hopSeconds;
}

/** Index span of short-term values whose times fall in the view, one value of margin each side. */
export function shortTermIndexRange(viewStart: number, viewSpan: number, hopSeconds: number, count: number): [number, number] {
  if (!(hopSeconds > 0) || count <= 0) return [0, -1];
  return [Math.max(0, Math.floor(viewStart / hopSeconds) - 1), Math.min(count - 1, Math.ceil((viewStart + viewSpan) / hopSeconds) + 1)];
}

export interface DeclaredAudioField {
  label: string;
  value: string;
  /** Where the value was declared: "ACE Music plan", "ACE-Step request", ... */
  source: string;
}

const declaredText = (value: unknown): string | null => {
  if (value == null || value === "" || typeof value === "object") return null;
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : null;
  return String(value).trim() || null;
};

/** Values the generation declared (not measured): the ACE Music plan's metadata, ACE-Step's request fields, lyrics. */
export function declaredAudioFields(parameters: Record<string, unknown> | null | undefined): { fields: DeclaredAudioField[]; lyrics: string | null } {
  const p = parameters ?? {};
  const fields: DeclaredAudioField[] = [];
  const add = (label: string, raw: unknown, source: string, unit = "") => {
    const text = declaredText(raw);
    if (text != null) fields.push({ label, value: unit ? `${text} ${unit}` : text, source });
  };
  const plan = p.ace_music_metadata;
  if (plan && typeof plan === "object" && !Array.isArray(plan)) {
    const m = plan as Record<string, unknown>;
    const source = "ACE Music plan";
    add("BPM", m.bpm, source);
    add("Key", m.keyscale, source);
    add("Time signature", m.timesignature, source);
    add("Language", m.language, source);
    add("Duration", m.duration, source, "s");
  }
  const request = "ACE-Step request";
  add("BPM", p.bpm, request);
  add("Key", p.key_scale, request);
  add("Time signature", p.time_signature, request);
  add("Vocal language", p.vocal_language, request);
  const lyrics = typeof p.lyrics === "string" && p.lyrics.trim() ? p.lyrics : null;
  return { fields, lyrics };
}
