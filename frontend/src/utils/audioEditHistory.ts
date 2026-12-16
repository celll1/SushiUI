import type { WaveformOverlay } from "@/components/media/WaveformTimeline";
import type { AudioEditHistoryEntry, AudioEditHistoryResponse, AudioEditInput, AudioEditInputKind, AudioEditRegion, AudioEditRole } from "./api";

/** "current": the item's own edit (depth 0); "all": every edit of its lineage. */
export type AudioEditScope = "current" | "all";

export const AUDIO_EDIT_MAX_ROWS = 4;
export const AUDIO_EDIT_ROW_PX = 8;
export const AUDIO_EDIT_ROW_GAP_PX = 2;
export const AUDIO_EDIT_PAD_PX = 2;
const BORDER_PX = 2;

/** "r,g,b" colours shared by the Edits lane and the waveform overlays. */
export const AUDIO_EDIT_ROLE_RGB: Record<AudioEditRole, string> = { regenerated: "245,158,11", rerendered: "34,211,238" };
const HELD_RGB = "229,231,235";
const READ_RGB = "244,114,182";
const SCORED_RGB = "229,231,235";

export interface AudioEditSpan extends AudioEditRegion {
  entry: AudioEditHistoryEntry;
}

export interface AudioEditRow {
  key: string;
  depth: number;
  /** Number of edits folded into this row; 0 for a row of one edit. */
  aggregated: number;
  entries: AudioEditHistoryEntry[];
  /** Oldest edit first, so later spans are drawn over earlier ones. */
  spans: AudioEditSpan[];
}

const hasSpan = (region: AudioEditRegion) => region.end > region.start;
const drawable = (entry: AudioEditHistoryEntry) => entry.placed && entry.regions.some(hasSpan);
const spansOf = (entry: AudioEditHistoryEntry): AudioEditSpan[] => entry.regions.filter(hasSpan).map((region) => ({ ...region, entry }));

function scoped(edits: AudioEditHistoryEntry[], scope: AudioEditScope): AudioEditHistoryEntry[] {
  const sorted = [...edits].sort((a, b) => a.depth - b.depth);
  return scope === "current" ? sorted.filter((entry) => entry.depth === 0) : sorted;
}

/** True when at least one edit has a span that can be drawn on this item's timeline. */
export function audioEditHasSpans(history: AudioEditHistoryResponse | null | undefined): boolean {
  return !!history && history.edits.some(drawable);
}

export function audioEditHasAncestors(history: AudioEditHistoryResponse | null | undefined): boolean {
  return !!history && history.edits.some((entry) => entry.depth > 0);
}

/** One row per drawable edit, newest first; past `maxRows` the last row holds all older edits. */
export function audioEditRows(edits: AudioEditHistoryEntry[], scope: AudioEditScope, maxRows = AUDIO_EDIT_MAX_ROWS): AudioEditRow[] {
  const shown = scoped(edits, scope).filter(drawable);
  const single = (entry: AudioEditHistoryEntry): AudioEditRow => ({
    key: `${entry.image_id}:${entry.depth}`, depth: entry.depth, aggregated: 0, entries: [entry], spans: spansOf(entry),
  });
  const cap = Math.max(1, Math.floor(maxRows));
  if (shown.length <= cap) return shown.map(single);
  const rest = shown.slice(cap - 1);
  return [
    ...shown.slice(0, cap - 1).map(single),
    { key: "earlier", depth: rest[0].depth, aggregated: rest.length, entries: rest, spans: [...rest].reverse().flatMap(spansOf) },
  ];
}

/** Total lane height in CSS px (border included) for `rows` rows; at least one row. */
export function audioEditLaneHeight(rows: number): number {
  const count = Math.max(1, Math.floor(rows));
  return BORDER_PX + 2 * AUDIO_EDIT_PAD_PX + count * AUDIO_EDIT_ROW_PX + (count - 1) * AUDIO_EDIT_ROW_GAP_PX;
}

export function audioEditRowTop(index: number): number {
  return AUDIO_EDIT_PAD_PX + index * (AUDIO_EDIT_ROW_PX + AUDIO_EDIT_ROW_GAP_PX);
}

/** The item's own spans (depth 0), for the tint on the waveform. */
export function audioEditCurrentRegions(edits: AudioEditHistoryEntry[]): AudioEditRegion[] {
  return edits.filter((entry) => entry.depth === 0 && entry.placed).flatMap((entry) => entry.regions.filter(hasSpan));
}

const seconds = (t: number) => t.toFixed(2);
const timeRange = (span: { start: number; end: number }) => `${seconds(span.start)}–${seconds(span.end)} s`;

/** The entry's inputs with a length; tolerates a response without `inputs`. */
export function audioEditInputs(entry: AudioEditHistoryEntry): AudioEditInput[] {
  return (Array.isArray(entry.inputs) ? entry.inputs : []).filter((input) => input.end > input.start);
}

/** Waveform overlays while `span` is hovered: its edit's spans at a stronger tint, then what that edit took in. */
export function audioEditHoverOverlays(span: AudioEditSpan): WaveformOverlay[] {
  const overlays: WaveformOverlay[] = span.entry.regions.filter(hasSpan).map((region) => ({
    start: region.start, end: region.end, style: "fill", rgb: AUDIO_EDIT_ROLE_RGB[region.role], alpha: 0.24,
  }));
  for (const input of audioEditInputs(span.entry)) {
    const { start, end } = input;
    if (input.kind === "held") overlays.push({ start, end, style: "hatch", rgb: HELD_RGB, alpha: 0.22 });
    else if (input.kind === "read") overlays.push({ start, end, style: "bar", rgb: READ_RGB, alpha: 0.9 });
    else if (input.kind === "scored") overlays.push({ start, end, style: "outline", rgb: SCORED_RGB, alpha: 0.75 });
    else {
      const blend: WaveformOverlay = { start, end, style: "gradient", rgb: AUDIO_EDIT_ROLE_RGB[span.role], alpha: 0.5 };
      if (input.direction === "to_new") blend.opaqueAt = "end";
      else if (input.direction === "to_old") blend.opaqueAt = "start";
      overlays.push(blend);
    }
  }
  return overlays;
}

const INPUT_ORDER: AudioEditInputKind[] = ["held", "read", "blend", "scored"];
const INPUT_NOTE: Record<Exclude<AudioEditInputKind, "blend">, string> = {
  held: "old audio kept fixed",
  read: "read by the language model",
  scored: "ranked the intro candidates",
};
const BLEND_NOTE = { to_new: "old to new", to_old: "new to old" } as const;

/** One line per input kind present, in the order held, read, blend, scored. */
export function audioEditInputLines(entry: AudioEditHistoryEntry): string[] {
  const inputs = audioEditInputs(entry);
  const approximate = entry.exact ? "" : " (approximate)";
  return INPUT_ORDER.flatMap((kind) => {
    const ofKind = inputs.filter((input) => input.kind === kind).sort((a, b) => a.start - b.start);
    if (ofKind.length === 0) return [];
    if (kind === "blend") {
      return [`blend ${ofKind.map((input) => `${timeRange(input)}${input.direction ? ` (${BLEND_NOTE[input.direction]})` : ""}`).join(", ")}${approximate}`];
    }
    return [`${kind} ${ofKind.map(timeRange).join(", ")} (${INPUT_NOTE[kind]})${approximate}`];
  });
}

export function formatAudioEditSpan(span: AudioEditSpan): string {
  const { entry } = span;
  return `#${entry.image_id} ${entry.operation} ${timeRange(span)} ${span.role}${entry.exact ? "" : " (approximate)"}`;
}

export function formatAudioEditSpanTooltip(span: AudioEditSpan): string {
  return [formatAudioEditSpan(span), ...audioEditInputLines(span.entry)].join("\n");
}

export function formatAudioEditRow(row: AudioEditRow): string {
  if (row.aggregated > 0) {
    return [`${row.aggregated} earlier edits:`, ...row.entries.map((entry) => `#${entry.image_id} ${entry.operation}`)].join("\n");
  }
  const entry = row.entries[0];
  const where = entry.depth === 0 ? "this item" : `${entry.depth} edit${entry.depth === 1 ? "" : "s"} earlier`;
  return `#${entry.image_id} ${entry.operation} (${where})`;
}

/** Lines for edits that have nothing to draw; their spans are never guessed. */
export function audioEditNotes(edits: AudioEditHistoryEntry[], scope: AudioEditScope): string[] {
  return scoped(edits, scope).filter((entry) => !drawable(entry)).map((entry) => {
    const reason = !entry.placed
      ? "range not placed (a later edit did not record the audio it kept)"
      : entry.recorded ? "no spans remain in this item" : "range not recorded";
    return `#${entry.image_id} ${entry.operation}: ${reason}`;
  });
}

export function audioEditLegend(history: AudioEditHistoryResponse, scope: AudioEditScope): string {
  const lines = [
    scope === "current" ? "This edit" : "All edits, newest on top",
    "Amber: regenerated. Cyan: rerendered. Striped: approximate boundaries.",
    "Pointing at a span shows on the waveform what its edit took in:",
    "hatched = held (old audio kept fixed), pink top bar = read by the language model,",
    "gradient = blend (transparent on the old-audio side), dashed outline = scored (ranked the intro candidates).",
    ...audioEditNotes(history.edits, scope),
  ];
  if (scope === "all") {
    const { origin } = history;
    if (origin?.image_id != null) lines.push(`Origin: #${origin.image_id}${origin.generation_type ? ` ${origin.generation_type}` : ""}`);
    if (!history.complete) lines.push("Lineage incomplete");
  }
  lines.push("Click a span to select it.");
  return lines.join("\n");
}

/** The selection a click on `span` sets, clamped to the item (null when nothing is left). */
export function audioEditSelection(span: AudioEditRegion, duration: number): { start: number; end: number } | null {
  const start = Math.max(0, span.start);
  const end = duration > 0 ? Math.min(span.end, duration) : span.end;
  return end > start ? { start, end } : null;
}
