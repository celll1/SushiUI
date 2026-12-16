// Pure lookup and formatting for components/media HarmonyLane and HarmonyNow.
import type { AudioHarmonyCategory, AudioHarmonyChord, AudioHarmonyKey, AudioHarmonyPivotSide } from "./api";
import { formatTimeMs } from "./audioWaveform";

export const NO_CHORD = "N";

export const isNoChord = (chord: AudioHarmonyChord): boolean => chord.label === NO_CHORD;

/** Index of the span holding `t` (start <= t < end) in spans sorted by start, or -1. */
export function harmonyIndexAt(spans: ReadonlyArray<{ start: number; end: number }>, t: number): number {
  let lo = 0;
  let hi = spans.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (spans[mid].start <= t) lo = mid + 1;
    else hi = mid - 1;
  }
  return hi >= 0 && t < spans[hi].end ? hi : -1;
}

/** Index of the first span starting after `t`, or -1. */
export function harmonyNextIndex(spans: ReadonlyArray<{ start: number; end: number }>, t: number): number {
  let lo = 0;
  let hi = spans.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (spans[mid].start <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo < spans.length ? lo : -1;
}

/** Bar lines are drawn only while neighbouring ones stay at least this far apart (CSS px). */
export const BAR_LINE_MIN_GAP_PX = 6;
const BAR_NUMBER_MIN_GAP_PX = 22;

/**
 * Bar lines (downbeat times) in view as `{x, number}` (number = 1-based bar), with `labelEvery` = 1, 4 or 0 (no
 * numbers) by how far apart the bars are; empty while they would sit closer than BAR_LINE_MIN_GAP_PX.
 */
export function visibleBarLines(
  downbeats: ReadonlyArray<number> | null | undefined,
  view: { start: number; span: number },
  width: number,
): { lines: Array<{ x: number; number: number }>; labelEvery: number } {
  if (!downbeats || downbeats.length < 2 || !(view.span > 0) || width <= 0) return { lines: [], labelEvery: 0 };
  const gap = ((downbeats[downbeats.length - 1] - downbeats[0]) / (downbeats.length - 1) / view.span) * width;
  if (gap < BAR_LINE_MIN_GAP_PX) return { lines: [], labelEvery: 0 };
  const labelEvery = gap >= BAR_NUMBER_MIN_GAP_PX ? 1 : gap * 4 >= BAR_NUMBER_MIN_GAP_PX ? 4 : 0;
  const lines: Array<{ x: number; number: number }> = [];
  downbeats.forEach((t, i) => {
    if (t >= view.start && t <= view.start + view.span) lines.push({ x: ((t - view.start) / view.span) * width, number: i + 1 });
  });
  return { lines, labelEvery };
}

/** Spans overlapping [start, start + span). */
export function visibleSpanRange(spans: ReadonlyArray<{ start: number; end: number }>, start: number, span: number): [number, number] {
  const end = start + span;
  let first = harmonyIndexAt(spans, start);
  if (first < 0) first = harmonyNextIndex(spans, start);
  if (first < 0) return [0, -1];
  let last = harmonyNextIndex(spans, end);
  last = last < 0 ? spans.length - 1 : last - 1;
  while (last >= first && spans[last].start >= end) last--;
  return [first, last];
}

const PITCH_CLASS: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

export function pitchClassOf(note: string): number | null {
  const base = PITCH_CLASS[note.charAt(0).toUpperCase()];
  if (base === undefined) return null;
  let pc = base;
  for (const ch of note.slice(1)) {
    if (ch === "♯" || ch === "#") pc += 1;
    else if (ch === "♭" || ch === "b") pc -= 1;
    else if (ch === "𝄪") pc += 2;
    else if (ch === "𝄫") pc -= 2;
  }
  return ((pc % 12) + 12) % 12;
}

/** One hue per key along the circle of fifths (neighbouring keys get neighbouring hues); minor keys darker. */
export function keyTint(key: Pick<AudioHarmonyKey, "tonic" | "mode">, alpha = 0.55): string {
  const pc = pitchClassOf(key.tonic) ?? 0;
  const hue = ((pc * 7) % 12) * 30;
  return key.mode === "minor" ? `hsla(${hue}, 45%, 34%, ${alpha})` : `hsla(${hue}, 60%, 44%, ${alpha})`;
}

/** Chord blocks take the hue of their root so repeats of a chord read alike. */
export function chordTint(chord: AudioHarmonyChord, alpha = 0.45): string {
  const pc = chord.root ? pitchClassOf(chord.root) : null;
  if (pc == null) return `rgba(107,114,128,${alpha})`;
  const hue = ((pc * 7) % 12) * 30;
  return `hsla(${hue}, 40%, 38%, ${alpha})`;
}

const ORDINAL = ["Root position", "1st inversion", "2nd inversion", "3rd inversion"];

/** "1st inversion, E in the bass (3rd)", "Bass G outside the chord", "Root position". */
export function chordBassLine(chord: AudioHarmonyChord): string | null {
  if (isNoChord(chord) || !chord.bass) return null;
  if (chord.bass_role === "outside") return `Bass ${chord.bass} outside the chord`;
  if (chord.inversion === 0) return ORDINAL[0];
  if (chord.inversion != null && chord.inversion > 0 && chord.inversion < ORDINAL.length) {
    return `${ORDINAL[chord.inversion]}, ${chord.bass} in the bass${chord.bass_role ? ` (${chord.bass_role})` : ""}`;
  }
  return `Bass ${chord.bass}`;
}

export function formatTensions(chord: AudioHarmonyChord): string | null {
  const tensions = chord.tensions ?? [];
  if (!tensions.length) return null;
  return tensions.map((t) => (t.available ? t.degree : `${t.degree} (outside the chord scale)`)).join(", ");
}

const SPECIAL_LABEL: Record<string, string> = { blackadder: "Blackadder chord", quartal: "Quartal stack" };

export const CATEGORY_LABEL: Record<AudioHarmonyCategory, string> = {
  diatonic: "Diatonic",
  modal_mixture: "Borrowed",
  secondary_dominant: "Secondary dominant",
  secondary_leading_tone: "Secondary leading-tone",
  related_two: "Related Ⅱ",
  tritone_substitute: "Tritone substitute",
  neapolitan: "Neapolitan",
  chromatic: "Chromatic",
};

/** "Ⅱ7 = Ⅴ7/Ⅴ", "Ⅳm", "♭Ⅱ = N", "Ⅲm7 (Ⅱm7/Ⅱm)"; the Roman numeral when the result carries no degree name. */
export function chordFunctionText(chord: AudioHarmonyChord): string | null {
  if (isNoChord(chord)) return null;
  if (!chord.degree) return chord.function ?? null;
  const label = chord.functional_label;
  if (!label || label === chord.degree) return chord.degree;
  return label.startsWith(chord.degree) ? label : `${chord.degree} = ${label}`;
}

/** The category badge for a chord outside the key; null for diatonic chords. */
export function chordCategoryBadge(chord: AudioHarmonyChord): string | null {
  if (!chord.category || chord.category === "diatonic") return null;
  if (chord.category === "modal_mixture") return chord.moll_dur ? "Borrowed (Moll-Dur)" : "Borrowed";
  return CATEGORY_LABEL[chord.category] ?? chord.category;
}

/** "Ⅵm7 in D major = Ⅱm7 in A major" (with the respelled chord when it differs). */
export function chordPivotText(chord: AudioHarmonyChord): string | null {
  const pivot = chord.pivot;
  if (!pivot) return null;
  const side = (s: AudioHarmonyPivotSide) =>
    `${s.functional_label} in ${s.key}${s.label !== chord.label ? ` (${s.label})` : ""}`;
  return `${side(pivot.from)} = ${side(pivot.to)}`;
}

/** [label, value] rows for a chord's detail view and tooltip; absent fields are left out. */
export function chordDetailRows(chord: AudioHarmonyChord): Array<[string, string]> {
  const rows: Array<[string, string]> = [["Time", `${formatTimeMs(chord.start)}–${formatTimeMs(chord.end)}`]];
  if (isNoChord(chord)) {
    rows.push(["Chord", "No chord"]);
    return rows;
  }
  rows.push(["Chord", chord.label]);
  if (chord.base_chord && chord.base_chord !== chord.label) rows.push(["Base chord", chord.base_chord]);
  const bass = chordBassLine(chord);
  if (bass) rows.push(["Bass", bass]);
  if (chord.special && SPECIAL_LABEL[chord.special]) rows.push(["Type", SPECIAL_LABEL[chord.special]]);
  if (chord.reading) rows.push(["Named on the bass", chord.reading]);
  if (chord.upper_structure) rows.push(["Upper structure", chord.upper_structure]);
  const tensions = formatTensions(chord);
  rows.push(["Tensions", tensions ?? "None"]);
  if (chord.available_tensions?.length) rows.push(["Available tensions", chord.available_tensions.join(", ")]);
  if (chord.chord_scale) rows.push(["Chord scale", chord.chord_scale]);
  const functionText = chordFunctionText(chord);
  if (functionText) rows.push(["Function", functionText]);
  if (chord.category) {
    let category = CATEGORY_LABEL[chord.category] ?? chord.category;
    if (chord.borrowed_from) category += ` from the ${chord.borrowed_from}`;
    if (chord.moll_dur) category += " (only the minor 6th: Moll-Dur)";
    rows.push(["Category", category]);
  }
  if (chord.also) rows.push(["Also read as", chord.also]);
  const pivot = chordPivotText(chord);
  if (pivot) rows.push(["Pivot", pivot]);
  if (chord.degree && chord.function) rows.push(["Roman numeral", chord.function]);
  if (chord.confidence != null && Number.isFinite(chord.confidence)) rows.push(["Confidence", chord.confidence.toFixed(2)]);
  return rows;
}

export const formatChordTooltip = (chord: AudioHarmonyChord): string =>
  chordDetailRows(chord).map(([label, value]) => `${label}: ${value}`).join("\n");

export const formatKeyTooltip = (key: AudioHarmonyKey): string =>
  `${key.key} (${key.scale_name}): ${key.scale.join(" ")}\n${formatTimeMs(key.start)}–${formatTimeMs(key.end)}`;

/** Upload name for POST /audio/harmony: the URL's extension, else one from the MIME type. */
export function harmonyUploadName(src: string, type: string): string {
  const path = src.startsWith("blob:") || src.startsWith("data:") ? "" : src.split(/[?#]/)[0];
  const match = /\.([A-Za-z0-9]{1,5})$/.exec(path);
  if (match) return `audio.${match[1].toLowerCase()}`;
  const subtype = type.split(";")[0].split("/")[1]?.toLowerCase() ?? "";
  const ext: Record<string, string> = {
    mpeg: "mp3", mp3: "mp3", wav: "wav", "x-wav": "wav", wave: "wav", flac: "flac", "x-flac": "flac",
    ogg: "ogg", opus: "opus", webm: "webm", mp4: "m4a", aac: "aac", "x-m4a": "m4a",
  };
  return ext[subtype] ? `audio.${ext[subtype]}` : "audio";
}
