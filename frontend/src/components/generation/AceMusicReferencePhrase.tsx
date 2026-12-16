"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import Button from "../common/Button";
import Input from "../common/Input";
import NumberInput from "../common/NumberInput";
import Select from "../common/Select";
import Textarea from "../common/Textarea";
import {
  buildAceMusicReferenceScore,
  mediaRequestErrorMessage,
  type AceMusicReferenceLevel,
  type AceMusicReferenceMode,
  type AceMusicReferenceScore,
} from "@/utils/api";

const optionalNumber = (text: string): number | null => {
  if (text === "") return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
};

/** The song's whole lyrics, edited, for an ACE Music edit; empty keeps the song's. */
export function AceMusicEditLyricsInput({ value, onChange }: { value: string | undefined; onChange: (value: string) => void }) {
  return (
    <div className="mt-3">
      <Textarea label="Lyrics for the edit (optional)" rows={4} value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        placeholder={"[Verse]\n...\n\n[Outro - Guitar Solo]"} />
      <p className="mt-1 mb-3 text-xs text-gray-500">
        The song&apos;s whole lyrics with your changes (section tags, words for the new music). They replace the
        song&apos;s lyrics from the edit on and stay with the result. Empty keeps the song&apos;s lyrics.
      </p>
    </div>
  );
}

/** The passage start and length an edit request sends: only with a strength above 0 (the server refuses them at 0). */
export const aceMusicReferenceStart = (strength: number | undefined, start: number | null | undefined,
  seconds?: number | null) => (strength ?? 0) > 0 ? {
    ...(start != null ? { ace_music_reference_start_sec: start } : {}),
    ...(seconds != null ? { ace_music_reference_seconds: seconds } : {}),
  } : {};

/** Optional passage start and length for an ACE Music reference strength slider. */
export function AceMusicReferenceStartInput({ value, seconds, strength, emptyMeaning, onChange, onSecondsChange }: {
  value: number | null | undefined;
  seconds: number | null | undefined;
  strength: number | undefined;
  emptyMeaning: string;
  onChange: (value: number | null) => void;
  onSecondsChange: (value: number | null) => void;
}) {
  const active = (strength ?? 0) > 0;
  return (
    <div className="mt-2">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Input type="number" label="Reference passage start (s)" min={0} step="any" placeholder={emptyMeaning}
          disabled={!active} className="disabled:opacity-50"
          value={value ?? ""} onChange={(e) => {
            const v = optionalNumber(e.target.value);
            onChange(v != null && v >= 0 ? v : null);
          }} />
        <Input type="number" label="Reference length (s)" min={0} step="any" placeholder="Every new frame"
          disabled={!active} className="disabled:opacity-50"
          value={seconds ?? ""} onChange={(e) => {
            const v = optionalNumber(e.target.value);
            onSecondsChange(v != null && v > 0 ? v : null);
          }} />
      </div>
      <p className="mt-1 text-xs text-gray-500">
        {active
          ? "A passage start pulls toward this song's passage from there (same key only; try strength 8-12). A length "
            + "pulls only the first seconds of new frames, for example to keep the notes across the cut."
          : "Set a reference strength above 0 to use a passage or a length."}
      </p>
    </div>
  );
}

type Source = "gallery" | "recording";
type Range = [number | null, number | null];

const describe = (r: AceMusicReferenceScore): string => {
  const t = r.transposition_semitones;
  const span = r.edit_end_sec != null
    ? `${r.edit_start_sec.toFixed(2)}-${r.edit_end_sec.toFixed(2)} s` : `${r.edit_start_sec.toFixed(2)} s`;
  return `${r.reference_bars} bar${r.reference_bars === 1 ? "" : "s"} from bar ${r.bar + 1} (${span}) in ${r.melody_voice}, `
    + `written in ${r.written_key} (song ${r.target_key}), `
    + (t ? `transposed ${t > 0 ? "+" : ""}${t} semitones.` : "not transposed.");
};

export default function AceMusicReferencePhrase({ mode, targetAudio, defaultAtSec, onBuilt }: {
  mode: AceMusicReferenceMode;
  /** The song file the panel sends to the edit (the gallery's bytes). */
  targetAudio: File | null;
  /** The panel's edit start; "Place at" follows it until edited. */
  defaultAtSec: number | null;
  onBuilt: (result: AceMusicReferenceScore) => void;
}) {
  const [open, setOpen] = useState(false);
  const [source, setSource] = useState<Source>("gallery");
  const [sourceImageId, setSourceImageId] = useState<number | null>(null);
  const [sourceRange, setSourceRange] = useState<Range>([null, null]);
  const [recording, setRecording] = useState<File | null>(null);
  const [recordingBpm, setRecordingBpm] = useState<number | null>(null);
  const [trim, setTrim] = useState<Range>([null, null]);
  // Initial values mirror ACE_MUSIC_REFERENCE_DEFAULTS; always sent explicitly.
  const [level, setLevel] = useState<AceMusicReferenceLevel>("melody");
  const [transpose, setTranspose] = useState(true);
  const [atOverride, setAtOverride] = useState<number | null>(null);
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [built, setBuilt] = useState<{ result: AceMusicReferenceScore; target: File; mode: AceMusicReferenceMode } | null>(null);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);
  // A result built for another song or edit must not land in the panel.
  useEffect(() => { controller.current?.abort(); }, [mode, targetAudio]);

  const fromRecording = source === "recording";
  const effectiveLevel: AceMusicReferenceLevel = fromRecording && level === "chords" ? "melody" : level;
  const atSec = atOverride ?? defaultAtSec ?? 0;
  const missing = !targetAudio ? "Load an ACE Music song from the gallery first."
    : fromRecording ? (recording ? null : "Choose a recording.")
      : sourceImageId == null ? "Enter the gallery id of the source song." : null;

  const build = async () => {
    if (missing || !targetAudio) return;
    controller.current?.abort();
    const ctrl = new AbortController();
    controller.current = ctrl;
    setBuilding(true);
    setError(null);
    try {
      const result = await buildAceMusicReferenceScore({
        target_audio: targetAudio, at_sec: atSec, mode, level: effectiveLevel, transpose,
        ...(fromRecording
          ? { reference_audio: recording, reference_bpm: recordingBpm, source_start_sec: trim[0], source_end_sec: trim[1] }
          : { source_image_id: sourceImageId, source_start_sec: sourceRange[0], source_end_sec: sourceRange[1] }),
      }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      setBuilt({ result, target: targetAudio, mode });
      setAtOverride(null);
      onBuilt(result);
    } catch (err) {
      if (!ctrl.signal.aborted) setError(await mediaRequestErrorMessage(err));
    } finally {
      if (controller.current === ctrl) {
        controller.current = null;
        setBuilding(false);
      }
    }
  };

  const shown = built && built.target === targetAudio && built.mode === mode ? built.result : null;
  const rangeInputs = (range: Range, set: (r: Range) => void, startLabel: string, endLabel: string) => (
    <>
      <Input type="number" label={startLabel} min={0} step="any" placeholder="0"
        value={range[0] ?? ""} onChange={(e) => set([optionalNumber(e.target.value), range[1]])} />
      <Input type="number" label={endLabel} min={0} step="any" placeholder="End"
        value={range[1] ?? ""} onChange={(e) => set([range[0], optionalNumber(e.target.value)])} />
    </>
  );

  return (
    <div className="mt-3 rounded-md border border-gray-700">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-1 px-3 py-2 text-left text-sm font-medium text-gray-300 hover:text-white">
        {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
        Reference phrase
      </button>
      <div className={open ? "space-y-3 border-t border-gray-700 p-3" : "hidden"}>
        <p className="text-xs text-gray-500">
          {mode === "replace"
            ? "Writes a phrase into this song's score over as many bars from the bar nearest \"Place at\", puts the score in the Score field and sets the edit range to those bars."
            : "Ends this song's score with a phrase at the bar nearest \"Place at\", puts the score in the Score field and sets the extend point there."}
        </p>
        <Select label="Phrase source" value={source} onChange={(e) => setSource(e.target.value as Source)}
          options={[{ value: "gallery", label: "Gallery song (stored score)" },
            { value: "recording", label: "Recording (one sung or played line)" }]} />
        {fromRecording ? (
          <>
            <label className="block text-xs font-medium text-gray-400">
              Recording
              <input type="file" accept="audio/*" onChange={(e) => setRecording(e.target.files?.[0] ?? null)}
                className="mt-1 block w-full text-xs text-gray-300 file:mr-2 file:rounded-md file:border file:border-gray-700 file:bg-gray-800 file:px-2 file:py-1 file:text-gray-200" />
            </label>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <Input type="number" label="BPM (blank = song tempo)" min={20} max={400} step="any"
                value={recordingBpm ?? ""} onChange={(e) => setRecordingBpm(optionalNumber(e.target.value))} />
              {rangeInputs(trim, setTrim, "Trim start (s)", "Trim end (s)")}
            </div>
          </>
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <Input type="number" label="Gallery id" min={1} step={1}
              value={sourceImageId ?? ""} onChange={(e) => {
                const v = optionalNumber(e.target.value);
                setSourceImageId(v != null && Number.isInteger(v) && v > 0 ? v : null);
              }} />
            {rangeInputs(sourceRange, setSourceRange, "Phrase start (s)", "Phrase end (s)")}
          </div>
        )}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Select label="Level" value={effectiveLevel} onChange={(e) => setLevel(e.target.value as AceMusicReferenceLevel)}
            options={[
              { value: "melody", label: "Melody" },
              { value: "skeleton", label: "Skeleton (looser)" },
              { value: "full", label: "Melody + chords" },
              { value: "chords", label: "Chords only", disabled: fromRecording },
            ]} />
          <label className="block text-xs font-medium text-gray-400">
            Place at (s)
            <NumberInput label="Place at (s)" value={atSec} onCommit={setAtOverride} min={0} step="any" parse="float"
              className="mt-1 w-full" />
          </label>
        </div>
        <label className="flex items-center gap-2 text-sm text-gray-300">
          <input type="checkbox" checked={transpose} onChange={(e) => setTranspose(e.target.checked)} />
          Transpose to the song&apos;s key
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" size="sm" onClick={build} disabled={building || missing != null}>
            {building ? "Building..." : "Build score"}
          </Button>
          {missing && <span className="text-xs text-gray-500">{missing}</span>}
        </div>
        {error && <p className="text-xs text-red-400 break-words">{error}</p>}
        {shown && (
          <div className="text-xs text-gray-300">
            <p>{describe(shown)}</p>
            {shown.warnings.map((w, i) => <p key={i} className="text-amber-400">{w}</p>)}
          </div>
        )}
      </div>
    </div>
  );
}
