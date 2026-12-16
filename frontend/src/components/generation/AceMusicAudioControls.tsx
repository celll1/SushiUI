"use client";

import Card from "../common/Card";
import Input from "../common/Input";
import NumberInput from "../common/NumberInput";
import Select from "../common/Select";
import Textarea from "../common/Textarea";
import { AceMusicParams, GenerationParams, Txt2AudParams } from "@/utils/api";

type Props<T extends GenerationParams> = {
  params: T;
  defaults: Partial<Txt2AudParams>;
  onChange: (params: T) => void;
};

// The lyric languages the ACE Music DiT was trained with (release conditions.py).
const LANGUAGES = ["en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi",
  "ar", "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr", "pa",
  "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt", "kk", "is", "ur", "la"];

export function AceMusicAttribution({ className = "" }: { className?: string }) {
  return (
    <p className={`text-xs text-gray-300 ${className}`}>
      Model:{" "}
      <a href="https://acemusic.ai" target="_blank" rel="noopener noreferrer"
        className="text-blue-300 underline hover:text-blue-200">ACE Music</a>{" "}
      V1 Flash (ACE Music v1 Flash Community License)
    </p>
  );
}

/** Ending controls of the ACE Music edits (retake, extend); omitted values resolve from the server overlay. */
export function AceMusicEndingControls<T extends AceMusicParams>({ params, defaults, onChange, allowanceLabel }: {
  params: T;
  defaults: AceMusicParams;
  onChange: (params: T) => void;
  allowanceLabel: string;
}) {
  return (
    <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-4">
      <label className="block text-xs font-medium text-gray-400">
        {allowanceLabel}
        <NumberInput label="End allowance (seconds)"
          value={params.ace_music_end_allowance_sec ?? defaults.ace_music_end_allowance_sec ?? 0}
          onCommit={(v) => onChange({ ...params, ace_music_end_allowance_sec: v })} min={0} max={60} step="any"
          parse="float" className="mt-1 w-full" />
      </label>
      <label className="block text-xs font-medium text-gray-400">
        End fade when the token budget or context limit stops the new music (seconds, 0 = off)
        <NumberInput label="End fade (seconds)" value={params.ace_music_end_fade_sec ?? defaults.ace_music_end_fade_sec ?? 0}
          onCommit={(v) => onChange({ ...params, ace_music_end_fade_sec: v })} min={0} max={10} step="any"
          parse="float" className="mt-1 w-full" />
      </label>
    </div>
  );
}

export default function AceMusicAudioControls<T extends GenerationParams>({ params, defaults, onChange }: Props<T>) {
  const value = <K extends keyof Txt2AudParams>(key: K) => (params as Txt2AudParams)[key] ?? defaults[key];
  const set = (update: Partial<Txt2AudParams>) => onChange({ ...params, ...update });
  const optionalNumber = (text: string) => (text === "" ? null : Number(text));
  const sampling = [
    ["temperature", "Music temperature", 0.05, 2, "float"],
    ["top_k", "Music top-k", 1, 1000, "int"],
    ["top_p", "Music top-p", 0.01, 1, "float"],
    ["repetition_penalty", "Music repetition penalty", 1, 2, "float"],
    ["ace_music_penalty_window", "Penalty window (tokens, 0 = off)", 0, 100, "int"],
  ] as const;
  const autoDuration = Boolean(value("ace_music_auto_duration"));
  return (
    <Card title="Audio Settings (ACE Music V1 Flash)">
      <AceMusicAttribution className="mb-3" />
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <label className="block text-xs font-medium text-gray-400">
          {autoDuration ? "Maximum duration (seconds)" : "Duration (seconds)"}
          <NumberInput label="Duration (seconds)" value={value("audio_duration") as number}
            onCommit={(v) => set({ audio_duration: v })} min={0.08} max={600} step="any" parse="float"
            className="mt-1 w-full" />
        </label>
        <label className="flex items-center gap-2 text-sm text-gray-300 sm:mt-5">
          <input type="checkbox" checked={autoDuration}
            onChange={(e) => set({ ace_music_auto_duration: e.target.checked })} />
          Plan chooses the length (30 s minimum, never above the maximum)
        </label>
        <label className="block text-xs font-medium text-gray-400">
          {autoDuration ? "End allowance (fixed duration only; the maximum is kept)"
            : "End allowance (seconds past the duration, 0 = release budget)"}
          <NumberInput label="End allowance (seconds)" value={value("ace_music_end_allowance_sec") as number}
            onCommit={(v) => set({ ace_music_end_allowance_sec: v })} min={0} max={60} step="any" parse="float"
            disabled={autoDuration} className="mt-1 w-full" />
        </label>
        <label className="block text-xs font-medium text-gray-400">
          End fade when the budget stops the song (seconds, 0 = off)
          <NumberInput label="End fade (seconds)" value={value("ace_music_end_fade_sec") as number}
            onCommit={(v) => set({ ace_music_end_fade_sec: v })} min={0} max={10} step="any" parse="float"
            className="mt-1 w-full" />
        </label>
        <label className="block text-xs font-medium text-gray-400">
          Silence held before the song while rendering (seconds, 0 = off)
          <NumberInput label="Silence before (seconds)" value={value("ace_music_head_silence_sec") as number}
            onCommit={(v) => set({ ace_music_head_silence_sec: v })} min={0} max={2} step="any" parse="float"
            className="mt-1 w-full" />
        </label>
        <label className="block text-xs font-medium text-gray-400">
          Silence held after the song while rendering (seconds, 0 = off)
          <NumberInput label="Silence after (seconds)" value={value("ace_music_tail_silence_sec") as number}
            onCommit={(v) => set({ ace_music_tail_silence_sec: v })} min={0} max={2} step="any" parse="float"
            className="mt-1 w-full" />
        </label>
        <Input type="number" label="BPM (blank = plan chooses)" min={0.08} max={300} step="any"
          value={value("ace_music_bpm") ?? ""} onChange={(e) => set({ ace_music_bpm: optionalNumber(e.target.value) })} />
        <Input label="Key (blank = plan chooses)" placeholder="C major, B♭ minor"
          value={value("ace_music_keyscale") ?? ""} onChange={(e) => set({ ace_music_keyscale: e.target.value })} />
        <Input label="Time signature numerator (blank = plan chooses)" placeholder="4"
          value={value("ace_music_timesignature") ?? ""}
          onChange={(e) => set({ ace_music_timesignature: e.target.value })} />
        <Select label="Lyrics language" value={value("ace_music_language") ?? ""}
          onChange={(e) => set({ ace_music_language: e.target.value })}
          options={[{ value: "", label: "From the plan" }, ...LANGUAGES.map((code) => ({ value: code, label: code }))]} />
      </div>
      <p className="mt-2 text-xs text-gray-500">
        With a fixed duration the language model may write music tokens up to the duration plus the end allowance (600 s
        in total at most); the plan keeps the duration. A song the token budget or the context limit stops, rather than
        the model, gets the end fade. Every song starts with a 5 ms fade-in. Songs with lyrics need a lyrics language unless py3langid is installed on the server.
        Silence before / after: that many seconds of silence are held fixed next to the first / last music frame while
        the DiT renders and the decoder decodes, as kept audio is in an outpaint; the saved song keeps its length, and
        its edits reuse the values.
      </p>
      <label className="my-3 flex items-center gap-2 text-sm text-gray-300">
        <input type="checkbox" checked={Boolean(value("ace_music_abc"))}
          onChange={(e) => set({ ace_music_abc: e.target.checked })} />
        Write an ABC score before the music tokens
      </label>
      <Textarea label="Given ABC score (optional, cover)" rows={4} value={value("ace_music_score") ?? ""}
        onChange={(e) => set({ ace_music_score: e.target.value })}
        placeholder={"X:1\nM:4/4\nQ:1/4=120\nK:C\nC2 E2 G2 c2|"} />
      <p className="mt-1 mb-3 text-xs text-gray-500">
        A given score replaces the generated one and supplies key, metre and tempo unless they are set above.
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {sampling.map(([key, label, min, max, parse]) => (
          <label key={key} className="block text-xs font-medium text-gray-400">
            {label}
            <NumberInput label={label} value={value(key) as number} onCommit={(v) => set({ [key]: v })}
              min={min} max={max} parse={parse} step={parse === "int" ? 1 : "any"} className="mt-1 w-full" />
          </label>
        ))}
        <Select label="Language-model loop depth" value={String(value("ace_music_loop_depth"))}
          onChange={(e) => set({ ace_music_loop_depth: Number(e.target.value) as 1 | 2 | 3 })}
          options={[{ value: "1", label: "1" }, { value: "2", label: "2 (release default)" }, { value: "3", label: "3" }]} />
        <Select label="DiT sampler" value={value("ace_music_sampler") as string}
          onChange={(e) => set({ ace_music_sampler: e.target.value as Txt2AudParams["ace_music_sampler"], ace_music_steps: null })}
          options={[{ value: "midpoint", label: "Midpoint (2 forwards per step)" }, { value: "ab3", label: "AB3" },
            { value: "euler16", label: "Euler 16" }, { value: "euler50", label: "Euler 50" }, { value: "euler", label: "Euler" }]} />
        <Input type="number" label="DiT steps (blank = sampler default)" min={1} max={100} step={1}
          value={value("ace_music_steps") ?? ""} onChange={(e) => set({ ace_music_steps: optionalNumber(e.target.value) })} />
        <Select label="DiT render" value={value("ace_music_render_mode") as string}
          onChange={(e) => set({ ace_music_render_mode: e.target.value as "windowed" | "whole" })}
          options={[{ value: "windowed", label: "Windowed (768 frames, 256 overlap)" },
            { value: "whole", label: "Whole song in one pass" }]} />
        <Select label="Window seam redo (frames)" value={String(value("ace_music_redo"))}
          onChange={(e) => set({ ace_music_redo: Number(e.target.value) as 12 | 16 | 32 })}
          options={[{ value: "12", label: "12" }, { value: "16", label: "16" }, { value: "32", label: "32" }]} />
        <Input type="number" label="Seed" value={params.seed}
          onChange={(e) => { if (e.target.value !== "") onChange({ ...params, seed: Number(e.target.value) }); }} />
      </div>
      <label className="mt-3 flex items-center gap-2 text-sm text-gray-300">
        <input type="checkbox" checked={Boolean(value("ace_music_decoder_half"))}
          onChange={(e) => set({ ace_music_decoder_half: e.target.checked })} />
        Run the audio decoder in float16
      </label>
      <label className="mt-2 flex items-center gap-2 text-sm text-gray-300">
        <input type="checkbox" checked={Boolean(value("ace_music_listening_master"))}
          onChange={(e) => set({ ace_music_listening_master: e.target.checked })} />
        Listening master (release export: -16 LUFS gain, soft knee on the 4x-oversampled signal, samples clipped to
        ±1; inter-sample peaks can exceed 0 dBTP)
      </label>
      <label className="mt-2 flex items-center gap-2 text-sm text-gray-300">
        <input type="checkbox" checked={Boolean(value("keep_models_hot"))}
          onChange={(e) => set({ keep_models_hot: e.target.checked })} />
        Keep models on the GPU between generations (about 10 GB)
      </label>
      <p className="text-xs text-gray-500 mt-2">
        The DiT runs without guidance, as in the release recipe. The plan, score, music tokens and latents are saved next
        to the audio.
      </p>
    </Card>
  );
}
