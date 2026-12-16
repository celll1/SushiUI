"use client";

import Input from "../common/Input";
import Select from "../common/Select";
import Slider from "../common/Slider";
import { ACE_MUSIC_GUIDE_KEYS, type Aud2AudParams } from "@/utils/api";

type AceMusicGuideParams = Pick<Aud2AudParams, (typeof ACE_MUSIC_GUIDE_KEYS)[number] | "ace_music_render_mode">;

/** Start, length and song of the guide: only with a strength above 0 (the server refuses them at 0). */
export const aceMusicGuideOptional = (params: AceMusicGuideParams) => {
  if ((params.ace_music_guide_strength ?? 0) <= 0) return {};
  return {
    ...(params.ace_music_guide_start_sec != null ? { ace_music_guide_start_sec: params.ace_music_guide_start_sec } : {}),
    ...(params.ace_music_guide_seconds != null ? { ace_music_guide_seconds: params.ace_music_guide_seconds } : {}),
    ...(params.ace_music_guide_image_id != null ? { ace_music_guide_image_id: params.ace_music_guide_image_id } : {}),
  };
};

const parsed = (text: string, valid: (v: number) => boolean): number | null => {
  if (text === "") return null;
  const value = Number(text);
  return Number.isFinite(value) && valid(value) ? value : null;
};

export function AceMusicGuideControls<T extends AceMusicGuideParams>({ params, defaults, onChange, emptyStartMeaning, note }: {
  params: T;
  defaults: AceMusicGuideParams;
  onChange: (params: T) => void;
  /** Placeholder of the empty passage start. */
  emptyStartMeaning: string;
  /** Extra help sentence for the panel's edit. */
  note?: string;
}) {
  const strength = params.ace_music_guide_strength ?? defaults.ace_music_guide_strength ?? 0;
  const active = strength > 0;
  return (
    <div className="mt-3 rounded-md border border-gray-700 p-3">
      <p className="text-sm font-medium text-gray-300 mb-2">DiT rendering and guide</p>
      <Select label="DiT render for the new audio" value={params.ace_music_render_mode ?? defaults.ace_music_render_mode ?? "whole"}
        onChange={(e) => onChange({ ...params, ace_music_render_mode: e.target.value as "windowed" | "whole" })}
        options={[{ value: "whole", label: "Whole song as context (one pass)" },
          { value: "windowed", label: "Windowed (release recipe, 10.24 s locked before each window)" }]} />
      <div className="mt-2" />
      <Slider label="Guide strength (0 = off)" min={0} max={1} step={0.05} value={strength}
        onChange={(e) => onChange({ ...params, ace_music_guide_strength: parseFloat(e.target.value) })} />
      <Slider label="Guide span (share of the denoising from noise)" min={0.05} max={1} step={0.05}
        value={params.ace_music_guide_span ?? defaults.ace_music_guide_span ?? 0.3}
        onChange={(e) => onChange({ ...params, ace_music_guide_span: parseFloat(e.target.value) })} className="mt-2" />
      <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Input type="number" label="Passage start (s)" min={0} step="any" placeholder={emptyStartMeaning}
          disabled={!active} className="disabled:opacity-50" value={params.ace_music_guide_start_sec ?? ""}
          onChange={(e) => onChange({ ...params, ace_music_guide_start_sec: parsed(e.target.value, (v) => v >= 0) })} />
        <Input type="number" label="Length (s)" min={0} step="any" placeholder="While the passage lasts"
          disabled={!active} className="disabled:opacity-50" value={params.ace_music_guide_seconds ?? ""}
          onChange={(e) => onChange({ ...params, ace_music_guide_seconds: parsed(e.target.value, (v) => v > 0) })} />
        <Input type="number" label="Guide song gallery id" min={1} step={1} placeholder="This song"
          disabled={!active} className="disabled:opacity-50" value={params.ace_music_guide_image_id ?? ""}
          onChange={(e) => onChange({ ...params,
            ace_music_guide_image_id: parsed(e.target.value, (v) => Number.isInteger(v) && v > 0) })} />
      </div>
      <p className="mt-2 text-xs text-gray-500">
        Pulls the new audio toward a song&apos;s own rendering early in the denoising (0 = off). Empty start = the
        same times in this song; empty song id = this song.{note ? ` ${note}` : ""}
      </p>
    </div>
  );
}
