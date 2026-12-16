/** Timeline chrome inside the measured lanes body (CSS px); WaveformTimeline draws with these. */
export const TIMELINE_RULER_PX = 20;
export const TIMELINE_SCROLLBAR_PX = 10;
export const TIMELINE_BODY_GAP_PX = 6;

export const AUDIO_LANE_MIN_PX = { waveform: 64, spectrogram: 48, loudness: 32 } as const;
const AUDIO_LANE_WEIGHT = { waveform: 5, spectrogram: 3, loudness: 2 } as const;
/** Default lane heights when the player is not fitted to a container (phones, scrolling hosts). */
export const AUDIO_LANE_DEFAULT_PX = { waveform: 128, spectrogram: 96, loudness: 64 } as const;

export interface AudioLaneHeights {
  waveform: number;
  spectrogram: number;
  loudness: number;
}

/**
 * Splits a lanes body (ruler + waveform, optional spectrogram and loudness, scrollbar) of `bodyHeight` px:
 * each shown lane gets its minimum, the rest goes 5:3:2 and rounding leftovers to the waveform.
 * `edits` and `harmony` are the fixed heights of the edit-history and harmony lanes (0 or omitted = not shown);
 * they are taken off first. Below the minimums every lane keeps its minimum and the body scrolls.
 */
export function allocateAudioLaneHeights(
  bodyHeight: number,
  shown: { spectrogram: boolean; loudness: boolean; edits?: number; harmony?: number },
): AudioLaneHeights {
  const lanes = (["waveform", "spectrogram", "loudness"] as const).filter((lane) => lane === "waveform" || shown[lane]);
  const fixed = [shown.edits, shown.harmony].map((px) => Math.max(0, Math.ceil(px ?? 0))).filter((px) => px > 0);
  const items = lanes.length + 1 + fixed.length;
  const available = Math.floor(Math.max(0, bodyHeight)) - TIMELINE_RULER_PX - TIMELINE_SCROLLBAR_PX - TIMELINE_BODY_GAP_PX * (items - 1)
    - fixed.reduce((sum, px) => sum + px, 0);
  const heights: AudioLaneHeights = { waveform: 0, spectrogram: 0, loudness: 0 };
  const minimum = lanes.reduce((sum, lane) => sum + AUDIO_LANE_MIN_PX[lane], 0);
  const extra = Math.max(0, available - minimum);
  const weight = lanes.reduce((sum, lane) => sum + AUDIO_LANE_WEIGHT[lane], 0);
  let used = 0;
  for (const lane of lanes) {
    heights[lane] = AUDIO_LANE_MIN_PX[lane] + Math.floor((extra * AUDIO_LANE_WEIGHT[lane]) / weight);
    used += heights[lane];
  }
  if (extra > 0) heights.waveform += available - used;
  return heights;
}

/** Player width (CSS px) from which Analysis / Declared sit beside the lanes (leaving the lanes >= 800 px). */
export const AUDIO_INFO_SIDE_MIN_WIDTH = 1100;

export type AudioInfoPlacement = "side" | "tabs" | "none";

export function audioInfoPlacement(playerWidth: number, hasInfo: boolean): AudioInfoPlacement {
  if (!hasInfo) return "none";
  return playerWidth >= AUDIO_INFO_SIDE_MIN_WIDTH ? "side" : "tabs";
}
