"use client";

import { Pause, Play, Repeat, Square, Volume2, VolumeX } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import Select from "@/components/common/Select";
import { formatTimeMs } from "@/utils/audioWaveform";
import { PLAYBACK_RATE_CHOICES, type TransportRange, frameAt, lastFrameIndex, normalizeLoopRange } from "@/utils/mediaTransport";
import { formatTimecode } from "@/utils/timecode";
import type { MediaTransport } from "./useMediaTransport";

export interface VolumeControlProps {
  transport: MediaTransport;
  disabled?: boolean;
  className?: string;
}

export function VolumeControl({ transport, disabled = false, className }: VolumeControlProps) {
  const silent = transport.muted || transport.volume === 0;
  return (
    <span className={cn("inline-flex items-center gap-1", className)}>
      <Button
        size="xs"
        variant="secondary"
        onClick={() => transport.setMuted(!transport.muted)}
        disabled={disabled}
        aria-pressed={transport.muted}
        title={transport.muted ? "Unmute" : "Mute"}
      >
        {silent ? <VolumeX className="h-3 w-3" /> : <Volume2 className="h-3 w-3" />}
      </Button>
      <input
        type="range"
        min={0}
        max={1}
        step={0.01}
        value={transport.muted ? 0 : transport.volume}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          transport.setVolume(v);
          if (transport.muted && v > 0) transport.setMuted(false);
        }}
        disabled={disabled}
        aria-label="Volume"
        title={`Volume ${Math.round((transport.muted ? 0 : transport.volume) * 100)}%`}
        className="h-1 w-20 cursor-pointer accent-violet-500 disabled:cursor-not-allowed"
      />
    </span>
  );
}

/** "HH:MM:SS:FF · frame N" for video, "mm:ss.mmm" for audio. */
export function formatTransportTime(seconds: number, mediaKind: "audio" | "video", fps: number | null): string {
  if (mediaKind === "video" && fps) return `${formatTimecode(seconds, fps)} · frame ${frameAt(seconds, fps)}`;
  return formatTimeMs(seconds);
}

export interface TransportBarProps {
  transport: MediaTransport;
  mediaKind?: "audio" | "video";
  /** Enables "Play selection" and becomes the loop range when loop is switched on. */
  selection?: TransportRange | null;
  onPlaySelection?: () => void;
  /** Defaults to transport.stop(selection start or 0). */
  onStop?: () => void;
  showLoop?: boolean;
  disabled?: boolean;
  className?: string;
}

export default function TransportBar({
  transport,
  mediaKind = "audio",
  selection = null,
  onPlaySelection,
  onStop,
  showLoop = true,
  disabled = false,
  className,
}: TransportBarProps) {
  const range = normalizeLoopRange(selection, transport.duration);
  const fps = transport.fps;
  const ready = !disabled && transport.duration > 0;

  const playSelection = () => {
    if (onPlaySelection) return onPlaySelection();
    if (!range) return;
    transport.setLoopRange(range);
    transport.playRange(range);
  };
  const stop = () => (onStop ? onStop() : transport.stop(range?.start ?? 0));
  const toggleLoop = () => {
    if (!transport.loop) transport.setLoopRange(range);
    transport.setLoop(!transport.loop);
  };

  const totalFrames = mediaKind === "video" && fps ? lastFrameIndex(transport.duration, fps) : null;

  return (
    <div className={cn("flex flex-wrap items-center gap-1.5", className)}>
      <Button
        size="xs"
        variant={transport.playing ? "primary" : "secondary"}
        onClick={transport.toggle}
        disabled={!ready}
        title={transport.playing ? "Pause" : "Play"}
        aria-pressed={transport.playing}
      >
        {transport.playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
      </Button>
      <Button
        size="xs"
        variant="secondary"
        onClick={stop}
        disabled={!ready}
        title={onStop ? "Stop playback" : range ? "Stop and return to the selection start" : "Stop and return to the beginning"}
      >
        <Square className="h-3 w-3" />
      </Button>
      {(range || onPlaySelection) && (
        <Button size="xs" variant="secondary" onClick={playSelection} disabled={!ready || !range} title="Play the selected range">
          <span className="inline-flex items-center gap-1"><Play className="h-3 w-3" />Selection</span>
        </Button>
      )}
      {showLoop && (
        <Button
          size="xs"
          variant={transport.loop ? "primary" : "secondary"}
          onClick={toggleLoop}
          disabled={!ready}
          aria-pressed={transport.loop}
          title={range ? "Loop the selected range" : "Loop the whole clip"}
        >
          <span className="inline-flex items-center gap-1"><Repeat className="h-3 w-3" />Loop</span>
        </Button>
      )}
      <span className="mx-1 h-4 w-px bg-gray-700" />
      <Select
        aria-label="Playback rate"
        title="Playback rate (pitch preserved)"
        value={String(transport.rate)}
        onChange={(e) => transport.setRate(parseFloat(e.target.value))}
        disabled={disabled}
        options={PLAYBACK_RATE_CHOICES.map((r) => ({ value: String(r), label: `${r}×` }))}
        className="w-20"
      />
      <VolumeControl transport={transport} disabled={disabled} />
      <span className="ml-auto font-mono text-[11px] tabular-nums text-gray-300">
        {formatTransportTime(transport.currentTime, mediaKind, fps)}
        <span className="text-gray-500">
          {" / "}
          {mediaKind === "video" && fps && totalFrames != null && Number.isFinite(totalFrames)
            ? `${formatTimecode(transport.duration, fps)} · ${totalFrames + 1} frames`
            : formatTimeMs(transport.duration)}
        </span>
      </span>
    </div>
  );
}
