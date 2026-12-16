"use client";

import { Download, Pause, Play, Repeat, Square, Volume2, VolumeX } from "lucide-react";
import { cn } from "@/lib/utils";
import Button from "@/components/common/Button";
import Select from "@/components/common/Select";
import { formatTimeMs } from "@/utils/audioWaveform";
import { PLAYBACK_RATE_CHOICES, type TransportRange, frameAt, lastFrameIndex, normalizeLoopRange } from "@/utils/mediaTransport";
import { formatTimecode } from "@/utils/timecode";
import { TOUCH_FIELD, TOUCH_TARGET } from "./touchTargets";
import type { MediaTransport } from "./useMediaTransport";

export interface VolumeControlProps {
  transport: MediaTransport;
  disabled?: boolean;
  /** Narrower slider. */
  compact?: boolean;
  className?: string;
}

export function VolumeControl({ transport, disabled = false, compact = false, className }: VolumeControlProps) {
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
        className={TOUCH_TARGET}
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
        className={cn("h-1 cursor-pointer accent-violet-500 disabled:cursor-not-allowed", compact ? "w-16" : "w-20")}
      />
    </span>
  );
}

/** Saves `href` (the original file) under its own filename. */
export function MediaDownloadLink({ href, iconOnly = false }: { href: string; iconOnly?: boolean }) {
  const filename = href.split("/").pop()?.split(/[?#]/)[0] || undefined;
  return (
    <a
      href={href}
      download={filename}
      title="Download"
      aria-label="Download"
      className={cn("inline-flex items-center justify-center gap-1 rounded-md border border-gray-700 bg-gray-800 px-2 py-1 text-xs font-medium text-gray-200 transition-colors hover:bg-gray-700 focus:outline-none focus:ring-1 focus:ring-violet-400", !iconOnly && TOUCH_TARGET)}
    >
      <Download className="h-3 w-3" />
      {!iconOnly && "Download"}
    </a>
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
  /** Play/pause and the time readout only (the keys still stop, loop and step). */
  minimal?: boolean;
  /** Same controls with a slimmer rate select and volume slider, for a single header row. */
  compact?: boolean;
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
  minimal = false,
  compact = false,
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

  // Below sm the time readout stays on the transport row and rate/volume take the next one.
  return (
    <div className={cn("flex flex-wrap items-center gap-1.5", className)}>
      <Button
        size="xs"
        variant={transport.playing ? "primary" : "secondary"}
        onClick={transport.toggle}
        disabled={!ready}
        title={transport.playing ? "Pause" : "Play"}
        aria-pressed={transport.playing}
        className={minimal ? undefined : TOUCH_TARGET}
      >
        {transport.playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
      </Button>
      {!minimal && <>
      <Button
        size="xs"
        variant="secondary"
        onClick={stop}
        disabled={!ready}
        title={onStop ? "Stop playback" : range ? "Stop and return to the selection start" : "Stop and return to the beginning"}
        className={TOUCH_TARGET}
      >
        <Square className="h-3 w-3" />
      </Button>
      {(range || onPlaySelection) && (
        <Button size="xs" variant="secondary" onClick={playSelection} disabled={!ready || !range} title="Play the selected range" className={TOUCH_TARGET}>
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
          className={TOUCH_TARGET}
        >
          <span className="inline-flex items-center gap-1"><Repeat className="h-3 w-3" />Loop</span>
        </Button>
      )}
      <span className="mx-1 h-4 w-px bg-gray-700 max-sm:hidden" />
      <span className="inline-flex items-center gap-1.5 max-sm:order-1 max-sm:basis-full">
        {compact ? (
          <select
            aria-label="Playback rate"
            title="Playback rate (pitch preserved)"
            value={String(transport.rate)}
            onChange={(e) => transport.setRate(parseFloat(e.target.value))}
            disabled={disabled}
            className={cn("h-6 rounded border border-gray-700 bg-gray-800 px-1 text-xs text-gray-100 focus:border-violet-500 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50", TOUCH_FIELD)}
          >
            {PLAYBACK_RATE_CHOICES.map((r) => <option key={r} value={String(r)}>{`${r}×`}</option>)}
          </select>
        ) : (
          <Select
            aria-label="Playback rate"
            title="Playback rate (pitch preserved)"
            value={String(transport.rate)}
            onChange={(e) => transport.setRate(parseFloat(e.target.value))}
            disabled={disabled}
            options={PLAYBACK_RATE_CHOICES.map((r) => ({ value: String(r), label: `${r}×` }))}
            className="w-20 max-lg:[&>select]:h-10"
          />
        )}
        <VolumeControl transport={transport} disabled={disabled} compact={compact} />
      </span>
      </>}
      <span className={cn("ml-auto text-right font-mono tabular-nums text-gray-300", minimal ? "text-[10px]" : "text-[11px]")}>
        <span className="whitespace-nowrap">
          {minimal ? formatTimeMs(transport.currentTime) : formatTransportTime(transport.currentTime, mediaKind, fps)}
        </span>
        {" "}
        <span className="whitespace-nowrap text-gray-500">
          {"/ "}
          {!minimal && mediaKind === "video" && fps && totalFrames != null && Number.isFinite(totalFrames)
            ? `${formatTimecode(transport.duration, fps)} · ${totalFrames + 1} frames`
            : formatTimeMs(transport.duration)}
        </span>
      </span>
    </div>
  );
}
