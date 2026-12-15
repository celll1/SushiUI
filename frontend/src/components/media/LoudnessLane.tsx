"use client";

import { useEffect, useRef } from "react";
import { cn } from "@/lib/utils";
import type { AudioAnalysisResponse } from "@/utils/api";
import type { AudioTimeView } from "@/utils/audioWaveform";
import { formatLevel, levelToY, shortTermBlockTime, shortTermIndexRange } from "@/utils/audioAnalysisDisplay";

export interface LoudnessLaneProps {
  analysis: AudioAnalysisResponse | null;
  view: AudioTimeView;
  /** CSS px; the lane spans the same width as the waveform it accompanies. */
  width: number;
  height?: number;
  /** Bottom of the dB scale. */
  floorDb?: number;
  className?: string;
}

const GRID_DB = [-6, -12, -18, -24, -36, -48];

/** Short-term loudness over time with the integrated level and the true peak on one dB scale. */
export default function LoudnessLane({ analysis, view, width, height = 64, floorDb = -60, className }: LoudnessLaneProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const dw = Math.round(width * dpr);
    const dh = Math.round(height * dpr);
    if (canvas.width !== dw) canvas.width = dw;
    if (canvas.height !== dh) canvas.height = dh;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#111827";
    ctx.fillRect(0, 0, width, height);
    const y = (db: number) => levelToY(db, floorDb, 0, height);
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const db of GRID_DB) {
      if (db <= floorDb) continue;
      ctx.fillStyle = "rgba(255,255,255,0.06)";
      ctx.fillRect(0, Math.round(y(db)), width, 1);
      ctx.fillStyle = "#6b7280";
      ctx.fillText(`${db}`, 2, y(db) - 2);
    }
    if (!analysis || !(view.span > 0)) return;

    const series = analysis.short_term_loudness;
    const hop = series?.hop_seconds ?? 0;
    if (series && hop > 0 && series.values.length) {
      const xOf = (t: number) => ((t - view.start) / view.span) * width;
      const [first, last] = shortTermIndexRange(view.start, view.span, hop, series.values.length);
      ctx.strokeStyle = "#60a5fa";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      let drawing = false;
      for (let i = first; i <= last; i++) {
        const v = series.values[i];
        if (v == null || !Number.isFinite(v)) {
          drawing = false;
          continue;
        }
        const x = xOf(shortTermBlockTime(i, hop));
        if (drawing) ctx.lineTo(x, y(v));
        else ctx.moveTo(x, y(v));
        drawing = true;
      }
      ctx.stroke();
    }

    const marker = (db: number | null, color: string, label: string) => {
      if (db == null || !Number.isFinite(db)) return;
      const yy = Math.round(y(db)) + 0.5;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(0, yy);
      ctx.lineTo(width, yy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      const textWidth = ctx.measureText(label).width;
      ctx.fillText(label, Math.max(0, width - textWidth - 4), Math.max(10, yy - 3));
    };
    marker(analysis.integrated_lufs, "#fbbf24", `I ${formatLevel(analysis.integrated_lufs, "LUFS")}`);
    marker(analysis.true_peak_dbtp, "#fb7185", `TP ${formatLevel(analysis.true_peak_dbtp, "dBTP")}`);
  }, [analysis, view.start, view.span, width, height, floorDb]);

  return (
    <div className={cn("relative overflow-hidden rounded border border-gray-700", className)} style={{ height }}>
      <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" aria-label="Short-term loudness" />
      {!analysis && (
        <div className="absolute inset-0 flex items-center justify-center text-[11px] text-gray-500">No loudness data</div>
      )}
    </div>
  );
}
