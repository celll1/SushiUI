"use client";

import Card from "@/components/common/Card";
import type { AudioAnalysisResponse } from "@/utils/api";
import { MISSING_VALUE, channelLabel, formatLevel } from "@/utils/audioAnalysisDisplay";

export interface AnalysisSummaryProps {
  analysis: AudioAnalysisResponse | null;
  loading?: boolean;
  error?: string | null;
  title?: string;
  className?: string;
}

const perChannel = (values: Array<number | null> | undefined, format: (v: number | null) => string): string => {
  if (!values || !values.length) return MISSING_VALUE;
  return values.map((v, i) => `${channelLabel(i, values.length)} ${format(v)}`).join(" · ");
};

const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** Loudness, peak and tempo numbers from GET /images/{id}/audio/analysis. */
export default function AnalysisSummary({ analysis, loading = false, error = null, title = "Analysis", className }: AnalysisSummaryProps) {
  const rows: Array<[string, string]> = analysis
    ? [
        ["Integrated loudness", formatLevel(analysis.integrated_lufs, "LUFS")],
        ["Loudness range", formatLevel(analysis.loudness_range_lu, "LU")],
        ["Momentary max (400 ms)", formatLevel(analysis.momentary_max_lufs, "LUFS")],
        ["Short-term max (3 s)", formatLevel(analysis.short_term_max_lufs, "LUFS")],
        ["True peak", formatLevel(analysis.true_peak_dbtp, "dBTP")],
        ["Sample peak", perChannel(analysis.sample_peak_dbfs, (v) => formatLevel(v, "dBFS"))],
        ["RMS", formatLevel(analysis.rms_dbfs, "dBFS")],
        ["Clipped samples", finite(analysis.clipped_samples) ? analysis.clipped_samples.toLocaleString() : MISSING_VALUE],
        ["DC offset", perChannel(analysis.dc_offset, (v) => (finite(v) ? `${(v * 100).toFixed(3)} % FS` : MISSING_VALUE))],
        ["Stereo correlation", finite(analysis.stereo_correlation) ? analysis.stereo_correlation.toFixed(3) : MISSING_VALUE],
        [
          "Tempo (estimate)",
          analysis.tempo_estimate && finite(analysis.tempo_estimate.bpm)
            ? `${analysis.tempo_estimate.bpm.toFixed(1)} BPM · ${analysis.tempo_estimate.method}${
                finite(analysis.tempo_estimate.confidence) ? ` · confidence ${analysis.tempo_estimate.confidence.toFixed(2)}` : ""
              }`
            : MISSING_VALUE,
        ],
        ["Duration", formatLevel(analysis.duration, "s", 3)],
        ["Sample rate", finite(analysis.sample_rate) ? `${analysis.sample_rate} Hz` : MISSING_VALUE],
        ["Channels", finite(analysis.channels) ? String(analysis.channels) : MISSING_VALUE],
      ]
    : [];

  return (
    <Card title={title} className={className}>
      {loading && <p className="text-xs text-gray-400">Analysing audio…</p>}
      {!loading && error && <p className="text-xs text-red-300">Analysis unavailable: {error}</p>}
      {analysis && (
        <>
          <p className="text-[11px] text-gray-500">Loudness per {analysis.standard || MISSING_VALUE}</p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
            {rows.map(([label, value]) => (
              <div key={label} className="contents">
                <dt className="text-gray-400">{label}</dt>
                <dd className="font-mono tabular-nums text-gray-100">{value}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </Card>
  );
}
