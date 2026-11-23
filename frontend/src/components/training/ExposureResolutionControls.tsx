"use client";

import { useEffect, useState } from "react";
import { ExposureResolutionBias, ExposureResolutionPreviewRow, previewExposureResolution } from "@/utils/api";

interface Settings {
  exposure_resolution_mode?: "off" | "vary";
  exposure_resolution_scale_min?: number;
  exposure_resolution_scale_max?: number;
  exposure_resolution_bias?: ExposureResolutionBias;
}

interface Props {
  settings: Settings;
  defaults: Settings | undefined;
  baseResolutions: number[];
  bucketingEnabled: boolean;
  onChange: (patch: Settings) => void;
}

const BIAS_LABELS: Record<ExposureResolutionBias, string> = {
  near_reference: "Near own bucket",
  uniform: "Uniform",
  prefer_down: "Toward smaller",
  prefer_up: "Toward larger",
};

export default function ExposureResolutionControls({ settings, defaults, baseResolutions, bucketingEnabled, onChange }: Props) {
  const mode = settings.exposure_resolution_mode ?? defaults?.exposure_resolution_mode ?? "off";
  const scaleMin = settings.exposure_resolution_scale_min ?? defaults?.exposure_resolution_scale_min ?? 0.6;
  const scaleMax = settings.exposure_resolution_scale_max ?? defaults?.exposure_resolution_scale_max ?? 1.4;
  const bias = settings.exposure_resolution_bias ?? defaults?.exposure_resolution_bias ?? "near_reference";
  const [rows, setRows] = useState<ExposureResolutionPreviewRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resolutionKey = baseResolutions.join(",");

  useEffect(() => {
    if (mode !== "vary" || baseResolutions.length === 0) {
      setRows(null);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      previewExposureResolution({ base_resolutions: baseResolutions, scale_min: scaleMin, scale_max: scaleMax, bias })
        .then(result => { if (!cancelled) { setRows(result); setError(null); } })
        .catch(err => { if (!cancelled) { setRows(null); setError(String(err?.response?.data?.detail ?? err)); } });
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
    // baseResolutions is compared by value through resolutionKey.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, scaleMin, scaleMax, bias, resolutionKey]);

  const columns = [...baseResolutions].sort((a, b) => a - b);
  return (
    <div className="rounded border border-gray-600 p-2 space-y-2 text-xs">
      <label>Repeated exposure resolution
        <select className="ml-2 bg-gray-800 rounded p-1" value={mode}
          onChange={e => onChange({ exposure_resolution_mode: e.target.value as "off" | "vary" })}>
          <option value="off">Same bucket</option>
          <option value="vary">Vary base resolution</option>
        </select>
      </label>
      {mode === "vary" && (
        <>
          <div className="flex flex-wrap gap-3">
            <label>Scale min <input type="number" min={0.25} max={1} step={0.05} className="w-20 bg-gray-800 p-1"
              value={scaleMin} onChange={e => onChange({ exposure_resolution_scale_min: Number(e.target.value) })} /></label>
            <label>Scale max <input type="number" min={1} max={4} step={0.05} className="w-20 bg-gray-800 p-1"
              value={scaleMax} onChange={e => onChange({ exposure_resolution_scale_max: Number(e.target.value) })} /></label>
            <label>Bias <select className="bg-gray-800 p-1" value={bias}
              onChange={e => onChange({ exposure_resolution_bias: e.target.value as ExposureResolutionBias })}>
              {(Object.keys(BIAS_LABELS) as ExposureResolutionBias[]).map(key => <option key={key} value={key}>{BIAS_LABELS[key]}</option>)}
            </select></label>
          </div>
          <p className="text-gray-400">
            The first exposure keeps the item&apos;s bucket. Later multiplier exposures move to a base resolution whose bucket side is
            within [min, max] of that bucket; the source image is never enlarged beyond max. Replay batches keep their buckets.
            Requires resize bucketing without crop augmentation or resolution curriculum.
          </p>
          {!bucketingEnabled && <p className="text-amber-400">Bucketing is disabled; training will refuse this setting.</p>}
          {error && <p className="text-red-400">{error}</p>}
          {rows && (
            <div className="overflow-x-auto">
              <table className="border-collapse" aria-label="Repeated exposure resolution probabilities">
                <thead>
                  <tr>
                    <th className="px-2 py-1 text-left text-gray-400">Own bucket ↓ / chosen →</th>
                    {columns.map(column => <th key={column} className="px-2 py-1 text-gray-300">{column}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {rows.map(row => (
                    <tr key={row.reference}>
                      <td className="px-2 py-1 text-gray-300">{row.reference}</td>
                      {columns.map(column => {
                        const cell = row.candidates.find(candidate => candidate.resolution === column);
                        return (
                          <td key={column} className="px-2 py-1 align-top">
                            {cell ? (
                              <div className="w-24">
                                <div className="h-2 rounded bg-gray-700">
                                  <div className={`h-2 rounded ${column === row.reference ? "bg-blue-500" : "bg-purple-500"}`}
                                    style={{ width: `${Math.round(cell.probability * 100)}%` }} />
                                </div>
                                <div className="font-mono text-gray-300">{Math.round(cell.probability * 100)}% ×{cell.scale.toFixed(2)}</div>
                              </div>
                            ) : <span className="text-gray-600">—</span>}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-gray-400">Per repeated exposure of a square image that fills its own bucket exactly. Blue: own bucket; ×: side ratio.</p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
