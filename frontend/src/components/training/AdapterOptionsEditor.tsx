"use client";
import { useEffect, useRef, useState } from "react";

export default function AdapterOptionsEditor({ value, defaults, disabled, onChange, onError }: {
  value?: Record<string, unknown> | null; defaults?: Record<string, unknown>;
  disabled: boolean; onChange: (value: Record<string, unknown>) => void;
  onError: (error: string | null) => void;
}) {
  const serialized = value != null ? JSON.stringify(value) : defaults != null ? JSON.stringify(defaults) : "";
  const published = useRef(serialized);
  const [text, setText] = useState(serialized);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { onError(null); }, [onError]);
  useEffect(() => {
    if (serialized !== published.current) {
      published.current = serialized; setText(serialized); setError(null); onError(null);
    }
  }, [serialized, onError]);
  const update = (draft: string) => {
    setText(draft);
    try {
      const parsed: unknown = JSON.parse(draft);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Adapter options must be a JSON object");
      published.current = JSON.stringify(parsed);
      onChange(parsed as Record<string, unknown>); setError(null); onError(null);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Invalid adapter options";
      setError(message); onError(message);
    }
  };
  return <details className="col-span-2 text-xs">
    <summary>Adapter options (JSON)</summary>
    <p className="my-2 text-gray-400">LoKr accepts factor and decompose_both. These set fresh branch geometry;
      checkpoint tensor shapes determine loaded geometry. The API validates options for the selected algorithm.</p>
    <textarea aria-label="Adapter options" rows={3} value={text} disabled={disabled}
      onChange={event => update(event.target.value)} aria-invalid={!!error}
      className="w-full rounded bg-gray-900 p-2 font-mono" />
    {error && <p role="alert" className="text-red-400">{error}</p>}
    <button type="button" disabled={disabled || defaults == null}
      onClick={() => { if (defaults != null) update(JSON.stringify(defaults)); }}
      className="mt-1 underline">Reset to schema default</button>
  </details>;
}
