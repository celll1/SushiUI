"use client";

import { useState, useEffect } from "react";
import Select from "./Select";
import { fetchTextEncoders, TextEncoderEntry } from "@/utils/api";

interface TextEncoderOverrideSelectorProps {
  value: string | null;
  onChange: (path: string | null) => void;
  label?: string;
  className?: string;
  disabled?: boolean;
  // When true, hide candidates whose arch doesn't match the loaded model's
  // arch (see isTeCompatible below). Defaults to false (show everything) so
  // existing callers that don't pass loaded-model info are unaffected.
  compatibleOnly?: boolean;
  // Loaded model's arch (modelInfo.type), used only when compatibleOnly is true.
  loadedArch?: string | null;
}

// Unknown candidates stay visible; the backend validates exact geometry.
export function isTeCompatible(
  te: TextEncoderEntry,
  loadedArch: string | null | undefined
): boolean {
  if (loadedArch === "iris_3b") return !te.te_type || te.te_type.toLowerCase() === "qwen3_vl";
  if (loadedArch === "moss_image" && te.te_type) return te.te_type.toLowerCase() === "qwen3_5";
  if (!loadedArch || !te.arch) return true;
  return te.arch.toLowerCase() === loadedArch.toLowerCase();
}

export default function TextEncoderOverrideSelector({
  value,
  onChange,
  label = "Text encoder override",
  className = "",
  disabled = false,
  compatibleOnly = false,
  loadedArch = null,
}: TextEncoderOverrideSelectorProps) {
  const [encoders, setEncoders] = useState<TextEncoderEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadFailed, setLoadFailed] = useState(false);

  useEffect(() => {
    setLoading(true);
    setLoadFailed(false);
    fetchTextEncoders()
      .then((data) => {
        setEncoders(data.text_encoders || []);
      })
      .catch(() => {
        setLoadFailed(true);
        setEncoders([]);
      })
      .finally(() => setLoading(false));
  }, []);

  const visibleEncoders = compatibleOnly
    ? encoders.filter((te) => isTeCompatible(te, loadedArch))
    : encoders;

  const options = [
    { value: "", label: "Default (model's text encoder)" },
    ...visibleEncoders.map((te) => {
      const dims: string[] = [];
      if (te.out_dim != null) dims.push(`${te.out_dim}d`);
      if (te.te_type) dims.push(te.te_type);
      const suffix = dims.length > 0 ? ` (${dims.join(", ")})` : "";
      const label = te.arch
        ? `${te.name} — ${te.arch}${suffix}`
        : `${te.name}${suffix}`;
      return { value: te.path, label };
    }),
  ];

  const selectedKnown = value ? encoders.find((te) => te.path === value) : undefined;
  const selectedVisible = value ? visibleEncoders.some((te) => te.path === value) : true;
  const missing = !loading && !loadFailed && !!value && !selectedKnown;
  const hiddenByFilter = !loading && !!selectedKnown && !selectedVisible;
  const unavailable = !loading && loadFailed && !!value;
  const recordedName = value?.split(/[\\/]/).filter(Boolean).pop() || "";
  if (value && !selectedVisible) {
    options.push({value, label: unavailable ? `${recordedName} — candidate list unavailable`
      : hiddenByFilter ? `${recordedName} — hidden by compatibility filter`
      : missing ? `Recorded text encoder not found — ${recordedName}` : recordedName});
  }

  return (
    <div className={`space-y-1 ${className}`}>
      <Select
        label={label}
        value={value || ""}
        onChange={(e) => onChange(e.target.value || null)}
        options={options}
        disabled={loading || disabled}
      />
      {loadedArch === "iris_3b" && (
        <p className="text-xs text-gray-500">
          Select a local dense Qwen3-VL encoder with matching width and hidden layers.
          Default restores the original encoder. The server validates compatibility.
        </p>
      )}
      {loadedArch === "moss_image" && <p className="text-xs text-gray-400">MOSS accepts compatible local Qwen3.5 weights and keeps the loaded tokenizer. Matching geometry does not guarantee matching conditioning quality.</p>}
      {missing && <p className="text-xs text-amber-500">The recorded text encoder is unavailable. Clear or replace the selection before generating.</p>}
      {!loading && loadFailed && <p className="text-xs text-amber-500">The candidate list could not be loaded.{value ? " The recorded selection is retained." : ""}</p>}
      {hiddenByFilter && <p className="text-xs text-amber-500">The selected encoder is hidden by the compatibility filter and remains selected.</p>}
      {loading && (
        <p className="text-xs text-gray-500">Scanning model directory...</p>
      )}
      {!loading && !loadFailed && encoders.length === 0 && (
        <p className="text-xs text-gray-500">
          No standalone text encoders found in model directory.
        </p>
      )}
      {!loading && encoders.length > 0 && visibleEncoders.length === 0 && (
        <p className="text-xs text-gray-500">
          No compatible text encoder found — untick &quot;Show only compatible with loaded model&quot; to show all.
        </p>
      )}
    </div>
  );
}
