"use client";

import Select from "../common/Select";
import type { ArchCapabilities } from "@/utils/api";
import { runtimeInt8Description, runtimeTextQuantizationOptions } from "@/utils/archConstraints";

interface Props {
  caps: ArchCapabilities | null | undefined;
  arch: string | null | undefined;
  value: string | null | undefined;
  transformerValue: string | null | undefined;
  onChange: (value: string | null) => void;
}

export default function RuntimeTextQuantization({ caps, arch, value, transformerValue, onChange }: Props) {
  const options = runtimeTextQuantizationOptions(caps, arch, value);
  if (!options.length) return null;
  return (
    <div className="space-y-2">
      <Select label="Text Encoder Quantization" value={value || "none"}
        options={options} onChange={(event) => onChange(event.target.value === "none" ? null : event.target.value)} />
      {value === "int8" && transformerValue !== "int8" && (
        <p className="text-xs text-blue-200">{runtimeInt8Description(arch)}</p>
      )}
    </div>
  );
}
