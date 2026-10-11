import Select from "../common/Select";
import { archSupportsFeature } from "../../utils/archConstraints";
import type { ArchCapabilities } from "../../utils/api";

interface Props {
  arch?: string | null;
  capabilities: ArchCapabilities | null;
  value?: string | null;
  onChange: (value: string | null) => void;
}

export default function IrisTextEncoderQuantizationSelect({ arch, capabilities, value, onChange }: Props) {
  if (arch !== "iris_3b" || !capabilities) return null;
  const options = [
    { value: "none", label: "None" },
    { value: "fp8_e4m3fn", label: "FP8 E4M3" },
    { value: "fp8_e5m2", label: "FP8 E5M2" },
  ].filter(option => option.value === "none" ||
    archSupportsFeature(capabilities, arch, "text_encoder_quantization", option.value));
  if (options.length === 1) return null;
  return <Select label="Text Encoder Quantization (Iris Qwen3-VL)"
    value={value || "none"} options={options}
    onChange={event => onChange(event.target.value === "none" ? null : event.target.value)} />;
}
