interface IrisRuntimeQuantizationNoticeProps {
  arch?: string | null;
  value?: string | null;
}

export default function IrisRuntimeQuantizationNotice({ arch, value }: IrisRuntimeQuantizationNoticeProps) {
  if (arch !== "iris_3b" || !value || value === "none") return null;
  return (
    <div className="bg-blue-900/20 border border-blue-600/30 rounded-lg p-3">
      <p className="text-xs text-blue-200">
        Iris packs eligible transformer weights in the selected INT8 or FP8
        format once per model load. Reload the original model before changing
        the format or returning to its original precision. Prepared quantized
        checkpoints keep their stored format. Quantized GEMM selects the
        execution path separately.
      </p>
    </div>
  );
}
