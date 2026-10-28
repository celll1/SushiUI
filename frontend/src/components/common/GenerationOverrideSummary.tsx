"use client";

import { isVaeCompatible } from "@/utils/vaeCompatibility";

interface Props {
  vaePath: string | null;
  textEncoderPath: string | null;
  isPidDecoder: boolean;
  loadedArch?: string | null;
  loadedLatentChannels?: number | null;
  disabled?: boolean;
  onClearVae: () => void;
  onClearTextEncoder: () => void;
}

export default function GenerationOverrideSummary({
  vaePath, textEncoderPath, isPidDecoder, loadedArch, loadedLatentChannels,
  disabled, onClearVae, onClearTextEncoder,
}: Props) {
  if (!vaePath && !textEncoderPath) return null;
  const incompatible = !!vaePath && isPidDecoder
    && !isVaeCompatible({ kind: "pid_decoder" }, loadedLatentChannels, loadedArch);
  const name = (path: string) => path.split(/[\\/]/).pop() || path;
  return (
    <div className="mb-2 rounded border border-violet-900/60 bg-violet-950/20 p-2 text-xs">
      <p className="font-medium text-violet-300">Generation overrides</p>
      {vaePath && <div className="mt-1 flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 break-all text-gray-300" title={vaePath}>VAE: {name(vaePath)}</span>
        <button type="button" disabled={disabled} onClick={onClearVae}
          className="shrink-0 text-violet-300 underline disabled:opacity-50">Use model VAE</button>
      </div>}
      {textEncoderPath && <div className="mt-1 flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 break-all text-gray-300" title={textEncoderPath}>TE: {name(textEncoderPath)}</span>
        <button type="button" disabled={disabled} onClick={onClearTextEncoder}
          className="shrink-0 text-violet-300 underline disabled:opacity-50">Use model text encoder</button>
      </div>}
      {incompatible && <p role="alert" className="mt-2 text-yellow-300">
        PiD requires an SDXL model with 4 latent channels. Loaded model: {loadedArch || "unknown"}
        {loadedLatentChannels != null ? ` (${loadedLatentChannels}ch)` : ""}.
        {" "}Select “Use model VAE” to clear this override before generating.
      </p>}
    </div>
  );
}
