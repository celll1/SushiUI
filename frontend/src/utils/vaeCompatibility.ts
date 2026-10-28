import type { VaeEntry } from "./api";

export function isPidDecoderPath(path: string | null | undefined): boolean {
  return /^PiD_.*\.pth$/i.test(path?.split(/[\\/]/).pop() ?? "");
}

export function isVaeCompatible(
  candidate: Pick<VaeEntry, "kind" | "latent_channels" | "arch">,
  loadedLatentChannels: number | null | undefined,
  loadedArch: string | null | undefined,
): boolean {
  // PiD requires both SDXL and four channels; channel equality alone admits SD1.5.
  if (candidate.kind === "pid_decoder") {
    return (!loadedArch || loadedArch.toLowerCase() === "sdxl")
      && (loadedLatentChannels == null || loadedLatentChannels === 4);
  }
  if (loadedLatentChannels != null && candidate.latent_channels != null) {
    return loadedLatentChannels === candidate.latent_channels;
  }
  return !loadedArch || !candidate.arch || loadedArch.toLowerCase() === candidate.arch.toLowerCase();
}
