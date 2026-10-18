"use client";

import type { TrainingRunCreateRequest } from "@/utils/api";

type TokenPolicy = TrainingRunCreateRequest["vae_swap_token_policy"];

interface Props {
  value: TokenPolicy;
  onChange: (value: TokenPolicy) => void;
}

export default function VaeSwapTokenPolicySelector({ value, onChange }: Props) {
  return <div className="space-y-2">
    <label className="block text-xs text-gray-400">
      Swap token grid
      <select value={value ?? ""}
        onChange={event => onChange(event.target.value === "" ? undefined : event.target.value as TokenPolicy)}
        className="ml-2 bg-gray-800 border border-gray-600 rounded px-2 py-1">
        <option value="">Server default</option>
        <option value="preserve_nd">Native VAE latent / preserve hidden N and D</option>
        <option value="target_native">Native VAE latent / native hidden grid</option>
      </select>
    </label>
    <p className="text-xs text-gray-400">
      Diffusion uses the selected VAE&apos;s native channels and W/H compression. N is adjusted inside the model.
      U-Net pooling reduces compute immediately; pooling independent tokens uses approximate initialization.
    </p>
  </div>;
}
