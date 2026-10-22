export type OptimizerFlag =
  | "optimizer_cautious"
  | "optimizer_schedule_free"
  | "optimizer_use_radam"
  | "optimizer_state_host_resident";

export function unsupportedOptimizerFlags(optimizer: string): OptimizerFlag[] {
  if (optimizer === "adamw8bit_ringbuffer") return [];
  if (optimizer === "lion8bit_ringbuffer") return ["optimizer_schedule_free", "optimizer_use_radam"];
  return ["optimizer_cautious", "optimizer_schedule_free", "optimizer_use_radam", "optimizer_state_host_resident"];
}

export function disabledOptimizerFlags(
  flag: "optimizer_cautious" | "optimizer_schedule_free", enabled: boolean,
): OptimizerFlag[] {
  if (flag === "optimizer_cautious") {
    return enabled ? ["optimizer_schedule_free", "optimizer_use_radam"] : [];
  }
  return enabled ? ["optimizer_cautious"] : ["optimizer_use_radam"];
}
