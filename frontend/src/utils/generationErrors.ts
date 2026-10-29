/** Cancellation codes are authoritative; exact first-line messages support old servers. */
const legacyCancellationMessages = new Set([
  "Generation cancelled by user", "Generation cancelled between Qwen partitions",
  "Iris generation cancelled", "Iris generation conditioning cancelled",
  "Iris downstream operation cancelled", "Iris reference generation cancelled",
  "Iris runtime quantization cancelled", "Iris reference encoding cancelled",
  "Iris generation cancelled during Reference Guide", "Iris generation cancelled during style capture",
  "YuE2 generation cancelled", "Ming generation cancelled", "Ming generation cancelled during style capture",
]);

export function isGenerationCancelled(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const value = error as {code?: unknown; message?: unknown; response?: {data?: {code?: unknown; detail?: unknown}}};
  if (value.code === "SUSHIUI_GENERATION_STALLED") return false;
  const responseCode = value.response?.data?.code;
  if (typeof responseCode === "string") return responseCode === "generation_cancelled";
  if (typeof value.code === "string") {
    if (value.code === "generation_cancelled" || value.code === "ERR_CANCELED") return true;
    if (value.code !== "ERR_BAD_RESPONSE" && value.code !== "ERR_BAD_REQUEST") return false;
  }
  return [value.message, value.response?.data?.detail].some(message =>
    typeof message === "string" && legacyCancellationMessages.has(message.split(/\r?\n/, 1)[0].trim()));
}
