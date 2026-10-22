/** Present FastAPI validation failures without passing objects to React. */
export function trainingRequestError(error: unknown, fallback: string): string {
  const record = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : undefined;
  const text = (value: unknown) => typeof value === "string" && value.trim() ? value.trim() : undefined;
  const data = record(record(record(error)?.response)?.data);
  const detail = data?.detail;
  if (text(detail)) return text(detail)!;
  if (Array.isArray(detail)) {
    const messages = detail.flatMap(value => {
      if (text(value)) return [text(value)!];
      const item = record(value);
      const message = text(item?.msg);
      if (!message) return [];
      const location = Array.isArray(item?.loc) ? item.loc
        .filter(part => (typeof part === "string" || typeof part === "number") && part !== "body")
        .join(".") : "";
      return [location ? `${location}: ${message}` : message];
    });
    if (messages.length) return [...new Set(messages)].join("; ");
  }
  return text(data?.message) ?? text(record(error)?.message) ?? text(error) ?? fallback;
}
