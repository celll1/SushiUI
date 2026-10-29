/** Candidate-index identity; exact filters and natural-language aliases have other policies. */
export function suggestionTagKey(tag: string): string {
  return tag.trim().replace(/\\/g, "").replace(/_/g, " ").toLowerCase();
}
