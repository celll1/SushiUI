/** Dataset roles share colors but retain their existing fallback and hover behavior. */
const BASE: Readonly<Record<string, string>> = {
  character: "bg-blue-600 dark:bg-blue-700",
  artist: "bg-purple-600 dark:bg-purple-700",
  copyright: "bg-pink-600 dark:bg-pink-700",
  general: "bg-green-600 dark:bg-green-700",
  meta: "bg-gray-600 dark:bg-gray-700",
  quality: "bg-yellow-600 dark:bg-yellow-700",
  rating: "bg-red-600 dark:bg-red-700",
  model: "bg-indigo-600 dark:bg-indigo-700",
  unknown: "bg-orange-600 dark:bg-orange-700",
};
const HOVER: Readonly<Record<string, string>> = {
  character: "hover:bg-blue-500", artist: "hover:bg-purple-500", copyright: "hover:bg-pink-500",
  general: "hover:bg-green-500", meta: "hover:bg-gray-500", quality: "hover:bg-yellow-500",
  rating: "hover:bg-red-500", model: "hover:bg-indigo-500", unknown: "hover:bg-orange-500",
};

export function datasetCategoryClasses(category: string, role: "grid" | "detail" | "summary"): string {
  let key = category.toLowerCase().replace(/\s+/g, "");
  if (key === "qualitytag") key = "quality";
  if (key === "ratingtag") key = "rating";
  const fallback = role === "grid" ? "general" : "unknown";
  if (!Object.prototype.hasOwnProperty.call(BASE, key) || (role === "grid" && key === "unknown")) key = fallback;
  return role === "summary" ? BASE[key] : BASE[key] + " " + HOVER[key];
}
