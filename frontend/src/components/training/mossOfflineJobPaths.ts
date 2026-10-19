/** Match a global offline job to a run without confusing sibling directories. */
export function mossJobPathsUseRun(request: object | undefined, directory: string): boolean {
  if (!request || !directory.trim()) return false;
  let root = directory.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const windows = /^[a-z]:/i.test(root) || root.startsWith("//");
  if (windows) root = root.toLowerCase();
  return Object.values(request).some(value => {
    if (typeof value !== "string") return false;
    let path = value.replace(/\\/g, "/").replace(/\/+$/, "");
    if (windows) path = path.toLowerCase();
    return path === root || path.startsWith(root + "/");
  });
}
