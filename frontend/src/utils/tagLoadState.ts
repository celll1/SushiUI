export interface TagLoadSnapshot {
  isLoading: boolean;
  isLoaded: boolean;
  loadStatus: Record<string, boolean>;
  error: string | null;
}

export function createTagLoadState(
  load: () => Promise<void>,
  getStatus: () => Record<string, boolean>,
  onProgress: (listener: () => void) => () => void,
) {
  const listeners = new Set<(value: TagLoadSnapshot) => void>();
  let pending: Promise<void> | null = null;
  let retryAfter = 0;
  let snapshot: TagLoadSnapshot = {
    isLoading: false, isLoaded: false, loadStatus: getStatus(), error: null,
  };
  const publish = (patch: Partial<TagLoadSnapshot>) => {
    snapshot = { ...snapshot, ...patch, loadStatus: { ...getStatus() } };
    listeners.forEach(listener => listener(snapshot));
  };
  onProgress(() => publish({}));
  return {
    getSnapshot: () => snapshot,
    subscribe(listener: (value: TagLoadSnapshot) => void) {
      listeners.add(listener);
      listener(snapshot);
      return () => { listeners.delete(listener); };
    },
    ensure(force = false): Promise<void> {
      if (pending) return pending;
      if (!force && (snapshot.isLoaded || Date.now() < retryAfter)) return Promise.resolve();
      pending = Promise.resolve().then(load).then(() => {
        const statuses = Object.values(getStatus());
        const complete = statuses.length > 0 && statuses.every(Boolean);
        retryAfter = complete ? 0 : Date.now() + 5000;
        publish({ isLoading: false, isLoaded: complete,
          error: complete ? null : "Some tag lists could not be loaded." });
      }).catch(reason => {
        retryAfter = Date.now() + 5000;
        publish({ isLoading: false, isLoaded: false,
          error: reason instanceof Error ? reason.message : "Could not load tag lists." });
      }).finally(() => { pending = null; });
      publish({ isLoading: true, error: null });
      return pending;
    },
  };
}
