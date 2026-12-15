"use client";

import { useSyncExternalStore } from "react";

/** Holds a player's send context outside the host's state, so a change re-renders only subscribers. */
export interface SendContextStore<C> {
  get(): { imageId: number; context: C } | null;
  set(imageId: number, context: C): void;
  subscribe(listener: () => void): () => void;
}

export function createSendContextStore<C>(): SendContextStore<C> {
  let value: { imageId: number; context: C } | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(imageId, context) {
      value = { imageId, context };
      listeners.forEach((listener) => listener());
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** The context of the player showing `imageId`, or null. */
export function useSendContext<C>(store: SendContextStore<C>, imageId: number | null | undefined): C | null {
  const value = useSyncExternalStore(store.subscribe, store.get, () => null);
  return value && value.imageId === imageId ? value.context : null;
}
