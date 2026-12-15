"use client";

import React, { createContext, useContext, useEffect, useState, useCallback } from "react";
import {
  searchTags as searchTagsOriginal,
  getCategoriesForTags as getCategoriesForTagsOriginal,
  TagFilterMode,
  getNextFilterMode,
  getPreviousFilterMode,
  getFilterDisplayName,
  getTagLoadSnapshot,
  subscribeTagLoadState,
  retryTagLists,
} from "@/utils/tagSuggestions";

interface TagSuggestionsContextValue {
  isLoading: boolean;
  isLoaded: boolean;
  loadStatus: Record<string, boolean>;
  error: string | null;
  retryLoad: () => Promise<void>;
  searchTags: (
    input: string,
    limit?: number,
    filterMode?: TagFilterMode
  ) => Promise<Array<{ tag: string; count: number; category: string; alias?: string }>>;
  getCategoriesForTags: (tags: string[]) => Promise<Map<string, string>>;
  getNextFilterMode: (current: TagFilterMode) => TagFilterMode;
  getPreviousFilterMode: (current: TagFilterMode) => TagFilterMode;
  getFilterDisplayName: (mode: TagFilterMode) => string;
}

const TagSuggestionsContext = createContext<TagSuggestionsContextValue | undefined>(undefined);

export function TagSuggestionsProvider({ children }: { children: React.ReactNode }) {
  const [snapshot, setSnapshot] = useState(getTagLoadSnapshot);

  useEffect(() => {
    // Subscribe to legacy load-state updates without eagerly downloading
    // multi-megabyte taglists on mount; search/categorization use server APIs.
    return subscribeTagLoadState(setSnapshot);
  }, []);

  const searchTags = useCallback(
    async (input: string, limit: number = 20, filterMode: TagFilterMode = "all") => {
      return searchTagsOriginal(input, limit, filterMode);
    },
    []
  );

  const getCategoriesForTags = useCallback(
    async (tags: string[]) => {
      return getCategoriesForTagsOriginal(tags);
    },
    []
  );

  const value: TagSuggestionsContextValue = {
    ...snapshot,
    retryLoad: retryTagLists,
    searchTags,
    getCategoriesForTags,
    getNextFilterMode,
    getPreviousFilterMode,
    getFilterDisplayName,
  };

  return (
    <TagSuggestionsContext.Provider value={value}>{children}</TagSuggestionsContext.Provider>
  );
}

export function useTagSuggestions() {
  const context = useContext(TagSuggestionsContext);
  if (context === undefined) {
    throw new Error("useTagSuggestions must be used within a TagSuggestionsProvider");
  }
  return context;
}
