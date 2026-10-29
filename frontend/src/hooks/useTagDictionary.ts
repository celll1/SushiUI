"use client";

import { useEffect, useState } from "react";
import { searchTagDictionary, TagDictionarySearchResponse } from "@/utils/api";

export function useTagDictionary() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [page, setPage] = useState(1);
  const [revision, setRevision] = useState(0);
  const [data, setData] = useState<TagDictionarySearchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    setLoading(true);
    setData(null);
    setError(null);
    const timer = setTimeout(async () => {
      try {
        const result = await searchTagDictionary(query.trim() || undefined,
          category === "all" ? undefined : category, page, undefined, controller.signal);
        if (!active) return;
        const lastPage = Math.max(1, Math.ceil(result.total / result.page_size));
        if (page > lastPage) setPage(lastPage);
        else setData(result);
      } catch (reason) {
        if (active && !controller.signal.aborted) {
          setError(reason instanceof Error ? reason.message : "Could not load tags.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }, 250);
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, [query, category, page, revision]);

  return {
    query, category, page, data, loading, error,
    setQuery: (value: string) => { setQuery(value); setPage(1); },
    setCategory: (value: string) => { setCategory(value); setPage(1); },
    setPage,
    refresh: () => setRevision(value => value + 1),
  };
}
