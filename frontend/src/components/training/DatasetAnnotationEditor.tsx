"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getDatasetAnnotations, saveDatasetAnnotations, type DatasetAnnotations } from "@/utils/api";
import type { AnnotationEditorTarget } from "./DebugSourceFiles";
import { annotationError } from "@/utils/annotationErrors";

export default function DatasetAnnotationEditor({ target, onClose }: {
  target: AnnotationEditorTarget; onClose: () => void;
}) {
  const [snapshot, setSnapshot] = useState<DatasetAnnotations | null>(null);
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [reload, setReload] = useState(0);
  const dialog = useRef<HTMLDivElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const saveLock = useRef(false);
  const dirty = snapshot !== null && content !== snapshot[target.format].content;
  const needsFiles = snapshot !== null && (!snapshot.json.exists || !snapshot.txt.exists);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setError(null); setSaved(false);
    getDatasetAnnotations(target.dataset_id, target.item_id, controller.signal).then(data => {
      if (controller.signal.aborted) return;
      if (data.media_path !== target.media_path || data.dataset_id !== target.dataset_id || data.item_id !== target.item_id) {
        throw new Error("The indexed source changed. Close the editor and reopen its source links.");
      }
      setSnapshot(data); setContent(data[target.format].content);
    }).catch(err => {
      if (!controller.signal.aborted) setError(annotationError(err, "Unable to open source annotations"));
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [target.dataset_id, target.item_id, target.format, target.media_path, reload]);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    dialog.current?.focus();
    return () => previous?.focus();
  }, []);
  useEffect(() => { if (!loading) textarea.current?.focus(); }, [loading]);
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (!dirty && !saving) return;
      event.preventDefault(); event.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty, saving]);

  const close = useCallback(() => {
    if (saveLock.current || (dirty && !window.confirm("Discard unsaved annotation changes?"))) return;
    onClose();
  }, [dirty, onClose]);
  const save = useCallback(async () => {
    if (!snapshot || (!dirty && !needsFiles) || loading || saveLock.current) return;
    if (target.format === "json") {
      try { JSON.parse(content); } catch { setError("Invalid JSON. Fix the syntax before saving."); return; }
    }
    saveLock.current = true; setSaving(true); setError(null); setSaved(false);
    try {
      const result = await saveDatasetAnnotations(target.dataset_id, target.item_id, {
        revision: snapshot.revision, format: target.format, content,
      });
      setSnapshot(result); setContent(result[target.format].content); setSaved(true);
    } catch (err: unknown) {
      setError(annotationError(err, "Save was not confirmed. Reload to check the current files before retrying."));
    } finally {
      saveLock.current = false; setSaving(false);
    }
  }, [snapshot, dirty, needsFiles, loading, target, content]);

  return <div className="fixed inset-0 bg-black/80 z-[80] flex items-center justify-center p-3"
    onClick={event => event.stopPropagation()}>
    <div ref={dialog} tabIndex={-1} role="dialog" aria-modal="true" aria-label="Source annotation editor"
      className="bg-gray-900 border border-gray-700 rounded-lg w-full max-w-4xl max-h-[92vh] flex flex-col p-4 gap-3"
      onKeyDown={event => {
        event.stopPropagation();
        if (event.key === "Escape") { event.preventDefault(); close(); }
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") { event.preventDefault(); void save(); }
        if (event.key === "Tab") {
          const controls = Array.from(dialog.current?.querySelectorAll<HTMLElement>("button:not(:disabled), textarea:not(:disabled), a[href]") || []);
          const first = controls[0], last = controls[controls.length - 1];
          if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
          else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
        }
      }}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0"><h3 className="font-semibold">Edit {target.format.toUpperCase()} annotations</h3>
          <p className="text-xs text-gray-400 break-all">{target[`${target.format}_path`]}</p></div>
        <button type="button" onClick={close} disabled={saving} className="px-2 disabled:opacity-50" aria-label="Close annotation editor">✕</button>
      </div>
      <p className="text-xs text-gray-400">Saving synchronizes JSON, TXT and DB tags. Other JSON metadata is preserved.
        {snapshot && <> Tag field: <code>{snapshot.tag_field}</code>.</>} Captions already loaded by training are unchanged.</p>
      {loading ? <p role="status">Loading annotations…</p> : snapshot && <>
        {!snapshot[target.format].exists && <p className="text-xs text-amber-300">This sidecar does not exist yet. Saving creates JSON and TXT.</p>}
        <textarea ref={textarea} aria-label={`${target.format.toUpperCase()} contents`} spellCheck={false} disabled={saving}
          value={content} onChange={event => { setContent(event.target.value); setSaved(false); }}
          className="w-full min-h-[40vh] flex-1 resize-y bg-gray-950 text-sm font-mono border border-gray-700 rounded p-3 disabled:opacity-60" />
      </>}
      {error && <p role="alert" className="text-sm text-red-300 break-words">{error}</p>}
      {saved && <p role="status" className="text-sm text-green-400">Saved JSON, TXT and DB.</p>}
      <div className="flex justify-end gap-2">
        <button type="button" disabled={saving || loading} onClick={() => {
          if (dirty && !window.confirm("Discard edits and reload current annotations?")) return;
          setSnapshot(null); setReload(value => value + 1);
        }} className="px-3 py-2 bg-gray-700 rounded disabled:opacity-50">Reload</button>
        <button type="button" onClick={close} disabled={saving} className="px-3 py-2 bg-gray-700 rounded disabled:opacity-50">Close</button>
        <button type="button" onClick={() => void save()} disabled={(!dirty && !needsFiles) || loading || saving}
          className="px-3 py-2 bg-blue-600 rounded disabled:opacity-50">{saving ? "Saving…" : "Save JSON + TXT + DB"}</button>
      </div>
    </div>
  </div>;
}
