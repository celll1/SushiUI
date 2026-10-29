"use client";

import { Search, RefreshCw } from "lucide-react";
import { useTagDictionary } from "@/hooks/useTagDictionary";

const categories = ["all", "character", "artist", "copyright", "general", "meta", "model"];

export default function TagDictionaryManager() {
  const view = useTagDictionary();
  const tags = view.data?.tags ?? [];
  const pages = view.data ? Math.max(1, Math.ceil(view.data.total / view.data.page_size)) : null;

  return (
    <section className="bg-gray-800 rounded-lg p-4" aria-label="Tag dictionary">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold">Tag Dictionary</h2>
        <span className="text-sm text-gray-400">Read-only dictionary</span>
      </div>
      <div className="flex flex-wrap gap-2 mb-4">
        <div className="flex-1 relative min-w-48">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-400" />
          <input type="search" aria-label="Search tags" placeholder="Search tags..."
            value={view.query} onChange={event => view.setQuery(event.target.value)}
            className="w-full pl-10 pr-3 py-2 bg-gray-900 border border-gray-700 rounded text-sm" />
        </div>
        <select aria-label="Tag category" value={view.category}
          onChange={event => view.setCategory(event.target.value)}
          className="px-3 py-2 bg-gray-900 border border-gray-700 rounded text-sm">
          {categories.map(category => <option key={category} value={category}>
            {category.charAt(0).toUpperCase() + category.slice(1)}
          </option>)}
        </select>
        <button onClick={view.refresh} className="p-2 rounded bg-gray-700 hover:bg-gray-600"
          title="Refresh tags" aria-label="Refresh tags"><RefreshCw className="h-4 w-4" /></button>
      </div>
      <div className="bg-gray-900/50 rounded overflow-hidden" aria-busy={view.loading}>
        {view.loading ? <p role="status" className="text-center text-gray-400 py-8">Loading tags...</p>
          : view.error ? <div role="alert" className="p-4 text-red-300">
            <p>{view.error}</p><button onClick={view.refresh} className="underline mt-2">Retry</button>
          </div>
          : tags.length === 0 ? <p className="text-center text-gray-400 py-8">No tags found</p>
          : <div className="overflow-x-auto"><table className="w-full text-sm">
            <thead className="bg-gray-800 text-gray-300"><tr>
              <th scope="col" className="text-left p-2">Tag</th>
              <th scope="col" className="text-left p-2">Category</th>
              <th scope="col" className="text-right p-2">Count</th>
              <th scope="col" className="text-center p-2">Source</th>
            </tr></thead>
            <tbody>{tags.map(tag => <tr key={tag.id} className="border-t border-gray-800">
              <td className="p-2">{tag.tag}</td><td className="p-2">{tag.category}</td>
              <td className="p-2 text-right text-gray-400">{tag.count.toLocaleString()}</td>
              <td className="p-2 text-center">{tag.is_official ? "Official" : "Custom"}</td>
            </tr>)}</tbody>
          </table></div>}
      </div>
      <nav aria-label="Dictionary pages" className="flex items-center justify-end gap-3 mt-3 text-sm">
        {view.data && <span>{view.data.total.toLocaleString()} tags · Page {view.page} / {pages}</span>}
        <button disabled={view.loading || view.page <= 1} onClick={() => view.setPage(view.page - 1)}
          className="px-2 py-1 rounded bg-gray-700 disabled:opacity-40">Previous</button>
        <button disabled={view.loading || pages === null || view.page >= pages}
          onClick={() => view.setPage(view.page + 1)}
          className="px-2 py-1 rounded bg-gray-700 disabled:opacity-40">Next</button>
      </nav>
    </section>
  );
}
