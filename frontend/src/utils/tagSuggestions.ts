import { createTagLoadState } from "./tagLoadState";
import { suggestionTagKey as normalizeTag } from "./tagIdentity";

/**
 * Tag suggestion utility for prompt input
 * Loads tag lists from JSON files and provides search functionality
 */

export interface TagData {
  [tag: string]: number; // tag -> count
}

interface TagCategory {
  name: string;
  tags: TagData;
  loaded: boolean;
  index?: Map<string, Array<{ tag: string; normalizedTag: string; count: number }>>;
}

// Progressive loading callbacks
type ProgressCallback = (category: string, loaded: boolean) => void;
const progressCallbacks: Set<ProgressCallback> = new Set();

/**
 * Register a callback to be called when a category finishes loading
 */
export function onCategoryLoaded(callback: ProgressCallback): () => void {
  progressCallbacks.add(callback);
  return () => progressCallbacks.delete(callback);
}

/**
 * Notify all progress callbacks
 */
function notifyProgress(category: string, loaded: boolean): void {
  progressCallbacks.forEach(cb => cb(category, loaded));
}

/**
 * Get loading status of all categories
 */
export function getCategoriesLoadStatus(): Record<string, boolean> {
  return {
    general: categories.general?.loaded || false,
    character: categories.character?.loaded || false,
    artist: categories.artist?.loaded || false,
    copyright: categories.copyright?.loaded || false,
    meta: categories.meta?.loaded || false,
    model: categories.model?.loaded || false,
    other_names: otherNamesLoaded,
  };
}

// Category priority order (higher priority = more specific)
// When a tag exists in multiple categories, the higher priority category is used
const CATEGORY_PRIORITY: Record<string, number> = {
  character: 6,  // Highest priority
  copyright: 5,
  artist: 4,
  meta: 3,
  model: 2,
  general: 1,    // Lowest priority
};

const categories: Record<string, TagCategory> = {
  general: { name: "General", tags: {}, loaded: false },
  character: { name: "Character", tags: {}, loaded: false },
  artist: { name: "Artist", tags: {}, loaded: false },
  copyright: { name: "Copyright", tags: {}, loaded: false },
  meta: { name: "Meta", tags: {}, loaded: false },
  model: { name: "Model", tags: {}, loaded: false },
};

// Tag other names (aliases in different languages)
interface TagOtherNames {
  [tag: string]: string[]; // original tag -> other names
}

let tagOtherNames: TagOtherNames = {};
let otherNamesIndex: Map<string, { originalTag: string; displayName: string }> = new Map(); // normalized other_name -> {original tag, display name}
let otherNamesBucketIndex: Map<string, Array<{ normalizedAlias: string; originalTag: string; displayName: string }>> = new Map(); // prefix2 -> alias entries
let otherNamesLoaded = false;

// Flat reverse-lookup index: normalizedTag -> {category name, priority, count}
// Rebuilt whenever more categories become available. Enables O(1) exact-match
// lookup in getCategoriesForTags and alias count resolution.
let _tagLookupIndex: Map<string, { category: string; priority: number; count: number }> | null = null;
// Number of loaded categories at the time _tagLookupIndex was last built. Used
// to detect a partially-built index (e.g. when the first load happened before
// the backend taglist endpoints were ready) and rebuild once more load.
let _tagLookupIndexCategoryCount = -1;

function buildTagLookupIndex(): Map<string, { category: string; priority: number; count: number }> {
  const index = new Map<string, { category: string; priority: number; count: number }>();
  // Insert in ascending priority order so higher-priority categories overwrite lower ones
  const sorted = Object.entries(categories).sort(
    ([a], [b]) => (CATEGORY_PRIORITY[a] || 0) - (CATEGORY_PRIORITY[b] || 0)
  );
  for (const [categoryKey, category] of sorted) {
    if (!category.loaded || !category.tags) continue;
    const priority = CATEGORY_PRIORITY[categoryKey] || 0;
    for (const [tag, count] of Object.entries(category.tags)) {
      index.set(normalizeTag(tag), { category: category.name, priority, count });
    }
  }
  // Special tags override everything
  for (const specialTag of [...SPECIAL_TAGS.rating, ...SPECIAL_TAGS.quality]) {
    index.set(normalizeTag(specialTag.tag), { category: specialTag.category, priority: 999, count: -1 });
  }
  console.log(`[TagSuggestions] Built tag lookup index: ${index.size} entries`);
  return index;
}

// Recent tag history management
const RECENT_TAGS_KEY = 'tag_suggestion_recent_tags';
const MAX_RECENT_TAGS = 100;

// In-memory caches for localStorage reads (avoid repeated reads on every keystroke)
let _minCountCached = 50;
let _minCountCachedAt = 0;
let _recentTagsCached: string[] = [];
let _recentTagsCachedAt = 0;

function getMinCount(): number {
  if (typeof window === 'undefined') return 50;
  const now = Date.now();
  if (now - _minCountCachedAt > 1000) {
    _minCountCached = parseInt(localStorage.getItem('tag_suggestion_min_count') || '50');
    _minCountCachedAt = now;
  }
  return _minCountCached;
}

function getRecentTagsCached(): string[] {
  if (typeof window === 'undefined') return [];
  const now = Date.now();
  if (now - _recentTagsCachedAt > 500) {
    _recentTagsCached = getRecentTags();
    _recentTagsCachedAt = now;
  }
  return _recentTagsCached;
}

/**
 * Get recent tags from localStorage
 */
function getRecentTags(): string[] {
  if (typeof window === 'undefined') return [];
  try {
    const stored = localStorage.getItem(RECENT_TAGS_KEY);
    return stored ? JSON.parse(stored) : [];
  } catch (error) {
    console.error('[TagSuggestions] Failed to load recent tags:', error);
    return [];
  }
}

/**
 * Add a tag to recent history (called when user confirms a tag)
 */
export function addToRecentTags(tag: string): void {
  if (typeof window === 'undefined') return;

  const recent = getRecentTags();
  const filtered = recent.filter(t => t !== tag);
  filtered.unshift(tag);
  // Keep only MAX_RECENT_TAGS
  const trimmed = filtered.slice(0, MAX_RECENT_TAGS);

  localStorage.setItem(RECENT_TAGS_KEY, JSON.stringify(trimmed));
  _recentTagsCachedAt = 0; // invalidate cache
}

/**
 * Remove a tag from recent history
 */
export function removeFromRecentTags(tag: string): void {
  if (typeof window === 'undefined') return;

  const recent = getRecentTags();
  const filtered = recent.filter(t => t !== tag);
  localStorage.setItem(RECENT_TAGS_KEY, JSON.stringify(filtered));
  _recentTagsCachedAt = 0; // invalidate cache
}

export { suggestionTagKey as normalizeTagForMatching } from "./tagIdentity";

// IndexedDB cache for tag indices
const DB_NAME = 'TagSuggestionsCache';
const DB_VERSION = 1;
const STORE_NAME = 'tagIndices';

interface CachedIndex {
  category: string;
  hash: string;
  index: unknown;
  timestamp: number;
  fileModTime?: number; // File modification timestamp from server (ms)
  indexVersion?: number;
}

// 2: buckets also hold each tag under the prefix of every later word.
const TAG_INDEX_VERSION = 2;

function restoreTagIndex(value: unknown): NonNullable<TagCategory["index"]> | null {
  if (!Array.isArray(value)) return null;
  const index: NonNullable<TagCategory["index"]> = new Map();
  for (const row of value) {
    if (!Array.isArray(row) || typeof row[0] !== "string" || !Array.isArray(row[1])) return null;
    const entries: Array<{ tag: string; normalizedTag: string; count: number }> = [];
    for (const entry of row[1]) {
      if (!entry || typeof entry.tag !== "string" || typeof entry.count !== "number") return null;
      entries.push({ tag: entry.tag, count: entry.count,
        normalizedTag: typeof entry.normalizedTag === "string" ? entry.normalizedTag : normalizeTag(entry.tag) });
    }
    index.set(row[0], entries);
  }
  return index;
}

function restoreAliasIndex(value: unknown): typeof otherNamesIndex | null {
  if (!Array.isArray(value)) return null;
  const index: typeof otherNamesIndex = new Map();
  for (const row of value) {
    if (!Array.isArray(row) || typeof row[0] !== "string") return null;
    const entry = row[1];
    if (!entry || typeof entry.originalTag !== "string" || typeof entry.displayName !== "string") return null;
    index.set(row[0], { originalTag: entry.originalTag, displayName: entry.displayName });
  }
  return index;
}

/**
 * Calculate SHA-256 hash of JSON data
 * Falls back to simple hash if crypto.subtle is not available (HTTP context)
 */
async function calculateHash(data: any): Promise<string> {
  const jsonString = JSON.stringify(data);

  // Check if crypto.subtle is available (HTTPS or localhost only)
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    try {
      const encoder = new TextEncoder();
      const dataBuffer = encoder.encode(jsonString);
      const hashBuffer = await crypto.subtle.digest('SHA-256', dataBuffer);
      const hashArray = Array.from(new Uint8Array(hashBuffer));
      return hashArray.map(b => b.toString(16).padStart(2, '0')).join('');
    } catch (e) {
      console.warn('[TagSuggestions] crypto.subtle.digest failed, using fallback hash');
    }
  }

  // Fallback: simple string hash for HTTP contexts (insecure but functional)
  let hash = 0;
  for (let i = 0; i < jsonString.length; i++) {
    const char = jsonString.charCodeAt(i);
    hash = ((hash << 5) - hash) + char;
    hash = hash & hash; // Convert to 32-bit integer
  }
  return Math.abs(hash).toString(16);
}

/**
 * Open IndexedDB connection
 */
function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);

    request.onupgradeneeded = (event) => {
      const db = (event.target as IDBOpenDBRequest).result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'category' });
      }
    };
  });
}

/**
 * Get cached index from IndexedDB
 */
async function getCachedIndex(category: string): Promise<CachedIndex | null> {
  if (typeof window === 'undefined') return null;

  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(STORE_NAME, 'readonly');
      const store = transaction.objectStore(STORE_NAME);
      const request = store.get(category);

      request.onsuccess = () => resolve(request.result || null);
      request.onerror = () => reject(request.error);
    });
  } catch (error) {
    console.error(`[TagSuggestions] Failed to get cached index for ${category}:`, error);
    return null;
  }
}

/**
 * Save index to IndexedDB cache
 */
async function saveCachedIndex(cached: CachedIndex): Promise<void> {
  if (typeof window === 'undefined') return;

  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(STORE_NAME, 'readwrite');
      const store = transaction.objectStore(STORE_NAME);
      const request = store.put(cached);

      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
  } catch (error) {
    console.error(`[TagSuggestions] Failed to save cached index for ${cached.category}:`, error);
  }
}

/**
 * Convert tag from storage format (aaaa_bbbb_(cccc)) to display format (aaaa bbbb \(cccc\))
 */
export function formatTagForDisplay(tag: string): string {
  // Replace underscores with spaces, except those in parentheses
  // Escape parentheses with backslash
  return tag
    .replace(/_/g, " ")
    .replace(/\(/g, "\\(")
    .replace(/\)/g, "\\)");
}

/**
 * Fetch file modification timestamps from server
 */
async function fetchFileTimestamps(): Promise<Record<string, number>> {
  try {
    const response = await fetch('/api/v1/taglist/timestamps');
    if (!response.ok) {
      console.error('[TagSuggestions] Failed to fetch timestamps');
      return {};
    }
    return await response.json();
  } catch (error) {
    console.error('[TagSuggestions] Error fetching timestamps:', error);
    return {};
  }
}

/**
 * Build index for fast prefix lookup
 * Groups tags by their first 2 normalized characters, sorted by count descending.
 * Each entry pre-stores normalizedTag to avoid repeated normalizeTag() calls in searchTags.
 */
function buildIndex(tags: TagData, categoryName: string): Map<string, Array<{ tag: string; normalizedTag: string; count: number }>> {
  const index = new Map<string, Array<{ tag: string; normalizedTag: string; count: number }>>();

  for (const [tag, count] of Object.entries(tags)) {
    const normalized = normalizeTag(tag);
    const entry = { tag, normalizedTag: normalized, count };
    // Every word start is a key, so "hair" finds "long hair" (prefix of the whole tag first).
    const keys = new Set<string>();
    let wordStart = 0;
    for (const word of normalized.split(" ")) {
      if (word) keys.add(normalized.substring(wordStart, wordStart + Math.min(2, word.length)));
      wordStart += word.length + 1;
    }
    for (const key of keys) {
      if (!index.has(key)) {
        index.set(key, []);
      }
      index.get(key)!.push(entry);
    }
  }

  // Pre-sort each bucket by count descending to avoid O(n log n) sort on every searchTags call
  for (const bucket of index.values()) {
    bucket.sort((a, b) => b.count - a.count);
  }

  console.log(`[TagSuggestions] Built index for ${categoryName}: ${index.size} prefix groups`);
  return index;
}

/**
 * Build prefix-bucketed index for alias (other names) fast lookup.
 * Reduces alias scan from O(total_aliases) to O(aliases_in_prefix_bucket).
 */
function buildOtherNamesBucketIndex(): Map<string, Array<{ normalizedAlias: string; originalTag: string; displayName: string }>> {
  const index = new Map<string, Array<{ normalizedAlias: string; originalTag: string; displayName: string }>>();
  for (const [normalizedAlias, data] of otherNamesIndex.entries()) {
    const prefix = normalizedAlias.substring(0, Math.min(2, normalizedAlias.length));
    if (!index.has(prefix)) index.set(prefix, []);
    index.get(prefix)!.push({ normalizedAlias, originalTag: data.originalTag, displayName: data.displayName });
  }
  console.log(`[TagSuggestions] Built alias bucket index: ${index.size} prefix groups`);
  return index;
}

/**
 * Load tags from a specific category with timestamp-based caching
 */
async function loadCategory(category: keyof typeof categories, fileTimestamps?: Record<string, number>): Promise<void> {
  if (categories[category].loaded) {
    return;
  }

  try {
    console.log(`[TagSuggestions] Loading ${category} tags`);
    const startTime = performance.now();

    const fileModTime = fileTimestamps?.[category];

    const cached = await getCachedIndex(category);
    const restoredIndex = cached && restoreTagIndex(cached.index);

    // If cache exists and file hasn't been modified, use cache without fetching
    if (cached && restoredIndex && fileModTime && cached.fileModTime === fileModTime
        && cached.indexVersion === TAG_INDEX_VERSION) {
      console.log(`[TagSuggestions] Using cached index for ${category} (file unchanged, ${fileModTime})`);
      const index = restoredIndex;

      // We don't have the actual tag data, but we can reconstruct it from the index
      const tags: TagData = {};
      for (const entries of index) {
        for (const { tag, count } of entries[1]) {
          tags[tag] = count;
        }
      }

      categories[category].tags = tags;
      categories[category].index = index;
      categories[category].loaded = true;

      const elapsed = (performance.now() - startTime).toFixed(0);
      console.log(`[TagSuggestions] Loaded ${Object.keys(tags).length} tags for ${category} from cache in ${elapsed}ms`);

      notifyProgress(category, true);
      return;
    }

    // Cache miss or file changed - fetch from server
    console.log(`[TagSuggestions] Fetching ${category} tags from server (${cached ? 'file changed' : 'no cache'})`);
    const response = await fetch(`/api/v1/taglist/${category}`);
    if (!response.ok) {
      console.error(`[TagSuggestions] Failed to load ${category} tags: HTTP ${response.status}`);
      return;
    }

    const data: TagData = await response.json();
    const dataHash = await calculateHash(data);

    console.log(`[TagSuggestions] Building new index for ${category}`);
    const index = buildIndex(data, category);

    // Save to cache with file modification time
    const serializedIndex: Array<[string, Array<{ tag: string; normalizedTag: string; count: number }>]> = Array.from(index.entries());
    await saveCachedIndex({
      category,
      hash: dataHash,
      index: serializedIndex,
      timestamp: Date.now(),
      fileModTime: fileModTime || Date.now(),
      indexVersion: TAG_INDEX_VERSION,
    });
    console.log(`[TagSuggestions] Cached index saved for ${category} (mtime: ${fileModTime})`);

    categories[category].tags = data;
    categories[category].index = index;
    categories[category].loaded = true;

    const elapsed = (performance.now() - startTime).toFixed(0);
    console.log(`[TagSuggestions] Loaded ${Object.keys(data).length} tags for ${category} in ${elapsed}ms`);

    // Notify progress callbacks
    notifyProgress(category, true);
  } catch (error) {
    console.error(`Failed to load ${category} tags:`, error);
    notifyProgress(category, false);
  }
}

/**
 * Load tag other names (aliases in different languages) with timestamp-based caching
 */
async function loadTagOtherNames(fileTimestamps?: Record<string, number>): Promise<void> {
  if (otherNamesLoaded) {
    return;
  }

  try {
    console.log('[TagSuggestions] Loading tag other names');
    const startTime = performance.now();

    const fileModTime = fileTimestamps?.['other_names'];

    const cached = await getCachedIndex('other_names');
    const restoredIndex = cached && restoreAliasIndex(cached.index);

    // If cache exists and file hasn't been modified, use cache without fetching
    if (cached && restoredIndex && fileModTime && cached.fileModTime === fileModTime) {
      console.log(`[TagSuggestions] Using cached index for other_names (file unchanged, ${fileModTime})`);
      const index = restoredIndex;

      // Reconstruct tagOtherNames from index (reverse lookup)
      const data: TagOtherNames = {};
      for (const [normalizedOtherName, { originalTag, displayName }] of index.entries()) {
        if (!data[originalTag]) {
          data[originalTag] = [];
        }
        if (!data[originalTag].includes(displayName)) {
          data[originalTag].push(displayName);
        }
      }

      tagOtherNames = data;
      otherNamesIndex = index;
      otherNamesBucketIndex = buildOtherNamesBucketIndex();
      otherNamesLoaded = true;

      const elapsed = (performance.now() - startTime).toFixed(0);
      console.log(`[TagSuggestions] Loaded ${Object.keys(data).length} tags with other names from cache in ${elapsed}ms`);

      notifyProgress('other_names', true);
      return;
    }

    // Cache miss or file changed - fetch from server
    console.log(`[TagSuggestions] Fetching tag other names from server (${cached ? 'file changed' : 'no cache'})`);
    const response = await fetch('/api/v1/tagother/tag_other_names');
    if (!response.ok) {
      console.error(`[TagSuggestions] Failed to load tag other names: HTTP ${response.status}`);
      return;
    }

    const data: TagOtherNames = await response.json();
    const dataHash = await calculateHash(data);

    console.log(`[TagSuggestions] Building new index for other_names`);
    const index = new Map<string, { originalTag: string; displayName: string }>();
    for (const [originalTag, otherNames] of Object.entries(data)) {
      for (const otherName of otherNames) {
        const normalized = normalizeTag(otherName);
        index.set(normalized, { originalTag, displayName: otherName });
      }
    }

    // Save to cache with file modification time
    const serializedIndex = Array.from(index.entries());
    await saveCachedIndex({
      category: 'other_names',
      hash: dataHash,
      index: serializedIndex,
      timestamp: Date.now(),
      fileModTime: fileModTime || Date.now()
    });
    console.log(`[TagSuggestions] Cached index saved for other_names (mtime: ${fileModTime})`);

    tagOtherNames = data;
    otherNamesIndex = index;
    otherNamesBucketIndex = buildOtherNamesBucketIndex();
    otherNamesLoaded = true;

    const elapsed = (performance.now() - startTime).toFixed(0);
    console.log(`[TagSuggestions] Loaded ${Object.keys(data).length} tags with other names, ${otherNamesIndex.size} total aliases in ${elapsed}ms`);

    // Notify progress callbacks
    notifyProgress('other_names', true);
  } catch (error) {
    console.error('Failed to load tag other names:', error);
    notifyProgress('other_names', false);
  }
}

/**
 * Load all tag categories with timestamp-based caching
 * Each category will trigger onCategoryLoaded callback when it finishes
 * Fetches file timestamps first to avoid unnecessary data fetches
 */
async function loadTagLists(): Promise<void> {
  console.log('[TagSuggestions] Fetching file timestamps...');
  const fileTimestamps = await fetchFileTimestamps();
  console.log('[TagSuggestions] File timestamps:', fileTimestamps);

  const promises = [
    ...Object.keys(categories).map((cat) => loadCategory(cat as keyof typeof categories, fileTimestamps)),
    loadTagOtherNames(fileTimestamps)
  ];

  // Wait for all to complete (though UI can update progressively via callbacks)
  await Promise.all(promises);
  console.log('[TagSuggestions] All tag categories loaded');

  // Build (or rebuild) the flat reverse-lookup index for O(1) categorization.
  // Rebuild when MORE categories are now loaded than when we last built — this
  // self-heals a partial index from an earlier call where some taglist fetches
  // failed (e.g. backend not yet ready). Without this, a once-built partial
  // index would persist for the whole SPA session (no full page reload), making
  // every non-rating/quality tag show as "Unknown".
  const loadedCount = Object.values(categories).filter(c => c.loaded).length;
  if (!_tagLookupIndex || loadedCount > _tagLookupIndexCategoryCount) {
    _tagLookupIndex = buildTagLookupIndex();
    _tagLookupIndexCategoryCount = loadedCount;
  }
}

// One in-flight load and a reusable snapshot survive provider remounts.
const tagLoadState = createTagLoadState(loadTagLists, getCategoriesLoadStatus,
  listener => onCategoryLoaded(listener));
export const loadAllTags = () => tagLoadState.ensure();
export const retryTagLists = () => tagLoadState.ensure(true);
export const getTagLoadSnapshot = tagLoadState.getSnapshot;
export const subscribeTagLoadState = tagLoadState.subscribe;

// Special tags that should always be available
// Must match backend/core/training/tag_group_utils.py hardcoded tags
const SPECIAL_TAGS = {
  rating: [
    { tag: "general", category: "Rating" },
    { tag: "sensitive", category: "Rating" },
    { tag: "questionable", category: "Rating" },
    { tag: "explicit", category: "Rating" },
    { tag: "rating:general", category: "Rating" },
    { tag: "rating:sensitive", category: "Rating" },
    { tag: "rating:questionable", category: "Rating" },
    { tag: "rating:explicit", category: "Rating" },
  ],
  quality: [
    { tag: "best quality", category: "Quality" },
    { tag: "high quality", category: "Quality" },
    { tag: "great quality", category: "Quality" },
    { tag: "amazing quality", category: "Quality" },
    { tag: "masterpiece", category: "Quality" },
    { tag: "normal quality", category: "Quality" },
    { tag: "medium quality", category: "Quality" },
    { tag: "low quality", category: "Quality" },
    { tag: "bad quality", category: "Quality" },
    { tag: "worst quality", category: "Quality" },
  ],
};

// Pre-computed normalized special tags for fast startsWith check in searchTags
const SPECIAL_TAGS_NORMALIZED = [...SPECIAL_TAGS.rating, ...SPECIAL_TAGS.quality].map(st => ({
  ...st,
  normalizedTag: normalizeTag(st.tag),
}));

export type TagFilterMode = 'all' | 'categories_only' | 'other_names_only' | string; // string for category keys

// Server-side tag search & category resolution caches. Avoids downloading
// 28+ MB of taglist / alias JSON to the browser on page load.
export interface TagSearchResult {
  tag: string;
  count: number;
  category: string;
  alias?: string;
}

const SERVER_SEARCH_CACHE_MAX = 200;
const SERVER_SEARCH_TTL_MS = 60_000;
const _serverSearchCache = new Map<string, { at: number; results: TagSearchResult[] }>();
const _serverSearchInFlight = new Map<string, Promise<TagSearchResult[] | null>>();
let _serverSearchSupported: boolean | null = null;

// Per-normalized-tag category cache populated via POST /api/v1/tags/resolve-categories.
const _resolvedCategoryCache = new Map<string, string>();
let _serverResolveSupported: boolean | null = null;

function _authHeaders(): Record<string, string> {
  if (typeof window === "undefined") return {};
  try {
    const token = sessionStorage.getItem("auth_token");
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch {
    return {};
  }
}

function _applyRecentTagPriority(
  results: TagSearchResult[],
  normalizedInput: string,
  limit: number
): TagSearchResult[] {
  const recentTags = getRecentTagsCached();
  if (recentTags.length === 0) return results.slice(0, limit);
  const recentRank = new Map<string, number>();
  recentTags.forEach((tag, idx) => recentRank.set(tag, idx));
  const exactTarget = normalizedInput.trim();
  const indexed = results.map((item, origIdx) => ({ item, origIdx }));
  indexed.sort((a, b) => {
    if (a.item.count === -1 && b.item.count !== -1) return -1;
    if (a.item.count !== -1 && b.item.count === -1) return 1;
    if (a.item.count === -1 && b.item.count === -1) return a.origIdx - b.origIdx;

    const aExact = normalizeTag(a.item.tag) === exactTarget;
    const bExact = normalizeTag(b.item.tag) === exactTarget;
    if (aExact !== bExact) return aExact ? -1 : 1;

    const aRank = recentRank.get(a.item.tag);
    const bRank = recentRank.get(b.item.tag);
    if (aRank !== undefined && bRank === undefined) return -1;
    if (aRank === undefined && bRank !== undefined) return 1;
    if (aRank !== undefined && bRank !== undefined) return aRank - bRank;

    return a.origIdx - b.origIdx;
  });
  return indexed.slice(0, limit).map(({ item }) => item);
}

async function _searchTagsServer(
  input: string,
  limit: number,
  filterMode: TagFilterMode,
  minCount: number
): Promise<TagSearchResult[] | null> {
  if (_serverSearchSupported === false) return null;
  const requestLimit = Math.min(100, Math.max(limit * 2, 40));
  const cacheKey = `${input}\0${filterMode}\0${minCount}\0${requestLimit}`;
  const now = Date.now();
  const cached = _serverSearchCache.get(cacheKey);
  if (cached && now - cached.at < SERVER_SEARCH_TTL_MS) {
    return cached.results;
  }
  const existing = _serverSearchInFlight.get(cacheKey);
  if (existing) return existing;

  const task = (async (): Promise<TagSearchResult[] | null> => {
    try {
      const params = new URLSearchParams({
        q: input,
        limit: String(requestLimit),
        filter_mode: String(filterMode),
        min_count: String(minCount),
      });
      const response = await fetch(`/api/v1/tags/search?${params.toString()}`, {
        headers: _authHeaders(),
      });
      if (response.status === 404 || response.status === 405) {
        _serverSearchSupported = false;
        return null;
      }
      if (!response.ok) return null;
      const data = await response.json();
      if (!data || !Array.isArray(data.results)) {
        _serverSearchSupported = false;
        return null;
      }
      _serverSearchSupported = true;
      const results: TagSearchResult[] = data.results;
      if (_serverSearchCache.size >= SERVER_SEARCH_CACHE_MAX) {
        const oldestKey = _serverSearchCache.keys().next().value;
        if (oldestKey !== undefined) _serverSearchCache.delete(oldestKey);
      }
      _serverSearchCache.set(cacheKey, { at: Date.now(), results });
      return results;
    } catch {
      return null;
    } finally {
      _serverSearchInFlight.delete(cacheKey);
    }
  })();
  _serverSearchInFlight.set(cacheKey, task);
  return task;
}

/**
 * Get the filter cycle (all modes available via server-side search, or loaded local categories).
 */
function getFilterCycle(): TagFilterMode[] {
  if (_serverSearchSupported !== false) {
    return [
      'all',
      'categories_only',
      ...Object.keys(categories),
      'other_names_only',
    ];
  }
  const cycle: TagFilterMode[] = ['all', 'categories_only'];

  for (const categoryKey of Object.keys(categories)) {
    if (categories[categoryKey].loaded) {
      cycle.push(categoryKey);
    }
  }

  if (otherNamesLoaded) {
    cycle.push('other_names_only');
  }

  return cycle;
}

/**
 * Get the next filter mode in the cycle
 */
export function getNextFilterMode(current: TagFilterMode): TagFilterMode {
  const cycle = getFilterCycle();
  const currentIndex = cycle.indexOf(current);
  if (currentIndex === -1) {
    return 'all'; // Fallback
  }
  return cycle[(currentIndex + 1) % cycle.length];
}

/**
 * Get the previous filter mode in the cycle
 */
export function getPreviousFilterMode(current: TagFilterMode): TagFilterMode {
  const cycle = getFilterCycle();
  const currentIndex = cycle.indexOf(current);
  if (currentIndex === -1) {
    return 'all'; // Fallback
  }
  return cycle[(currentIndex - 1 + cycle.length) % cycle.length];
}

/**
 * Get display name for filter mode
 */
export function getFilterDisplayName(mode: TagFilterMode): string {
  if (mode === 'all') return 'All Tags';
  if (mode === 'categories_only') return 'Categories Only';
  if (mode === 'other_names_only') return 'Other Names Only';

  if (categories[mode]) {
    return categories[mode].name;
  }

  return mode; // Fallback
}

/**
 * Search for tags matching the input (optimized with indexing)
 * @param input - User input (can be in any format: aaaa_bbbb_(c, aaaa bbbb \(c, etc.)
 * @param limit - Maximum number of results
 * @param filterMode - Filter mode to apply
 * @returns Array of matching tags with their counts, sorted by count (descending)
 */
export async function searchTags(
  input: string,
  limit: number = 20,
  filterMode: TagFilterMode = 'all'
): Promise<Array<{ tag: string; count: number; category: string; alias?: string }>> {
  if (!input.trim()) {
    return [];
  }

  const minCount = getMinCount();
  // A trailing space or underscore asks for the word to end there: "long " finds "long hair", not "longcat".
  const normalizedInput = normalizeTag(input) + (/[ _]$/.test(input) ? " " : "");

  // Prefer server-side search (transfers ~1-2 KB instead of downloading 28+ MB taglists).
  const serverResults = await _searchTagsServer(input, limit, filterMode, minCount);
  if (serverResults !== null) {
    return _applyRecentTagPriority(serverResults, normalizedInput, limit);
  }

  // Fallback for older backends without GET /api/v1/tags/search.
  await loadAllTags();

  const searchStartTime = performance.now();
  const wordMatches = new Set<string>();
  const results: Array<{ tag: string; count: number; category: string; alias?: string }> = [];

  const shouldIncludeSpecialTags = filterMode === 'all' || filterMode === 'categories_only';
  const shouldIncludeCategoryTags = filterMode === 'all' || filterMode === 'categories_only' || categories[filterMode as string];
  const shouldIncludeOtherNames = filterMode === 'all' || filterMode === 'other_names_only';

  // Search special tags first (if allowed by filter) — use pre-normalized list
  if (shouldIncludeSpecialTags) {
    for (const { tag, category, normalizedTag } of SPECIAL_TAGS_NORMALIZED) {
      if (normalizedTag.startsWith(normalizedInput)) {
        results.push({ tag, count: -1, category });
      }
    }
  }

  const searchPrefix = normalizedInput.substring(0, Math.min(2, normalizedInput.length));
  let totalScanned = 0;

  // Track tags found in multiple categories to apply priority
  const tagMap = new Map<string, { tag: string; count: number; category: string; categoryKey: string }>();

  // Search in categories using index (if allowed by filter)
  if (shouldIncludeCategoryTags) {
    for (const [categoryKey, category] of Object.entries(categories)) {
      if (!category.loaded || !category.index) {
        continue;
      }

      // Skip this category if filtering for a specific category
      if (filterMode !== 'all' && filterMode !== 'categories_only' && categoryKey !== filterMode) {
        continue;
      }

      // Get all tags that start with the same 2-character prefix
      const candidates = category.index.get(searchPrefix) || [];
      totalScanned += candidates.length;

      for (const { tag, normalizedTag: nt, count } of candidates) {
        // Buckets are pre-sorted by count desc; once count drops below minCount we can stop
        if (count < minCount && count !== 0) {
          continue;
        }

        // Skip deprecated tags (count = 0)
        if (count === 0) {
          continue;
        }

        // Use pre-stored normalizedTag; fallback for entries loaded from old IndexedDB caches
        const normalizedTag = nt ?? normalizeTag(tag);

        const wordMatch = !normalizedTag.startsWith(normalizedInput)
          && normalizedTag.includes(" " + normalizedInput);
        if (normalizedTag.startsWith(normalizedInput) || wordMatch) {
          if (wordMatch) wordMatches.add(tag);
          // Check if tag already exists in results from a different category
          const existing = tagMap.get(tag);

          if (existing) {
            // Tag exists in multiple categories - use priority
            const existingPriority = CATEGORY_PRIORITY[existing.categoryKey] || 0;
            const currentPriority = CATEGORY_PRIORITY[categoryKey] || 0;

            // Replace with higher priority category
            if (currentPriority > existingPriority) {
              tagMap.set(tag, {
                tag,
                count,
                category: category.name,
                categoryKey,
              });
            }
          } else {
            // New tag - add to map
            tagMap.set(tag, {
              tag,
              count,
              category: category.name,
              categoryKey,
            });
          }
        }
      }
    }

    for (const { tag, count, category } of tagMap.values()) {
      results.push({ tag, count, category });
    }
  }

  // Search in tag other names (aliases) - partial match (if allowed by filter)
  if (shouldIncludeOtherNames && otherNamesLoaded) {
    // Pre-populate seen set from direct category results to prevent alias duplicates
    const seenOriginalTags = new Set<string>(results.filter(r => !r.alias).map(r => r.tag));

    // Two-pass collection: starts-with first (higher priority), then partial-contains
    const aliasStartsWith: Array<{ tag: string; count: number; category: string; alias: string }> = [];
    const aliasPartial: Array<{ tag: string; count: number; category: string; alias: string }> = [];

    // Use prefix bucket index: O(aliases_in_bucket) instead of O(all_aliases)
    const aliasPrefix = normalizedInput.substring(0, Math.min(2, normalizedInput.length));
    const aliasCandidates = otherNamesBucketIndex.get(aliasPrefix) || [];

    for (const { normalizedAlias, originalTag, displayName } of aliasCandidates) {
      if (seenOriginalTags.has(originalTag)) continue;

      const isStartsWith = normalizedAlias.startsWith(normalizedInput);
      const isPartial = !isStartsWith && normalizedAlias.includes(normalizedInput);
      if (!isStartsWith && !isPartial) continue;

      // Use _tagLookupIndex for O(1) count+category lookup instead of O(6) categories scan
      let count = 0;
      let categoryName = "Other Names";
      const lookupEntry = _tagLookupIndex?.get(normalizeTag(originalTag));
      if (lookupEntry) {
        count = lookupEntry.count;
        categoryName = lookupEntry.category;
      }

      const entry = { tag: originalTag, count, category: categoryName, alias: displayName };
      if (isStartsWith) aliasStartsWith.push(entry);
      else aliasPartial.push(entry);
    }

    // Merge starts-with before partial; deduplicate by originalTag
    for (const entry of [...aliasStartsWith, ...aliasPartial]) {
      if (!seenOriginalTags.has(entry.tag)) {
        seenOriginalTags.add(entry.tag);
        results.push(entry);
      }
    }
  }

  const searchTime = (performance.now() - searchStartTime).toFixed(2);
  console.log(`[TagSuggestions] Found ${results.length} matches in ${searchTime}ms (scanned ${totalScanned} tags, min count: ${minCount})`);

  const recentTags = getRecentTagsCached();
  const recentTagsSet = new Set(recentTags);

  const sorted = results.sort((a, b) => {
    // Special tags (count = -1) come first
    if (a.count === -1 && b.count !== -1) return -1;
    if (a.count !== -1 && b.count === -1) return 1;
    if (a.count === -1 && b.count === -1) return 0;

    // An exact tag precedes everything else that matched.
    const aExact = normalizeTag(a.tag) === normalizedInput.trim();
    const bExact = normalizeTag(b.tag) === normalizedInput.trim();
    if (aExact !== bExact) return aExact ? -1 : 1;

    // Recent tags come next (maintain their order from history)
    const aIsRecent = recentTagsSet.has(a.tag);
    const bIsRecent = recentTagsSet.has(b.tag);

    if (aIsRecent && !bIsRecent) return -1;
    if (!aIsRecent && bIsRecent) return 1;
    if (aIsRecent && bIsRecent) {
      // Both are recent, sort by recency (earlier in array = more recent)
      return recentTags.indexOf(a.tag) - recentTags.indexOf(b.tag);
    }

    // Whole-tag prefixes before matches that start at a later word
    const aWord = wordMatches.has(a.tag);
    const bWord = wordMatches.has(b.tag);
    if (aWord !== bWord) return aWord ? 1 : -1;

    // Otherwise sort by count
    return b.count - a.count;
  });

  return sorted.slice(0, limit);
}

/**
 * Get categories for multiple tags efficiently (batch operation)
 * This is much faster than calling searchTags multiple times
 * @param tags - Array of tags to categorize
 * @returns Map of tag -> category
 */
export async function getCategoriesForTags(tags: string[]): Promise<Map<string, string>> {
  const result = new Map<string, string>();
  if (tags.length === 0) return result;

  // If the legacy local index is already populated, resolve locally at zero network cost.
  if (_tagLookupIndex) {
    for (const tag of tags) {
      const entry = _tagLookupIndex.get(normalizeTag(tag));
      result.set(tag, entry ? entry.category : "Unknown");
    }
    return result;
  }

  // Seed special tags into the per-tag category cache once.
  if (_resolvedCategoryCache.size === 0) {
    for (const st of SPECIAL_TAGS_NORMALIZED) {
      _resolvedCategoryCache.set(st.normalizedTag, st.category);
    }
  }

  // Prefer POST /api/v1/tags/resolve-categories over downloading the full 28+ MB taglists.
  if (_serverResolveSupported !== false) {
    const missingByNorm = new Map<string, string>();
    for (const tag of tags) {
      const norm = normalizeTag(tag);
      const cached = _resolvedCategoryCache.get(norm);
      if (cached !== undefined) {
        result.set(tag, cached);
      } else if (!missingByNorm.has(norm)) {
        missingByNorm.set(norm, tag);
      }
    }

    if (missingByNorm.size === 0) {
      return result;
    }

    const toResolve = Array.from(missingByNorm.values());
    let serverOk = true;
    try {
      const CHUNK_SIZE = 1000;
      for (let i = 0; i < toResolve.length; i += CHUNK_SIZE) {
        const chunk = toResolve.slice(i, i + CHUNK_SIZE);
        const response = await fetch("/api/v1/tags/resolve-categories", {
          method: "POST",
          headers: { "Content-Type": "application/json", ..._authHeaders() },
          body: JSON.stringify({ tags: chunk }),
        });
        if (response.status === 404 || response.status === 405) {
          _serverResolveSupported = false;
          serverOk = false;
          break;
        }
        if (!response.ok) {
          serverOk = false;
          break;
        }
        const data = await response.json();
        if (!data || !Array.isArray(data.results)) {
          _serverResolveSupported = false;
          serverOk = false;
          break;
        }
        _serverResolveSupported = true;
        for (const item of data.results as Array<{ tag: string; category: string; normalized?: string }>) {
          const norm = typeof item.normalized === "string" ? item.normalized : normalizeTag(item.tag);
          _resolvedCategoryCache.set(norm, item.category || "Unknown");
        }
      }
    } catch {
      serverOk = false;
    }

    if (serverOk) {
      for (const tag of tags) {
        if (!result.has(tag)) {
          result.set(tag, _resolvedCategoryCache.get(normalizeTag(tag)) || "Unknown");
        }
      }
      return result;
    }
  }

  // Fallback for older backends without POST /api/v1/tags/resolve-categories.
  await loadAllTags();

  const startTime = performance.now();
  // Read via cast because await loadAllTags() mutates _tagLookupIndex asynchronously.
  const index = _tagLookupIndex as Map<string, { category: string; priority: number; count: number }> | null;
  let found = 0;

  if (index) {
    for (const tag of tags) {
      const entry = index.get(normalizeTag(tag));
      result.set(tag, entry ? entry.category : "Unknown");
      if (entry) found++;
    }
  } else {
    const normalizedInputTags = new Map<string, string[]>();
    for (const tag of tags) {
      const n = normalizeTag(tag);
      (normalizedInputTags.get(n) ?? (normalizedInputTags.set(n, []), normalizedInputTags.get(n)!)).push(tag);
    }
    const foundTags = new Map<string, { category: string; priority: number }>();
    for (const [categoryKey, category] of Object.entries(categories)) {
      if (!category.loaded || !category.tags) continue;
      const priority = CATEGORY_PRIORITY[categoryKey] || 0;
      for (const tag of Object.keys(category.tags)) {
        const n = normalizeTag(tag);
        if (!normalizedInputTags.has(n)) continue;
        for (const orig of normalizedInputTags.get(n)!) {
          const ex = foundTags.get(orig);
          if (!ex || priority > ex.priority) foundTags.set(orig, { category: category.name, priority });
        }
      }
    }
    for (const tag of tags) {
      const f = foundTags.get(tag);
      result.set(tag, f ? f.category : "Unknown");
      if (f) found++;
    }
  }

  const elapsed = (performance.now() - startTime).toFixed(2);
  console.log(`[TagSuggestions] Categorized ${tags.length} tags in ${elapsed}ms (${found} found, ${tags.length - found} unknown)`);

  return result;
}

/**
 * Get the current tag being typed at cursor position
 * Handles tags separated by commas, newlines, or spaces between tags
 * Special handling: if user is inserting a new tag between existing tags (e.g., "whi red eyes"),
 * only the part before the space is considered as the current tag
 * @param text - Full text content
 * @param cursorPos - Cursor position
 * @returns The tag being typed, or empty string
 */
export function getCurrentTag(text: string, cursorPos: number): string {
  // If text is empty, return empty string
  if (!text || text.trim().length === 0) {
    return "";
  }

  let start = cursorPos - 1;
  while (start >= 0) {
    const char = text[start];
    if (char === ',' || char === '\n') {
      start++; // Move past the delimiter
      break;
    }
    start--;
  }
  if (start < 0) {
    start = 0;
  }

  let end = cursorPos;
  let foundSpace = false;
  while (end < text.length) {
    const char = text[end];

    // Always stop at comma or newline
    if (char === ',' || char === '\n') {
      break;
    }

    // Track spaces
    if (char === ' ') {
      foundSpace = true;
    } else if (foundSpace) {
      // Found non-space after space - this is likely start of next tag
      // Go back to the space
      while (end > cursorPos && text[end - 1] === ' ') {
        end--;
      }
      break;
    }

    end++;
  }

  const segment = text.substring(start, end);

  // Trim to get the actual tag
  const currentTag = segment.trim();

  // If the segment is empty or only whitespace, return empty string
  if (currentTag.length === 0) {
    return "";
  }

  const trimmedStart = start + segment.indexOf(currentTag);
  const trimmedEnd = trimmedStart + currentTag.length;

  // Only return if cursor is actually within the tag (not in whitespace before/after)
  if (cursorPos >= trimmedStart && cursorPos <= trimmedEnd) {
    return currentTag;
  }
  // Spaces just typed after the tag ("long |") keep it current when nothing but a
  // delimiter follows; the trailing space narrows the search to word boundaries.
  if (cursorPos > trimmedEnd && cursorPos <= end && text.substring(trimmedEnd, cursorPos).trim() === "") {
    return text.substring(trimmedStart, cursorPos);
  }

  return "";
}

/** Normalized tags already in a prompt, ignoring weight syntax such as "(tag:1.2)". */
export function getPromptTagKeys(text: string, skip?: { start: number; end: number }): Set<string> {
  const keys = new Set<string>();
  for (const { start, end, tag } of getAllTags(text)) {
    if (skip && start <= skip.end && end >= skip.start) continue;
    // Only brackets opened at the start are weight syntax; "nero (fate)" keeps its own.
    const lead = /^[([{]+/.exec(tag)?.[0].length ?? 0;
    const bare = lead === 0 ? tag : tag.slice(lead)
      .replace(new RegExp(`(?<!\\\\)[)\\]}]{1,${lead}}$`), "")
      .replace(/:\s*-?[\d.]+\s*$/, "");
    if (bare) keys.add(normalizeTag(bare));
  }
  return keys;
}

/**
 * Replace the current tag at cursor position with a new tag
 * Handles tags separated by commas, newlines, or spaces between tags
 * @param text - Full text content
 * @param cursorPos - Cursor position
 * @param newTag - New tag to insert (will be formatted for display)
 * @returns Object with new text and new cursor position
 */
export function replaceCurrentTag(
  text: string,
  cursorPos: number,
  newTag: string
): { text: string; cursorPos: number } {
  let start = cursorPos - 1;
  while (start >= 0) {
    const char = text[start];
    if (char === ',' || char === '\n') {
      start++; // Move past the delimiter
      break;
    }
    start--;
  }
  if (start < 0) {
    start = 0;
  }

  let end = cursorPos;
  let foundSpace = false;
  while (end < text.length) {
    const char = text[end];

    // Always stop at comma or newline
    if (char === ',' || char === '\n') {
      break;
    }

    // Track spaces
    if (char === ' ') {
      foundSpace = true;
    } else if (foundSpace) {
      // Found non-space after space - this is likely start of next tag
      // Go back to the space
      while (end > cursorPos && text[end - 1] === ' ') {
        end--;
      }
      break;
    }

    end++;
  }

  // Get the current tag position
  const beforeTag = text.substring(0, start);
  const afterTag = text.substring(end);

  // Format the tag for display
  const formattedTag = formatTagForDisplay(newTag);

  // Only spaces and tabs are trimmed: newlines the user placed between tags stay.
  const trimmedBefore = beforeTag.replace(/[ \t]+$/, "");
  const trimmedAfter = afterTag.replace(/^[ \t]+/, "");

  const needsSpaceBefore = trimmedBefore.length > 0 && !trimmedBefore.endsWith(",") && !trimmedBefore.endsWith("\n");
  const prefix = needsSpaceBefore ? trimmedBefore + ", " : trimmedBefore + (trimmedBefore.length > 0 && trimmedBefore.endsWith(",") ? " " : "");

  // Always add comma after tag for consistency (even at end of string)
  const needsCommaAfter = trimmedAfter.length > 0 && !trimmedAfter.startsWith(",") && !trimmedAfter.startsWith("\n");
  // Before a line break the comma ends the line and the cursor stays on it.
  const beforeBreak = trimmedAfter.startsWith("\n");
  const suffix = needsCommaAfter ? ", " + trimmedAfter
    : beforeBreak ? "," + trimmedAfter
    : (trimmedAfter.length === 0 ? ", " : trimmedAfter);

  const newText = prefix + formattedTag + suffix;
  const newCursorPos = prefix.length + formattedTag.length + (beforeBreak ? 1 : 2);

  return {
    text: newText,
    cursorPos: newCursorPos,
  };
}

/**
 * Delete the tag at cursor position (Ctrl+Backspace functionality)
 * Handles tags separated by commas, newlines, or spaces between tags
 * Removes the tag and one adjacent delimiter to avoid double commas
 * @param text - Full text content
 * @param cursorPos - Cursor position
 * @returns Object with new text and new cursor position
 */
export function deleteTagAtCursor(
  text: string,
  cursorPos: number
): { text: string; cursorPos: number } {
  // Delete ALL content between delimiters (comma or newline)
  // This treats the entire segment as one tag, regardless of spaces
  // Examples:
  // - "novel illustration" → delete entire tag
  // - "whi red eyes" → delete entire segment (even if incomplete)

  let tagSegmentStart = cursorPos - 1;
  while (tagSegmentStart >= 0) {
    const char = text[tagSegmentStart];
    if (char === ',' || char === '\n') {
      tagSegmentStart++; // Move past the delimiter
      break;
    }
    tagSegmentStart--;
  }
  if (tagSegmentStart < 0) {
    tagSegmentStart = 0;
  }

  // Find the end: search forwards from tag start to next delimiter
  // Delete EVERYTHING between delimiters
  let tagSegmentEnd = tagSegmentStart;
  while (tagSegmentEnd < text.length) {
    const char = text[tagSegmentEnd];

    // Only stop at comma or newline
    if (char === ',' || char === '\n') {
      break;
    }

    tagSegmentEnd++;
  }

  // Now determine what to delete including delimiters
  // Look for delimiter before tag segment
  let deleteStart = tagSegmentStart;
  let hasLeadingDelimiter = false;
  if (tagSegmentStart > 0) {
    // Check if there's a comma or newline before this tag
    let checkPos = tagSegmentStart - 1;
    while (checkPos >= 0 && text[checkPos] === ' ') {
      checkPos--;
    }
    if (checkPos >= 0 && (text[checkPos] === ',' || text[checkPos] === '\n')) {
      hasLeadingDelimiter = true;
      deleteStart = checkPos;
    }
  }

  // Look for delimiter after tag segment
  let deleteEnd = tagSegmentEnd;
  let hasTrailingDelimiter = false;
  if (tagSegmentEnd < text.length) {
    let checkPos = tagSegmentEnd;
    while (checkPos < text.length && text[checkPos] === ' ') {
      checkPos++;
    }
    if (checkPos < text.length && (text[checkPos] === ',' || text[checkPos] === '\n')) {
      hasTrailingDelimiter = true;
      deleteEnd = checkPos + 1; // Include the delimiter
    }
  }

  // Deletion strategy:
  // 1. If has trailing delimiter: delete from tag start to after trailing delimiter
  // 2. If has leading delimiter but no trailing: delete from leading delimiter to tag end
  // 3. If no delimiters: delete just the tag
  if (hasTrailingDelimiter) {
    // Delete tag + trailing delimiter + any whitespace after
    deleteStart = tagSegmentStart;
    while (deleteEnd < text.length && text[deleteEnd] === ' ') {
      deleteEnd++;
    }
  } else if (hasLeadingDelimiter) {
    deleteEnd = tagSegmentEnd;
  } else {
    // No delimiters, just delete the tag segment
    deleteStart = tagSegmentStart;
    deleteEnd = tagSegmentEnd;
  }

  const before = text.substring(0, deleteStart);
  const after = text.substring(deleteEnd);

  // Clean up: ensure proper spacing after comma if needed
  let finalText = before + after;
  let finalCursorPos = deleteStart;

  // If we deleted a tag and there's a comma at cursor position now,
  // ensure there's a space after it
  if (finalCursorPos > 0 && finalCursorPos < finalText.length) {
    if (finalText[finalCursorPos - 1] === ',' && finalText[finalCursorPos] !== ' ' && finalText[finalCursorPos] !== '\n') {
      finalText = finalText.substring(0, finalCursorPos) + ' ' + finalText.substring(finalCursorPos);
      finalCursorPos++;
    }
  }

  return {
    text: finalText,
    cursorPos: finalCursorPos,
  };
}

/**
 * Get all tags in the text as an array
 * @param text - Full text content
 * @returns Array of tag objects with start/end positions and content
 */
export function getAllTags(text: string): Array<{ start: number; end: number; tag: string }> {
  const tags: Array<{ start: number; end: number; tag: string }> = [];
  let pos = 0;

  while (pos < text.length) {
    // Skip delimiters and spaces
    while (pos < text.length && (text[pos] === ',' || text[pos] === '\n' || text[pos] === ' ')) {
      pos++;
    }

    if (pos >= text.length) break;

    // Found start of a tag
    const start = pos;

    // Find end of tag (next delimiter)
    while (pos < text.length && text[pos] !== ',' && text[pos] !== '\n') {
      pos++;
    }

    const end = pos;
    const segment = text.substring(start, end);
    const tag = segment.trim();

    if (tag.length > 0) {
      tags.push({ start, end, tag });
    }
  }

  return tags;
}

/**
 * Swap tag at cursor position with adjacent tag (left or right)
 * @param text - Full text content
 * @param cursorPos - Cursor position
 * @param direction - 'left' or 'right'
 * @returns Object with new text and cursor position, or null if cannot swap
 */
export function swapTagWithAdjacent(
  text: string,
  cursorPos: number,
  direction: 'left' | 'right'
): { text: string; cursorPos: number } | null {
  const tags = getAllTags(text);

  if (tags.length < 2) {
    return null; // Need at least 2 tags to swap
  }

  let currentTagIndex = -1;
  for (let i = 0; i < tags.length; i++) {
    const tag = tags[i];
    if (cursorPos >= tag.start && cursorPos <= tag.end) {
      currentTagIndex = i;
      break;
    }
  }

  if (currentTagIndex === -1) {
    return null; // Cursor not in a tag
  }

  // Determine the tag to swap with
  const swapIndex = direction === 'left' ? currentTagIndex - 1 : currentTagIndex + 1;

  if (swapIndex < 0 || swapIndex >= tags.length) {
    return null; // No tag to swap with
  }

  const currentTag = tags[currentTagIndex];
  const swapTag = tags[swapIndex];

  // Determine the order of tags in the text
  const firstTag = currentTagIndex < swapIndex ? currentTag : swapTag;
  const secondTag = currentTagIndex < swapIndex ? swapTag : currentTag;

  const before = text.substring(0, firstTag.start);
  const between = text.substring(firstTag.end, secondTag.start);
  const after = text.substring(secondTag.end);

  const newText = before + secondTag.tag + between + firstTag.tag + after;

  // Calculate new cursor position (keep cursor in the same tag, which has moved)
  let newCursorPos: number;
  if (currentTagIndex < swapIndex) {
    // Current tag moved right
    newCursorPos = before.length + secondTag.tag.length + between.length + (cursorPos - currentTag.start);
  } else {
    // Current tag moved left
    newCursorPos = before.length + (cursorPos - currentTag.start);
  }

  return {
    text: newText,
    cursorPos: newCursorPos,
  };
}

/**
 * Jump to the next delimiter position (right after comma/newline)
 * @param text - Full text content
 * @param cursorPos - Current cursor position
 * @returns New cursor position
 */
export function jumpToNextDelimiter(text: string, cursorPos: number): number {
  // Search forward for next delimiter
  for (let i = cursorPos; i < text.length; i++) {
    if (text[i] === ',' || text[i] === '\n') {
      // Found delimiter, move to position after it
      let pos = i + 1;
      // Skip spaces
      while (pos < text.length && text[pos] === ' ') {
        pos++;
      }
      return pos;
    }
  }

  // No delimiter found, go to end
  return text.length;
}

/**
 * Jump to the previous delimiter position (right after comma/newline)
 * @param text - Full text content
 * @param cursorPos - Current cursor position
 * @returns New cursor position
 */
export function jumpToPreviousDelimiter(text: string, cursorPos: number): number {
  // First, check if we're already at the start of a tag (right after delimiter)
  // If so, jump to the previous tag start

  // Skip backwards past any spaces before cursor
  let searchPos = cursorPos - 1;
  while (searchPos > 0 && text[searchPos] === ' ') {
    searchPos--;
  }

  // If we're right after a delimiter, skip it to go to previous tag
  if (searchPos >= 0 && (text[searchPos] === ',' || text[searchPos] === '\n')) {
    searchPos--;
  }

  // Search backward for previous delimiter
  for (let i = searchPos; i >= 0; i--) {
    if (text[i] === ',' || text[i] === '\n') {
      // Found delimiter, move to position after it
      let pos = i + 1;
      // Skip spaces
      while (pos < text.length && text[pos] === ' ') {
        pos++;
      }
      return pos;
    }
  }

  // No delimiter found, go to start
  return 0;
}
