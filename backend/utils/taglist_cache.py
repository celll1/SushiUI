"""
Unified taglist cache singleton for high-performance tag operations.

This module provides a centralized caching layer for taglist data, replacing
scattered file loading patterns across the codebase.

Features:
- Singleton pattern (shared across all components)
- Automatic mtime-based invalidation
- O(1) tag categorization lookup
- O(1) prefix search with 2-character index
- Memory-efficient storage (~200MB for 1.5M tags)

Usage:
    from utils.taglist_cache import taglist_cache

    # Get tag category
    category = taglist_cache.get_category("1girl")  # -> "General"

    # Search by prefix
    results = taglist_cache.search_prefix("hats", category="character", limit=20)

    # Get all tags for a category
    tags = taglist_cache.get_category_tags("artist")
"""

import os
import json
from typing import Any, Dict, List, Set, Tuple, Optional
from pathlib import Path
import threading

from utils.tag_identity import suggestion_tag_key


_CATEGORY_PRIORITY: Dict[str, int] = {
    "general": 1,
    "model": 2,
    "meta": 3,
    "artist": 4,
    "copyright": 5,
    "character": 6,
}

_SEARCH_CATEGORIES: Tuple[str, ...] = (
    "general", "model", "meta", "artist", "copyright", "character",
)

# Must match SPECIAL_TAGS in frontend/src/utils/tagSuggestions.ts and
# RATING_TAGS / QUALITY_TAGS in backend/core/training/tag_group_utils.py.
_SPECIAL_SEARCH_TAGS: Tuple[Tuple[str, str, str], ...] = tuple(
    (tag, cat, suggestion_tag_key(tag))
    for tag, cat in (
        ("general", "Rating"),
        ("sensitive", "Rating"),
        ("questionable", "Rating"),
        ("explicit", "Rating"),
        ("rating:general", "Rating"),
        ("rating:sensitive", "Rating"),
        ("rating:questionable", "Rating"),
        ("rating:explicit", "Rating"),
        ("best quality", "Quality"),
        ("high quality", "Quality"),
        ("great quality", "Quality"),
        ("amazing quality", "Quality"),
        ("masterpiece", "Quality"),
        ("normal quality", "Quality"),
        ("medium quality", "Quality"),
        ("low quality", "Quality"),
        ("bad quality", "Quality"),
        ("worst quality", "Quality"),
    )
)


class TaglistCache:
    """
    Singleton cache for taglist data with automatic mtime-based invalidation.

    Attributes:
        _cache: Dict[category, Dict[tag, count]] - Full tag data by category
        _category_map: Dict[normalized_tag, category] - Tag -> category lookup
        _prefix_index: Dict[(category, prefix), List[Tuple[tag, count]]] - Prefix search index
        _mtimes: Dict[category, float] - File modification times for invalidation
        _gelbooru_enabled: bool - Whether gelbooru supplement is enabled (training only)
        _gelbooru_loaded: bool - Whether gelbooru tags have been loaded
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._cache: Dict[str, Dict[str, int]] = {}
        self._category_map: Dict[str, str] = {}
        self._prefix_index: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
        self._mtimes: Dict[str, float] = {}
        self._root_dir: Optional[str] = None
        self._gelbooru_enabled: bool = False
        self._gelbooru_loaded: bool = False
        self._data_lock = threading.RLock()
        # Lazy word-boundary search index + reverse count/category lookup for /tags/search.
        self._word_prefix_index: Dict[Tuple[str, str], List[Tuple[str, str, int]]] = {}
        self._tag_lookup: Dict[str, Tuple[str, int, int]] = {}
        self._search_index_ready: bool = False
        # Lazy multilingual alias bucket index from tagother/tag_other_names.json.
        self._other_names_mtime: Optional[float] = None
        self._other_names_bucket_index: Dict[str, List[Tuple[str, str, str]]] = {}
        self._other_names_ready: bool = False
        # Deprecated-tag alias table (danbooru_key -> canonical danbooru_key,
        # underscore form). Used as a last-resort fallback in category lookups so
        # a deprecated tag (e.g. "hand_on_hip") resolves to its canonical form's
        # category ("hand_on_own_hip" -> General) instead of "Unknown".
        self._aliases: Dict[str, str] = {}
        self._aliases_loaded: bool = False
        self._initialized = True

    def initialize(self, root_dir: str, enable_gelbooru: bool = False):
        """
        Initialize cache with root directory.

        Args:
            root_dir: Root directory of the application (where taglist/ folder is)
            enable_gelbooru: If True, also load gelbooru supplement tags from taglist_gel/
                             (used for training only, not for generation tag suggestions)
        """
        self._root_dir = root_dir
        self._load_all_categories()

        # Load gelbooru supplement if enabled and not already loaded
        if enable_gelbooru and not self._gelbooru_loaded:
            self._gelbooru_enabled = True
            self._load_gelbooru_supplement()

        # Load the deprecated-tag alias table once (optional, graceful if absent).
        if not self._aliases_loaded:
            self._load_aliases()

    def _load_aliases(self) -> None:
        """Load tagother/tag_aliases.json (danbooru_key -> canonical danbooru_key).

        Optional: absence is not an error. Keys/values are the danbooru underscore
        form; lookups normalise to that form before consulting the table.
        """
        self._aliases_loaded = True
        if not self._root_dir:
            return
        path = os.path.join(self._root_dir, "tagother", "tag_aliases.json")
        if not os.path.exists(path):
            print(f"[TaglistCache] Alias table not found: {path} (skipping, optional)")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                self._aliases = json.load(f)
            print(f"[TaglistCache] Loaded {len(self._aliases)} tag aliases")
        except Exception as e:
            print(f"[TaglistCache] Error loading alias table: {e}")
            self._aliases = {}

    def _alias_canonical_category(self, normalized: str) -> Optional[str]:
        """If ``normalized`` (space form) is a deprecated alias, return the
        category of its canonical tag, else None."""
        if not self._aliases:
            return None
        canonical = self._aliases.get(normalized.replace(" ", "_"))
        if not canonical:
            return None
        return self._category_map.get(self._normalize_tag(canonical))

    def _normalize_tag(self, tag: str) -> str:
        """
        Normalize tag for matching: remove SD-style backslash escapes,
        lowercase, replace underscores with spaces.

        Danbooru taglist stores tags as "shimakaze (kancolle)" (unescaped),
        but captions may contain "shimakaze \\(kancolle\\)" (SD-escaped).
        Both must normalize to the same key.

        Args:
            tag: Raw tag string

        Returns:
            Normalized tag string
        """
        # Unescape parenthesis conventions (loop to handle multiple layers):
        #   /( /)  — Danbooru wiki-link syntax
        #   \( \)  — SD/booru caption backslash escaping
        #   \/     — backslash before slash
        while True:
            prev = tag
            tag = (tag.replace('/(', '(').replace('/)', ')')
                      .replace('\\(', '(').replace('\\)', ')').replace('\\/', '/'))
            if tag == prev:
                break
        return tag.lower().replace('_', ' ').strip()

    def _get_taglist_path(self, category: str) -> str:
        """
        Get file path for a category's taglist JSON.

        Args:
            category: Category name (general, character, artist, etc.)

        Returns:
            Absolute path to JSON file
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Category name to filename mapping
        filename_map = {
            "general": "General.json",
            "character": "Character.json",
            "artist": "Artist.json",
            "copyright": "Copyright.json",
            "meta": "Meta.json",
            "model": "Model.json",
        }

        filename = filename_map.get(category.lower())
        if not filename:
            raise ValueError(f"Unknown category: {category}")

        return os.path.join(self._root_dir, "taglist", filename)

    def _should_reload(self, category: str) -> bool:
        """
        Check if category data should be reloaded based on file mtime.

        Args:
            category: Category name

        Returns:
            True if file has been modified since last load
        """
        try:
            file_path = self._get_taglist_path(category)
            if not os.path.exists(file_path):
                return False

            current_mtime = os.path.getmtime(file_path)
            cached_mtime = self._mtimes.get(category)

            return cached_mtime is None or current_mtime > cached_mtime
        except Exception as e:
            print(f"[TaglistCache] Error checking mtime for {category}: {e}")
            return False

    def _load_category(self, category: str):
        """
        Load a single category's taglist from disk.

        Args:
            category: Category name
        """
        try:
            file_path = self._get_taglist_path(category)

            if not os.path.exists(file_path):
                print(f"[TaglistCache] Category file not found: {file_path}")
                return

            # Load JSON
            with open(file_path, 'r', encoding='utf-8') as f:
                tags_data = json.load(f)

            # Store in cache
            self._cache[category] = tags_data

            # Update mtime
            self._mtimes[category] = os.path.getmtime(file_path)

            # Update category map (normalized tag -> category)
            for tag in tags_data.keys():
                normalized = self._normalize_tag(tag)
                if normalized:
                    self._category_map[normalized] = category.capitalize()

            # Build prefix index (2-character prefixes for fast search)
            self._build_prefix_index(category, tags_data)
            self._search_index_ready = False

            print(f"[TaglistCache] Loaded {len(tags_data)} tags for category '{category}'")

        except Exception as e:
            print(f"[TaglistCache] Error loading category '{category}': {e}")

    def _build_prefix_index(self, category: str, tags_data: Dict[str, int]):
        """
        Build 2-character prefix index for fast autocomplete.

        Args:
            category: Category name
            tags_data: Dict of tag -> count
        """
        # Clear existing index for this category
        keys_to_remove = [k for k in self._prefix_index.keys() if k[0] == category]
        for key in keys_to_remove:
            del self._prefix_index[key]

        # Build new index
        for tag, count in tags_data.items():
            normalized = self._normalize_tag(tag)
            if len(normalized) >= 2:
                prefix = normalized[:2]
                key = (category, prefix)
                if key not in self._prefix_index:
                    self._prefix_index[key] = []
                self._prefix_index[key].append((tag, count))

        # Sort by count (descending) for each prefix
        for key in self._prefix_index:
            if key[0] == category:
                self._prefix_index[key].sort(key=lambda x: x[1], reverse=True)

    def _load_all_categories(self):
        """Load all category taglists from disk.

        Load order is significant: _category_map is populated with last-write-wins
        semantics, so categories are loaded from LOWEST to HIGHEST priority. This
        makes the winning category for a tag present in multiple taglists match the
        frontend priority in frontend/src/utils/tagSuggestions.ts
        (Character > Copyright > Artist > Meta > Model > General). See CLAUDE.md.
        """
        categories = ["general", "model", "meta", "artist", "copyright", "character"]

        for category in categories:
            if self._should_reload(category):
                self._load_category(category)

    def _load_gelbooru_supplement(self):
        """
        Load gelbooru supplement tags from taglist_gel/ directory.

        These tags are merged into the existing category_map for training purposes only.
        Gelbooru has a larger vocabulary but also more noise, so it's only used
        to reduce "Unknown" tags during training caption processing.

        Note: This does NOT affect prefix_index (no autocomplete for gelbooru tags).
        """
        if not self._root_dir:
            return

        gel_dir = os.path.join(self._root_dir, "taglist_gel")
        if not os.path.exists(gel_dir):
            print(f"[TaglistCache] Gelbooru supplement directory not found: {gel_dir}")
            print(f"[TaglistCache] Skipping gelbooru supplement (optional)")
            return

        print(f"[TaglistCache] Loading gelbooru supplement from {gel_dir}")

        # Same category mapping as danbooru
        filename_map = {
            "general": "General.json",
            "character": "Character.json",
            "artist": "Artist.json",
            "copyright": "Copyright.json",
            "meta": "Meta.json",
            "model": "Model.json",
        }

        total_added = 0
        total_skipped = 0

        for category, filename in filename_map.items():
            file_path = os.path.join(gel_dir, filename)
            if not os.path.exists(file_path):
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    tags_data = json.load(f)

                added = 0
                skipped = 0

                for tag in tags_data.keys():
                    normalized = self._normalize_tag(tag)
                    if normalized:
                        # Only add if not already in category_map (danbooru takes precedence)
                        if normalized not in self._category_map:
                            self._category_map[normalized] = category.capitalize()
                            added += 1
                        else:
                            skipped += 1

                print(f"[TaglistCache] Gelbooru {category}: +{added} new tags ({skipped} already in danbooru)")
                total_added += added
                total_skipped += skipped

            except Exception as e:
                print(f"[TaglistCache] Error loading gelbooru {category}: {e}")

        print(f"[TaglistCache] Gelbooru supplement complete: {total_added} new tags added ({total_skipped} duplicates skipped)")
        self._gelbooru_loaded = True

    def reload_if_needed(self):
        """Check all categories and reload if any files have been modified."""
        self._load_all_categories()

    def get_category(self, tag: str) -> str:
        """
        Get category for a tag (fast O(1) lookup).

        Args:
            tag: Tag string (case-insensitive)

        Returns:
            Category name ("General", "Character", "Artist", etc.)
            Returns "Unknown" if tag not found in any taglist
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Reload if needed
        self.reload_if_needed()

        normalized = self._normalize_tag(tag)
        category = self._category_map.get(normalized)
        if category is not None:
            return category
        # Last resort: deprecated-alias → canonical category.
        alias_cat = self._alias_canonical_category(normalized)
        return alias_cat if alias_cat is not None else "Unknown"

    def get_categories_batch(self, tags: List[str]) -> Dict[str, str]:
        """
        Get categories for multiple tags (batch operation).

        Args:
            tags: List of tag strings

        Returns:
            Dict mapping tag -> category
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Reload if needed
        self.reload_if_needed()

        result = {}
        for tag in tags:
            normalized = self._normalize_tag(tag)
            category = self._category_map.get(normalized)
            if category is None:
                # Last resort: deprecated-alias → canonical category.
                category = self._alias_canonical_category(normalized) or "Unknown"
            result[tag] = category

        return result

    def search_prefix(
        self,
        prefix: str,
        category: Optional[str] = None,
        limit: int = 20
    ) -> List[Tuple[str, int, str]]:
        """
        Search tags by prefix (fast O(1) lookup with prefix index).

        Args:
            prefix: Prefix string (case-insensitive, minimum 2 characters)
            category: Category filter (None = search all categories)
            limit: Maximum number of results

        Returns:
            List of (tag, count, category) tuples, sorted by count descending
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Reload if needed
        self.reload_if_needed()

        if len(prefix) < 2:
            return []

        normalized_prefix = self._normalize_tag(prefix)[:2]

        results = []

        if category:
            # Search single category
            key = (category.lower(), normalized_prefix)
            candidates = self._prefix_index.get(key, [])

            for tag, count in candidates:
                if self._normalize_tag(tag).startswith(self._normalize_tag(prefix)):
                    results.append((tag, count, category.capitalize()))
        else:
            # Search all categories
            categories = ["general", "character", "artist", "copyright", "meta", "model"]
            for cat in categories:
                key = (cat, normalized_prefix)
                candidates = self._prefix_index.get(key, [])

                for tag, count in candidates:
                    if self._normalize_tag(tag).startswith(self._normalize_tag(prefix)):
                        results.append((tag, count, cat.capitalize()))

        # Sort by count descending
        results.sort(key=lambda x: x[1], reverse=True)

        return results[:limit]

    def get_category_tags(self, category: str) -> Dict[str, int]:
        """
        Get all tags for a category.

        Args:
            category: Category name

        Returns:
            Dict of tag -> count for the category
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Reload if needed
        if self._should_reload(category.lower()):
            self._load_category(category.lower())

        return self._cache.get(category.lower(), {})

    def get_stats(self) -> Dict[str, int]:
        """
        Get statistics for all categories.

        Returns:
            Dict of category -> tag count
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        # Reload if needed
        self.reload_if_needed()

        return {
            cat.capitalize(): len(tags)
            for cat, tags in self._cache.items()
        }

    def invalidate_category(self, category: str):
        """
        Force invalidate a specific category cache (useful after manual file modification).

        Args:
            category: Category name to invalidate
        """
        category_lower = category.lower()

        # Remove mtime to force reload on next access
        if category_lower in self._mtimes:
            del self._mtimes[category_lower]
        self._search_index_ready = False

        print(f"[TaglistCache] Invalidated cache for category '{category}'")

    def get_category_file_path(self, category: str) -> str:
        """Return the absolute path to a category's taglist JSON file."""
        return self._get_taglist_path(category)

    def get_other_names_file_path(self) -> str:
        """Return the absolute path to tagother/tag_other_names.json."""
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")
        return os.path.join(self._root_dir, "tagother", "tag_other_names.json")

    def _ensure_search_indices(self) -> None:
        """Lazily build word-boundary prefix index and count/category lookup."""
        with self._data_lock:
            self.reload_if_needed()
            if self._search_index_ready:
                return
            word_index: Dict[Tuple[str, str], List[Tuple[str, str, int]]] = {}
            tag_lookup: Dict[str, Tuple[str, int, int]] = {}
            for cat in _SEARCH_CATEGORIES:
                tags_data = self._cache.get(cat)
                if not tags_data:
                    continue
                cat_name = cat.capitalize()
                priority = _CATEGORY_PRIORITY[cat]
                for tag, raw_count in tags_data.items():
                    count = int(raw_count) if raw_count is not None else 0
                    normalized = suggestion_tag_key(tag)
                    tag_lookup[normalized] = (cat_name, priority, count)
                    if count <= 0:
                        continue
                    entry = (tag, normalized, count)
                    keys: Set[str] = set()
                    word_start = 0
                    for word in normalized.split(" "):
                        if word:
                            keys.add(normalized[word_start:word_start + min(2, len(word))])
                        word_start += len(word) + 1
                    for key in keys:
                        bucket_key = (cat, key)
                        bucket = word_index.get(bucket_key)
                        if bucket is None:
                            word_index[bucket_key] = [entry]
                        else:
                            bucket.append(entry)
            for bucket in word_index.values():
                bucket.sort(key=lambda item: item[2], reverse=True)
            for _, cat_name, normalized in _SPECIAL_SEARCH_TAGS:
                tag_lookup[normalized] = (cat_name, 999, -1)
            self._word_prefix_index = word_index
            self._tag_lookup = tag_lookup
            self._search_index_ready = True

    def _ensure_other_names_index(self) -> None:
        """Lazily load and prefix-bucket tag_other_names.json with mtime invalidation."""
        with self._data_lock:
            path = self.get_other_names_file_path()
            if not os.path.exists(path):
                self._other_names_bucket_index = {}
                self._other_names_mtime = None
                self._other_names_ready = True
                return
            try:
                current_mtime = os.path.getmtime(path)
            except OSError:
                return
            if self._other_names_ready and self._other_names_mtime == current_mtime:
                return
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw: Dict[str, List[str]] = json.load(f)
                flat: Dict[str, Tuple[str, str]] = {}
                for original_tag, aliases in raw.items():
                    if not isinstance(aliases, list):
                        continue
                    for display_name in aliases:
                        if not isinstance(display_name, str) or not display_name:
                            continue
                        flat[suggestion_tag_key(display_name)] = (original_tag, display_name)
                buckets: Dict[str, List[Tuple[str, str, str]]] = {}
                for norm_alias, (original_tag, display_name) in flat.items():
                    if not norm_alias:
                        continue
                    prefix = norm_alias[:min(2, len(norm_alias))]
                    bucket = buckets.get(prefix)
                    if bucket is None:
                        buckets[prefix] = [(norm_alias, original_tag, display_name)]
                    else:
                        bucket.append((norm_alias, original_tag, display_name))
                self._other_names_bucket_index = buckets
                self._other_names_mtime = current_mtime
                self._other_names_ready = True
            except Exception as e:
                print(f"[TaglistCache] Error indexing tag_other_names: {e}")

    def search_tags(
        self,
        query: str,
        limit: int = 20,
        filter_mode: str = "all",
        min_count: int = 50,
    ) -> List[Dict[str, Any]]:
        """Word-boundary & alias tag autocomplete matching frontend tagSuggestions.ts."""
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")
        if not query or not query.strip():
            return []

        limit = max(1, min(int(limit), 100))
        min_count = max(0, int(min_count))
        mode = (filter_mode or "all").lower()

        self._ensure_search_indices()

        trailing_space = query.endswith((" ", "_"))
        normalized_input = suggestion_tag_key(query) + (" " if trailing_space else "")
        if not normalized_input:
            return []
        exact_target = normalized_input.strip()
        search_prefix = normalized_input[:min(2, len(normalized_input))]

        include_special = mode in ("all", "categories_only")
        include_categories = mode in ("all", "categories_only") or mode in _CATEGORY_PRIORITY
        include_other_names = mode in ("all", "other_names_only")

        results: List[Dict[str, Any]] = []
        word_matches: Set[str] = set()

        if include_special:
            for tag, cat_name, norm_tag in _SPECIAL_SEARCH_TAGS:
                if norm_tag.startswith(normalized_input):
                    results.append({"tag": tag, "count": -1, "category": cat_name})

        if include_categories:
            target_cats = (
                _SEARCH_CATEGORIES
                if mode in ("all", "categories_only")
                else (mode,)
            )
            tag_map: Dict[str, Tuple[str, int, str, int]] = {}
            word_needle = " " + normalized_input
            for cat in target_cats:
                cat_name = cat.capitalize()
                priority = _CATEGORY_PRIORITY[cat]
                candidates = self._word_prefix_index.get((cat, search_prefix), ())
                for tag, norm_tag, count in candidates:
                    if count < min_count:
                        break  # Bucket is sorted descending by count.
                    starts = norm_tag.startswith(normalized_input)
                    is_word = not starts and (word_needle in norm_tag)
                    if not (starts or is_word):
                        continue
                    if is_word:
                        word_matches.add(tag)
                    existing = tag_map.get(tag)
                    if existing is None or priority > existing[3]:
                        tag_map[tag] = (tag, count, cat_name, priority)
            for tag, count, cat_name, _ in tag_map.values():
                results.append({"tag": tag, "count": count, "category": cat_name})

        if include_other_names:
            self._ensure_other_names_index()
            seen_tags: Set[str] = {r["tag"] for r in results}
            alias_starts: List[Dict[str, Any]] = []
            alias_partial: List[Dict[str, Any]] = []
            alias_candidates = self._other_names_bucket_index.get(search_prefix, ())
            for norm_alias, original_tag, display_name in alias_candidates:
                if original_tag in seen_tags:
                    continue
                is_starts = norm_alias.startswith(normalized_input)
                is_partial = (not is_starts) and (normalized_input in norm_alias)
                if not (is_starts or is_partial):
                    continue
                lookup = self._tag_lookup.get(suggestion_tag_key(original_tag))
                if lookup is not None:
                    cat_name, _, count = lookup
                else:
                    cat_name, count = "Other Names", 0
                entry = {
                    "tag": original_tag,
                    "count": count,
                    "category": cat_name,
                    "alias": display_name,
                }
                if is_starts:
                    alias_starts.append(entry)
                else:
                    alias_partial.append(entry)
            for entry in (*alias_starts, *alias_partial):
                if entry["tag"] not in seen_tags:
                    seen_tags.add(entry["tag"])
                    results.append(entry)

        def _sort_key(item: Dict[str, Any]) -> Tuple[int, int, int, int]:
            is_special = 0 if item["count"] == -1 else 1
            is_exact = 0 if suggestion_tag_key(item["tag"]) == exact_target else 1
            is_word = 1 if item["tag"] in word_matches else 0
            return (is_special, is_exact, is_word, -int(item["count"]))

        results.sort(key=_sort_key)
        return results[:limit]

    def get_all_timestamps(self) -> Dict[str, int]:
        """
        Get modification timestamps for all taglist files.

        Returns:
            Dict mapping category name -> timestamp (milliseconds since epoch)
        """
        if not self._root_dir:
            raise RuntimeError("TaglistCache not initialized. Call initialize(root_dir) first.")

        timestamps = {}
        categories = ["general", "character", "artist", "copyright", "meta", "model"]

        for category in categories:
            try:
                file_path = self._get_taglist_path(category)
                if os.path.exists(file_path):
                    mtime = os.path.getmtime(file_path)
                    timestamps[category] = int(mtime * 1000)
            except Exception as e:
                print(f"[TaglistCache] Error getting timestamp for {category}: {e}")

        return timestamps


# Global singleton instance
taglist_cache = TaglistCache()
