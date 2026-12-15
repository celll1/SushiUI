"""
Caption processing utilities for dataset captions during training.

Supports:
- Category ordering (reorder tags by category)
- Caption dropout
- Token dropout
- Token shuffle (per-epoch or random, with tag group support)
- Tag-level dropout with category-specific rates
"""
import random
import hashlib
from typing import List, Dict, Optional
from pathlib import Path
from .sample_occurrence import caption_random
from .implied_tag_dropout import AppliedDropout

# Debug flag: log reordered tokens only once
_logged_reordered_tokens = False


def _caption_rng(item_path: str, epoch_num: int, operation: str):
    """Return an isolated, stable RNG for one item/epoch operation."""
    contextual = caption_random(operation)
    if contextual is not random:
        return contextual
    seed_str = f"{item_path}_{operation}_epoch{epoch_num}"
    seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**32)
    return random.Random(seed)


def apply_caption_dropout(caption: str, caption_dropout_rate: float = 0.0, *, rng=None) -> str:
    """Apply whole-caption dropout without interpreting the caption format."""
    if caption_dropout_rate > 0 and (caption_random() if rng is None else rng).random() < caption_dropout_rate:
        return ""
    return caption


def process_caption(
    caption: str,
    epoch_num: int = 0,
    item_path: str = "",
    # Tag normalization (standardize tag format)
    normalize_tags: bool = True,  # Normalize tags to standard format (default: True)
    # Category ordering (processed first, before all other operations)
    category_order: Optional[List[str]] = None,  # Order of categories (e.g., ["Rating", "Quality", "Character", ...])
    # Caption dropout
    caption_dropout_rate: float = 0.0,
    # Token dropout
    token_dropout_rate: float = 0.0,
    keep_tokens: int = 0,
    # Token shuffle
    shuffle_tokens: bool = False,
    shuffle_per_epoch: bool = False,
    shuffle_keep_first_n: int = 0,
    shuffle_tag_groups: Optional[List[str]] = None,  # Tag groups to shuffle (e.g., ["Character", "General"])
    shuffle_groups_together: bool = False,  # Shuffle all groups together vs within each group
    tag_group_dir: str = "taglist",  # Directory containing tag group JSON files
    exclude_person_count_from_shuffle: bool = False,  # Exclude person count tags from General shuffle
    # Tag dropout
    tag_dropout_rate: float = 0.0,
    tag_dropout_per_epoch: bool = False,
    tag_dropout_keep_first_n: int = 0,
    tag_dropout_category_rates: Optional[Dict[str, float]] = None,
    tag_dropout_exclude_person_count: bool = False,
    implied_tag_dropout: Optional[Dict] = None,
) -> str:
    """
    Process a caption with tag normalization, category ordering, dropout, and shuffle operations.

    Processing order:
    1. Category ordering (reorder tags by category)
    2. Caption dropout
    3. Token dropout
    4. Tag dropout
    5. Token shuffle
    6. Tag normalization (if enabled)

    Args:
        caption: Raw caption string (comma-separated tokens)
        epoch_num: Current epoch number (for per-epoch consistency)
        item_path: Path to the dataset item (for per-epoch consistency)
        normalize_tags: Normalize tags to standard format (default: True)
                        Target: "tag_name \\(qualifier\\)" for tags with parentheses
        category_order: Order of categories (e.g., ["Rating", "Quality", "Character", ...])
        caption_dropout_rate: Probability to drop entire caption (0.0-1.0)
        token_dropout_rate: Probability to drop each token (0.0-1.0)
        keep_tokens: Number of first tokens to always keep (immune to token dropout)
        shuffle_tokens: Whether to shuffle tokens
        shuffle_per_epoch: If True, shuffle is consistent per epoch (reproducible)
        shuffle_keep_first_n: Number of first tokens to keep unshuffled
        tag_dropout_rate: Tag-level dropout probability (0.0-1.0)
        tag_dropout_per_epoch: If True, tag dropout is consistent per epoch
        tag_dropout_keep_first_n: Number of first tags to keep (immune to tag dropout)
        tag_dropout_category_rates: Per-category dropout rates (e.g., {"character": 0.1})
        tag_dropout_exclude_person_count: Exclude person count tags (1girl, 2boys, etc.) from dropout
        implied_tag_dropout: Attached implied-tag dropout entry (see implied_tag_dropout.attach)

    Returns:
        Processed caption string
    """
    if not caption or not caption.strip():
        return ""

    # Split into tokens
    token_list = [t.strip() for t in caption.split(',') if t.strip()]

    if not token_list:
        return ""

    # Step 1: Category ordering (reorder tags by category)
    # This is done FIRST, before any dropout or shuffle
    if category_order and len(category_order) > 0:
        from core.training.tag_group_utils import get_tag_group_manager
        # enable_gelbooru=True for training to reduce "Unknown" tags
        tag_manager = get_tag_group_manager(tag_group_dir, enable_gelbooru=True)

        categorized: Dict[str, List[str]] = {}
        unknown_tags: List[str] = []

        for token in token_list:
            tag_group = tag_manager.get_tag_group(token)
            if tag_group in category_order:
                if tag_group not in categorized:
                    categorized[tag_group] = []
                categorized[tag_group].append(token)
            else:
                unknown_tags.append(token)

        # Debug: Log categorization results (once)
        global _logged_reordered_tokens
        if not _logged_reordered_tokens:
            print(f"[CaptionProcessor] Categorized groups found: {list(categorized.keys())}")
            print(f"[CaptionProcessor] Category order specified: {category_order}")
            for cat in category_order:
                if cat in categorized:
                    print(f"  {cat}: {categorized[cat][:3]}")

        # Rebuild token_list in category order
        reordered_tokens = []
        for category in category_order:
            if category in categorized:
                reordered_tokens.extend(categorized[category])

        reordered_tokens.extend(unknown_tags)

        # Debug: Log reordered tokens only once
        if not _logged_reordered_tokens:
            print(f"[CaptionProcessor] Example reordered tokens: {reordered_tokens[:10]}")
            _logged_reordered_tokens = True

        token_list = reordered_tokens

    if not apply_caption_dropout(caption, caption_dropout_rate):
        return ""

    # Token dropout (個別トークンをドロップ)
    if token_dropout_rate > 0:
        new_token_list = []
        for idx, token in enumerate(token_list):
            # keep_tokens 以内のトークンは常に保持
            if idx < keep_tokens:
                new_token_list.append(token)
            elif token_dropout_rate >= 1.0:
                # 100%ドロップアウト
                pass
            else:
                # 確率的にドロップアウト
                if caption_random().random() > token_dropout_rate:
                    new_token_list.append(token)
        token_list = new_token_list

    # Tag-level dropout (タグ単位でのドロップアウト)
    implied = AppliedDropout.from_config({"implied_tag_dropout": implied_tag_dropout})
    dropped_tags = []

    # Category rates only override the global rate; a zero global rate disables tag dropout.
    if tag_dropout_rate > 0:
        tag_manager = None
        if tag_dropout_category_rates:
            from core.training.tag_group_utils import get_tag_group_manager
            # enable_gelbooru=True for training to reduce "Unknown" tags
            tag_manager = get_tag_group_manager(tag_group_dir, enable_gelbooru=True)

        new_token_list = []
        for idx, token in enumerate(token_list):
            # tag_dropout_keep_first_n 以内のタグは常に保持
            if idx < tag_dropout_keep_first_n:
                new_token_list.append(token)
                continue

            # 人数タグ（1girl, 2boys など）を除外
            if tag_dropout_exclude_person_count:
                if tag_manager:
                    if tag_manager.is_person_count_tag(token):
                        new_token_list.append(token)
                        continue
                elif _is_person_count_tag(token):
                    new_token_list.append(token)
                    continue

            if implied and implied.protects(token):
                new_token_list.append(token)
                continue

            # カテゴリ別のドロップアウト確率を決定
            dropout_rate = tag_dropout_rate

            # カテゴリ別のドロップアウト確率を適用
            if tag_manager and tag_dropout_category_rates:
                tag_group = tag_manager.get_tag_group(token)
                if tag_group and tag_group in tag_dropout_category_rates:
                    dropout_rate = tag_dropout_category_rates[tag_group]

            # エポックごとに一貫したドロップアウト
            if tag_dropout_per_epoch:
                random_gen = _caption_rng(item_path, epoch_num, f"tag_dropout_{token}")
                rand = random_gen.random()
            else:
                rand = caption_random().random()

            # ドロップアウト確率に基づいて保持/削除
            if rand >= dropout_rate:
                new_token_list.append(token)
            else:
                dropped_tags.append(token)

        token_list = new_token_list

    if implied:
        implied_rng = (
            _caption_rng(item_path, epoch_num, "implied_dropout")
            if tag_dropout_per_epoch else caption_random("implied_dropout")
        )
        token_list = implied.apply(token_list, lambda token: token, dropped_tags, implied_rng)

    # Token shuffle (トークンをシャッフル)
    if shuffle_tokens and len(token_list) > 1:
        # Tag group-based shuffle
        if shuffle_tag_groups:
            from core.training.tag_group_utils import get_tag_group_manager

            # enable_gelbooru=True for training to reduce "Unknown" tags
            tag_manager = get_tag_group_manager(tag_group_dir, enable_gelbooru=True)

            if shuffle_per_epoch:
                # エポックごとに一貫したシャッフル（再現性あり）
                rng = _caption_rng(item_path, epoch_num, "shuffle")
            else:
                # 完全ランダムシャッフル
                rng = caption_random("shuffle")
                if rng is random:
                    rng = random.Random()

            token_list = tag_manager.shuffle_by_groups(
                tokens=token_list,
                groups_to_shuffle=shuffle_tag_groups,
                keep_first_n=shuffle_keep_first_n,
                exclude_person_count=exclude_person_count_from_shuffle,
                shuffle_together=shuffle_groups_together,
                rng=rng,
                category_order=category_order,
            )
        else:
            # Simple shuffle (all tokens)
            keep_first_n = shuffle_keep_first_n
            fixed_tokens = token_list[:keep_first_n]
            shuffleable_tokens = token_list[keep_first_n:]

            if shuffleable_tokens:
                if shuffle_per_epoch:
                    # エポックごとに一貫したシャッフル（再現性あり）
                    rng = _caption_rng(item_path, epoch_num, "shuffle")
                    rng.shuffle(shuffleable_tokens)
                else:
                    # 完全ランダムシャッフル
                    caption_random().shuffle(shuffleable_tokens)

                token_list = fixed_tokens + shuffleable_tokens

    if normalize_tags:
        from core.training.tag_group_utils import normalize_tag_for_output
        token_list = [normalize_tag_for_output(token) for token in token_list]

    # 再結合
    return ', '.join(token_list)


def _is_person_count_tag(tag: str) -> bool:
    """
    Check if a tag is a person count tag (e.g., "1girl", "2boys").

    IMPORTANT: This must match PERSON_COUNT_TAGS in tag_group_utils.py.
    Do NOT use .endswith() as it incorrectly matches "magical girl", "sailor girl", etc.

    Args:
        tag: Tag string

    Returns:
        True if tag is a person count tag
    """
    # Normalize: lowercase, underscores to spaces
    tag_normalized = tag.lower().strip().replace('_', ' ')

    # Person count tags (must match tag_group_utils.PERSON_COUNT_TAGS)
    # These are special tags that indicate person count or focus
    PERSON_COUNT_TAGS = {
        'no humans', 'no_humans',
        'solo',
        'group',
        'still life', 'still_life',
        'multiple girls', 'multiple_girls',
        'multiple boys', 'multiple_boys',
        'multiple others', 'multiple_others',
        'solo focus', 'solo_focus',
        'male focus', 'male_focus',
        'other focus', 'other_focus',
        '1girl', '2girls', '3girls', '4girls', '5girls', '6+girls',
        '1boy', '2boys', '3boys', '4boys', '5boys', '6+boys',
        '1other', '2others', '3others', '4others', '5others', '6+others',
    }

    return tag_normalized in PERSON_COUNT_TAGS


def get_default_caption_processing_config() -> Dict[str, any]:
    """
    Get default caption processing configuration.

    Returns:
        Dict with default caption processing settings
    """
    return {
        "caption_dropout_rate": 0.0,
        "token_dropout_rate": 0.0,
        "keep_tokens": 0,
        "shuffle_tokens": False,
        "shuffle_per_epoch": False,
        "shuffle_keep_first_n": 0,
        "tag_dropout_rate": 0.0,
        "tag_dropout_per_epoch": False,
        "tag_dropout_keep_first_n": 0,
        "tag_dropout_category_rates": {},
        "tag_dropout_exclude_person_count": False,
        "implied_tag_dropout_opt_out": False,
    }


def process_caption_with_tag_data(
    tag_data: List[Dict[str, str]],
    epoch_num: int,
    item_path: str,
    caption_config: Dict,
    *, caption_dropout_rng=None, protected_tags=frozenset(),
) -> str:
    """
    Fast per-epoch caption processing using pre-categorized tag_data.

    ``protected_tags`` are kept through tag dropout and written unnormalized (prompt tokens
    typed by a user, weight syntax included).

    Args:
        tag_data: List of {"tag": "1girl", "category": "General"} dicts
        epoch_num: Current epoch number (for per-epoch shuffle/dropout seed)
        item_path: Image path (for per-epoch shuffle/dropout seed)
        caption_config: Caption processing configuration

    Returns:
        Processed caption string (comma-separated tags)
    """
    tags_with_categories = [(item["tag"], item.get("category", "")) for item in tag_data]

    # Step 1: Category ordering (reorder tags by category)
    # This is done FIRST, before dropout and shuffle
    category_order = caption_config.get("category_order", None)
    if category_order and len(category_order) > 0:
        categorized: Dict[str, List[tuple]] = {}
        unknown_tags: List[tuple] = []

        for tag, category in tags_with_categories:
            if category in category_order:
                if category not in categorized:
                    categorized[category] = []
                categorized[category].append((tag, category))
            else:
                unknown_tags.append((tag, category))

        # Rebuild tags_with_categories in category order
        reordered_tags = []
        for category in category_order:
            if category in categorized:
                reordered_tags.extend(categorized[category])

        reordered_tags.extend(unknown_tags)

        tags_with_categories = reordered_tags

    tag_dropout_rate = caption_config.get("tag_dropout_rate", 0.0)
    tag_dropout_per_epoch = caption_config.get("tag_dropout_per_epoch", False)
    tag_dropout_keep_first_n = caption_config.get("tag_dropout_keep_first_n", 0)
    tag_dropout_category_rates = caption_config.get("tag_dropout_category_rates", {})
    tag_dropout_exclude_person_count = caption_config.get("tag_dropout_exclude_person_count", False)

    implied = AppliedDropout.from_config(caption_config)
    dropped_tags = []

    if tag_dropout_rate > 0:
        tag_dropout_rng = (
            _caption_rng(item_path, epoch_num, "tag_dropout")
            if tag_dropout_per_epoch else caption_random("tag_dropout")
        )

        filtered_tags = []
        for idx, (tag, category) in enumerate(tags_with_categories):
            # Keep first N tags
            if idx < tag_dropout_keep_first_n or tag in protected_tags:
                filtered_tags.append((tag, category))
                continue

            # Exclude person count tags if enabled
            if tag_dropout_exclude_person_count and _is_person_count_tag(tag):
                filtered_tags.append((tag, category))
                continue

            if implied and implied.protects(tag):
                filtered_tags.append((tag, category))
                continue

            # Category-specific dropout rate
            category_rate = tag_dropout_category_rates.get(category, tag_dropout_rate)

            if tag_dropout_rng.random() >= category_rate:
                filtered_tags.append((tag, category))
            else:
                dropped_tags.append(tag)

        tags_with_categories = filtered_tags

    if implied:
        implied_rng = (
            _caption_rng(item_path, epoch_num, "implied_dropout")
            if tag_dropout_per_epoch else caption_random("implied_dropout")
        )
        tags_with_categories = implied.apply(
            tags_with_categories, lambda pair: pair[0], dropped_tags, implied_rng)

    shuffle_tokens = caption_config.get("shuffle_tokens", False)
    shuffle_per_epoch = caption_config.get("shuffle_per_epoch", False)
    shuffle_keep_first_n = caption_config.get("shuffle_keep_first_n", 0)
    shuffle_tag_groups = caption_config.get("shuffle_tag_groups", None)
    shuffle_groups_together = caption_config.get("shuffle_groups_together", False)
    exclude_person_count_from_shuffle = caption_config.get("exclude_person_count_from_shuffle", False)

    if shuffle_tokens:
        shuffle_rng = (
            _caption_rng(item_path, epoch_num, "shuffle")
            if shuffle_per_epoch else caption_random("shuffle")
        )

        # Split into kept and shuffled parts
        kept_tags = tags_with_categories[:shuffle_keep_first_n]
        tags_to_shuffle = tags_with_categories[shuffle_keep_first_n:]

        if shuffle_tag_groups and len(shuffle_tag_groups) > 0:
            from core.training.tag_group_utils import shuffle_categorized_tags
            tags_with_categories = shuffle_categorized_tags(
                tags_with_categories, shuffle_tag_groups, shuffle_keep_first_n,
                exclude_person_count_from_shuffle, shuffle_groups_together,
                shuffle_rng, category_order,
            )
        else:
            # Simple shuffle
            shuffle_rng.shuffle(tags_to_shuffle)
            tags_with_categories = kept_tags + tags_to_shuffle

    # Extract tags only (discard categories)
    tags = [tag for tag, _ in tags_with_categories]

    # Step: Tag normalization (normalize tags to standard format)
    # This converts underscores to spaces and escapes parentheses
    normalize_tags = caption_config.get("normalize_tags", True)
    if normalize_tags:
        from core.training.tag_group_utils import normalize_tag_for_output
        tags = [tag if tag in protected_tags else normalize_tag_for_output(tag) for tag in tags]

    caption_dropout_rate = caption_config.get("caption_dropout_rate", 0.0)
    return apply_caption_dropout(", ".join(tags), caption_dropout_rate, rng=caption_dropout_rng)


def unaugmented_item_caption(item: Dict) -> str:
    """A processed training item's caption with only the deterministic steps: tag normalization and
    category order. Equals ``item["caption"]`` when the dataset configures no shuffle or dropout."""
    if "raw_caption" not in item:
        return str(item.get("caption") or "")
    raw = str(item.get("raw_caption") or "")
    if not item.get("is_tags_format", True):
        return raw
    import json
    config = item.get("_caption_processing_config") or {}
    deterministic = {"normalize_tags": config.get("normalize_tags", True),
                     "category_order": config.get("category_order")}
    try:
        tag_data = json.loads(item["tag_data"]) if item.get("tag_data") else None
    except ValueError:
        tag_data = None
    path = str(item.get("image_path") or "")
    if tag_data:
        return process_caption_with_tag_data(tag_data, 0, path, deterministic)
    return process_caption(raw, 0, path, tag_group_dir=config.get("tag_group_dir", "taglist"),
                           **deterministic)
