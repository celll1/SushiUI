"""Named tag identities; exact filtering and matching are different policies."""


def exact_tag_key(tag: str) -> str:
    return tag.strip().casefold()


def legacy_batch_tag_key(tag: str) -> str:
    return tag.lower().replace("_", " ").strip()


def suggestion_tag_key(tag: str) -> str:
    # Trim before underscore expansion; preserve the legacy resulting edge spaces.
    return tag.strip().replace("\\", "").replace("_", " ").lower()


def parse_exact_tags(content: str) -> set[str]:
    # Keep the normalization inline in this per-stored-caption hot loop.
    return {part.strip().casefold() for part in (content or "").split(",") if part.strip()}
