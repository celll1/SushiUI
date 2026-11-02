"""Shared primary-caption selection for training and its preview."""

from utils.caption_detector import is_metadata_field_name


def is_training_caption(caption) -> bool:
    return bool(
        caption.content and caption.content.strip()
        and (caption.field_category or "training") == "training"
        and not is_metadata_field_name(caption.caption_type)
        and not is_metadata_field_name(caption.source_field or caption.caption_type)
    )


def select_training_caption(captions, caption_types=None):
    eligible = [caption for caption in captions if is_training_caption(caption)]
    for caption_type in caption_types or ("tags", "natural_language", "caption"):
        match = next((caption for caption in eligible if caption.caption_type == caption_type), None)
        if match is not None:
            return match
    return eligible[0] if eligible and not caption_types else None
