"""Current source annotations, with optimistic checks and compensated persistence."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

from database.models import Dataset, DatasetCaption, DatasetItem
from .captions import CAPTION_WRITE_LOCK, CaptionWriteTransaction
from .sidecars import _atomic_write
from .tags import build_tag_data

MAX_BYTES = 1024 * 1024


class AnnotationConflict(ValueError):
    pass


def _paths(db, dataset_id, item_id):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    item = db.query(DatasetItem).filter(DatasetItem.dataset_id == dataset_id, DatasetItem.id == item_id).first()
    if dataset is None or item is None:
        raise LookupError("Dataset item not found")
    media = Path(item.image_path)
    root = Path(dataset.path).resolve()
    paths = {"media_path": media, "json_path": media.with_suffix('.json'), "txt_path": media.with_suffix('.txt')}
    if any(path.is_symlink() or not path.resolve().is_relative_to(root) for path in paths.values()):
        raise AnnotationConflict("Source and sidecars must stay inside their registered dataset")
    if not media.is_file():
        raise LookupError("Dataset media is missing")
    return dataset, item, paths


def source_item(db, dataset_id, unique_id, image_path):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise LookupError("Dataset not found")
    if dataset.unique_id != unique_id:
        raise AnnotationConflict("Saved dataset identity no longer matches the index")
    matches = db.query(DatasetItem).filter(DatasetItem.dataset_id == dataset_id,
        DatasetItem.image_path == image_path).limit(2).all()
    if not matches:
        raise LookupError("Saved source is no longer indexed in this dataset")
    if len(matches) != 1:
        raise AnnotationConflict("Source matches multiple indexed items")
    _, item, paths = _paths(db, dataset_id, matches[0].id)
    return {"dataset_id": dataset_id, "item_id": item.id, **{k: str(p) for k, p in paths.items()}}


def _json_object(content):
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")
    try:
        value = json.loads(content, object_pairs_hook=pairs, parse_constant=invalid)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("JSON annotations must contain an object")
    return value


_MISSING = object()


def _field(data, name):
    value = data
    for part in name.split('.'):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _set_field(data, name, value):
    parts = name.split('.')
    for part in parts[:-1]:
        if part in data and not isinstance(data[part], dict):
            raise ValueError(f"Tag field {name!r} would replace existing JSON metadata")
        data = data.setdefault(part, {})
    data[parts[-1]] = value


def _read(path):
    if not path.exists():
        return None, None
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Annotation files must be at most 1 MiB")
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError("Annotation files must be at most 1 MiB")
    return raw.decode('utf-8-sig'), hashlib.sha256(raw).hexdigest()


def _snapshot(db, dataset_id, item_id):
    dataset, item, paths = _paths(db, dataset_id, item_id)
    files = {kind: _read(paths[f'{kind}_path']) for kind in ('json', 'txt')}
    raw = {kind: value[0] for kind, value in files.items()}
    captions = db.query(DatasetCaption).filter(DatasetCaption.item_id == item_id).order_by(DatasetCaption.id).all()
    tags = [c for c in captions if c.caption_type == 'tags']
    if len(tags) > 1:
        raise AnnotationConflict("Multiple indexed tags captions; resolve caption ownership before editing")
    primary = tags[0] if tags else None
    try:
        json_data = _json_object(raw['json']) if raw['json'] is not None else {}
    except ValueError:
        json_data = None  # Keep malformed JSON available for repair in the editor.
    tag_field = (primary.source_field if primary else None) or 'tags'
    if json_data is not None and _field(json_data, tag_field) is _MISSING:
        tag_field = next((key for key in ('tags', 'caption') if isinstance(json_data.get(key), str)), tag_field)
    content = primary.content if primary else raw['txt'] or ''
    if primary is None and json_data is not None and isinstance(_field(json_data, tag_field), str):
        content = _field(json_data, tag_field)
    seed = {}
    _set_field(seed, tag_field, content)
    result = {"dataset_id": dataset_id, "item_id": item_id, **{k: str(p) for k, p in paths.items()},
              "tag_field": tag_field, "tags": content,
              "json": {"exists": raw['json'] is not None,
                       "content": raw['json'] if raw['json'] is not None else json.dumps(seed, ensure_ascii=False, indent=2) + '\n'},
              "txt": {"exists": raw['txt'] is not None, "content": raw['txt'] if raw['txt'] is not None else content}}
    signature = [dataset.unique_id, item.image_path, {kind: value[1] for kind, value in files.items()},
        [[c.id, c.caption_type, c.source_field, c.content, c.tag_data] for c in captions]]
    result['revision'] = hashlib.sha256(json.dumps(signature, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return result, paths, captions, primary, json_data


def get_annotations(db, dataset_id, item_id):
    with CAPTION_WRITE_LOCK:
        return _snapshot(db, dataset_id, item_id)[0]


@contextmanager
def _write_scope(db):
    with CaptionWriteTransaction(db) as transaction:
        try:
            yield transaction
        except BaseException:
            # Validation failures must also release the reserved SQLite writer.
            transaction.rollback()
            raise


def save_annotations(db, dataset_id, item_id, *, revision, format, content, resolve_categories):
    if format not in {'json', 'txt'} or len(content.encode('utf-8')) > MAX_BYTES:
        raise ValueError("Invalid annotation format or contents exceed 1 MiB")
    with _write_scope(db) as transaction:
        # Reserve SQLite's writer before reading the revision, including other processes.
        connection = db.connection()
        if connection.dialect.name == 'sqlite' and not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql('BEGIN IMMEDIATE')
        current, paths, captions, primary, previous_json = _snapshot(db, dataset_id, item_id)
        if current['revision'] != revision:
            raise AnnotationConflict("Annotations changed since opening; reload before saving")
        if format == 'json':
            data = _json_object(content)
            tags = _field(data, current['tag_field'])
            if not isinstance(tags, str):
                raise ValueError(f"Keep the tag field {current['tag_field']!r} as a string")
        else:
            if previous_json is None:
                raise ValueError("Repair the existing JSON in the JSON editor before saving TXT")
            data, tags = previous_json, content
            _set_field(data, current['tag_field'], tags)
        tags = tags.strip()
        _set_field(data, current['tag_field'], tags)
        json_text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if len(json_text.encode('utf-8')) > MAX_BYTES:
            raise ValueError("Resulting JSON exceeds 1 MiB")
        updates = []
        for caption in captions:
            field = caption.source_field
            if caption is primary or not field or previous_json is None or _field(previous_json, field) is _MISSING:
                continue
            value = _field(data, field)
            if value == _field(previous_json, field):
                continue
            if value is _MISSING or isinstance(value, (dict, list)):
                raise ValueError(f"Keep indexed caption field {field!r} as a scalar")
            value = str(value)
            if value != caption.content:
                updates.append((caption, value))
        transaction.capture(str(paths['media_path']))
        updated = transaction.update(item_id=item_id, dataset_id=dataset_id, caption_type='tags', content=tags,
            caption_id=primary.id if primary else None, source_field=current['tag_field'],
            tag_data=build_tag_data([t.strip() for t in tags.split(',') if t.strip()],
                existing_json=primary.tag_data if primary else None, resolve_categories=resolve_categories))
        updated.caption.source_field = current['tag_field']
        for caption, value in updates:
            transaction.update(item_id=item_id, dataset_id=dataset_id, caption_type=caption.caption_type,
                caption_id=caption.id, content=value, source_field=caption.source_field)
        _atomic_write(paths['json_path'], json_text)
        _atomic_write(paths['txt_path'], tags)
        db.flush()
        result = _snapshot(db, dataset_id, item_id)[0]
        transaction.commit()
        return result
