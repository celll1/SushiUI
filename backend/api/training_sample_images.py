"""Persist uploaded training-preview images independently of temporary storage."""
import hashlib
import os
from pathlib import Path
import tempfile

from api.temp_image_utils import resolve_temp_image_path, TempImageRefError


def validate_sample_prompts(prompts):
    if not isinstance(prompts, list):
        raise ValueError('Sample prompts require a list of string mappings')
    for prompt in prompts:
        if not isinstance(prompt, dict):
            raise ValueError('Sample prompts require string mappings')
        for key, value in prompt.items():
            if key == 'reference_image_paths':
                if value is not None and (not isinstance(value, list) or
                        any(not isinstance(path, str) or not path.strip() for path in value)):
                    raise ValueError('reference_image_paths requires ordered nonempty string paths or null')
            elif not isinstance(key, str) or not isinstance(value, str):
                raise ValueError('Sample prompt fields require strings')
    return prompts


def _persist(reference, temp_dir, output_dir):
    if not reference or not reference.startswith('temp_img://'):
        return reference
    source = Path(resolve_temp_image_path(reference, temp_dir))
    destination = Path(output_dir) / 'sample_inputs'
    destination.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        digest = hashlib.sha256()
        with source.open('rb') as stream, tempfile.NamedTemporaryFile(
                dir=destination, prefix='.upload-', delete=False) as target:
            scratch = Path(target.name)
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
                target.write(chunk)
        saved = destination / (digest.hexdigest() + source.suffix.lower())
        os.replace(scratch, saved)
        return str(saved.resolve())
    finally:
        if scratch is not None and scratch.exists():
            scratch.unlink()


def resolve_training_sample_images(prompts, temp_dir, output_dir):
    validate_sample_prompts(prompts or [])
    result = []
    for prompt in prompts or []:
        value = dict(prompt)
        for key in ('condition_image_path', 'reference_image_path'):
            if key not in value:
                continue
            try:
                value[key] = _persist(value[key], temp_dir, output_dir)
            except TempImageRefError as exc:
                print(f'[Training] WARNING: {key}: {exc}')
                value[key] = ''
        paths = value.get('reference_image_paths')
        if paths is not None:
            try:
                value['reference_image_paths'] = [_persist(path, temp_dir, output_dir) for path in paths]
            except TempImageRefError as exc:
                raise ValueError(f'Invalid ordered sample reference: {exc}') from exc
        result.append(value)
    return result
