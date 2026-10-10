"""Persist uploaded training-preview images independently of temporary storage."""
import hashlib
import os
from pathlib import Path
import tempfile

from api.temp_image_utils import resolve_temp_image_path, TempImageRefError


def resolve_training_sample_images(prompts, temp_dir, output_dir):
    result = []
    for prompt in prompts or []:
        value = dict(prompt)
        for key in ('condition_image_path', 'reference_image_path'):
            reference = value.get(key, '')
            if not reference or not reference.startswith('temp_img://'):
                continue
            try:
                source = Path(resolve_temp_image_path(reference, temp_dir))
            except TempImageRefError as exc:
                print(f'[Training] WARNING: {key}: {exc}')
                value[key] = ''
                continue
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
                value[key] = str(saved.resolve())
            finally:
                if scratch is not None and scratch.exists():
                    scratch.unlink()
        result.append(value)
    return result
