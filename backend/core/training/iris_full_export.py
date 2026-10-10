"""CPU inference-only export, with resumable Iris checkpoints left untouched."""
import json
import os
from pathlib import Path
import shutil
import tempfile


def export_iris_full_checkpoint(checkpoint, output_dir, *, overwrite=False):
    import torch
    from core.models.iris_3b.loader import load_model, save_model
    from core.models.iris_3b.quantization import convert_model
    checkpoint, root = Path(checkpoint).resolve(), Path(output_dir).resolve()
    if checkpoint.parent != root or not checkpoint.is_file():
        raise ValueError('Iris export source must be a checkpoint file inside this run')
    model, cfg = load_model(checkpoint, dtype=torch.float32)
    from core.models.iris_3b.text_artifacts import read_decoder_artifact
    text_decoder = read_decoder_artifact(checkpoint)
    if any(value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
           for value in model.state_dict().values()):
        raise ValueError('Iris training export requires a floating full checkpoint')
    parent = root / 'exports'
    parent.mkdir(exist_ok=True)
    if parent.resolve().parent != root:
        raise ValueError('Iris training export directory must stay inside this run')
    published, backup = parent / 'int8_convrot', parent / '.int8_convrot_previous'
    for target in (published, backup):
        if target.resolve() != parent.resolve() / target.name:
            raise ValueError('Iris training export refuses linked destinations')
    if os.path.lexists(backup):
        raise FileExistsError(f'Previous export replacement is incomplete: {backup}')
    if os.path.lexists(published) and (not overwrite or not published.is_dir()):
        raise FileExistsError('INT8 ConvRot export already exists; choose overwrite')
    with tempfile.TemporaryDirectory(prefix='.iris_int8_convrot_', dir=parent) as temporary:
        staging = Path(temporary) / 'package'
        staging.mkdir()
        report = convert_model(model.requires_grad_(False).eval(), 'int8_convrot')
        if report['converted'] == 0:
            raise ValueError('Iris checkpoint has no ConvRot-compatible Linear layers')
        save_model(model, cfg, staging / 'iris_3b_int8_convrot.safetensors',
                   extra_metadata={'inference_export': 'int8_convrot', 'source_checkpoint': checkpoint.name},
                   text_decoder=text_decoder)
        (staging / 'conversion.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        if published.exists():
            os.replace(published, backup)
        try:
            os.replace(staging, published)
        except BaseException:
            if backup.exists():
                os.replace(backup, published)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    return published
