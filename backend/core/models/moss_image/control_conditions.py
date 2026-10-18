"""Deterministic CPU condition generation for native MOSS Control training."""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import random
import tempfile

import numpy as np
from PIL import Image, PngImagePlugin
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.controlnet_condition_generator import ControlNetConditionGenerator, PREPROCESSOR_REGISTRY, _load_processor
from .control_crop import aligned_image, crop_recipe


def validate(config):
    names = config.get('condition_preprocessors', D['condition_preprocessors'])
    if names is not None and (not isinstance(names, list) or any(not isinstance(name, str) or name not in PREPROCESSOR_REGISTRY for name in names)):
        raise ValueError('MOSS condition_preprocessors must be a list of registered preprocessor names')
    if config.get('condition_cache_mode', D['condition_cache_mode']) not in ('on_the_fly', 'pre_generate'):
        raise ValueError('MOSS condition_cache_mode must be on_the_fly or pre_generate')


@contextmanager
def isolated_rng(seed):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def provider(trainer):
    value = getattr(trainer, '_moss_condition_provider', None)
    if value is None:
        value = ConditionProvider(trainer)
        trainer._moss_condition_provider = value
    return value


class ConditionProvider:
    def __init__(self, trainer):
        self.trainer = trainer
        config = {key: getattr(trainer, key) for key in ('condition_preprocessors', 'condition_cache_mode')}
        validate(config)
        self.names = list(config['condition_preprocessors'] or [])
        self.mode = config['condition_cache_mode']
        self.generator = ControlNetConditionGenerator(self.names) if self.names else None
        self.cache = Path(trainer.output_dir) / '.moss-conditions'
        try:
            self.processor_version = version('controlnet_aux')
        except PackageNotFoundError:
            self.processor_version = 'unavailable'

    def stopped(self):
        return (Path(self.trainer.output_dir) / '.stop_training').exists()

    def recipe(self, item, width, height, epoch):
        path = Path(item['image_path'])
        source_identity=item.get('_moss_online_identity',str(path.resolve()))
        payload = json.dumps([int(self.trainer.run_seed), source_identity, int(epoch)], ensure_ascii=False).encode()
        selection = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
        name = self.names[selection % len(self.names)]
        crop=crop_recipe(item)
        return dict(**(dict(crop=crop) if crop is not None else {}),format='moss-condition-v1', source=hashlib.sha256(path.read_bytes()).hexdigest(),
            width=width, height=height, processor=name, version=self.processor_version,
            call=PREPROCESSOR_REGISTRY[name].get('call_kwargs', {}), seed=selection)

    def image(self, item, width, height, epoch):
        from .dynamic_crop import static_fit
        static_fit(self.trainer,item)
        references = item.get('reference_images') or []
        if references:
            with Image.open(references[0]) as image:
                return aligned_image(image,item,width,height)
        if self.generator is None:
            return None
        recipe = self.recipe(item, width, height, epoch)
        encoded = json.dumps(recipe, sort_keys=True)
        target = self.cache / (hashlib.sha256(encoded.encode()).hexdigest() + '.png')
        if self.mode == 'pre_generate' and target.is_file():
            with Image.open(target) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (width, height) or image.info.get('moss_condition_recipe') != encoded or image.info.get('moss_condition_pixels') != hashlib.sha256(image.tobytes()).hexdigest():
                    raise ValueError(f'Invalid MOSS condition cache: {target.name}')
                return image.copy()
        with isolated_rng(recipe['seed']), torch.no_grad():
            processor = _load_processor(recipe['processor'])
            if hasattr(processor, 'to'):
                processor.to('cpu')
            if recipe.get('crop') is None:
                image = self.generator.generate_condition(item['image_path'], width, height, preprocessor_type=recipe['processor'])
            else:
                with Image.open(item['image_path']) as source:
                    pixels=aligned_image(source,item,width,height)
                image=processor(pixels,**recipe['call'])
                if isinstance(image,np.ndarray):image=Image.fromarray(image)
                image=image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
        if self.mode == 'pre_generate':
            self.cache.mkdir(parents=True, exist_ok=True)
            info = PngImagePlugin.PngInfo()
            info.add_text('moss_condition_recipe', encoded)
            info.add_text('moss_condition_pixels', hashlib.sha256(image.tobytes()).hexdigest())
            with tempfile.NamedTemporaryFile(dir=self.cache, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
            try:
                image.save(temporary, format='PNG', pnginfo=info)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return image


def condition_tensor(trainer, item, width, height, epoch):
    image = provider(trainer).image(item, width, height, epoch)
    if image is None:
        return None
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0)


def prepare_epoch(trainer, batches, epoch, progress_callback=None):
    from .dynamic_crop import active
    if active(trainer):return
    if getattr(trainer,'_is_outpaint_mode',False):return
    if trainer.condition_cache_mode != 'pre_generate' or not trainer.condition_preprocessors:
        return
    conditions = provider(trainer)
    pending = {}
    for batch in batches:
        for item, _dataset in batch:
            width = item.get('width') or item.get('bucket_width')
            height = item.get('height') or item.get('bucket_height')
            key = (item['image_path'], width, height)
            if not item.get('reference_images'):
                pending[key] = item
    for index, ((_, width, height), item) in enumerate(pending.items(), 1):
        if conditions.stopped():
            return
        conditions.image(item, width, height, epoch)
        if progress_callback:
            progress_callback(phase='condition_cache', step=index, total=len(pending), epoch=epoch)


def checkpoint_recipe(trainer):
    if getattr(trainer,'_is_outpaint_mode',False):
        from .control_outpaint import recipe
        return recipe(trainer)
    conditions = provider(trainer)
    return json.dumps(dict(format='moss-condition-v1', processors=conditions.names,
        version=conditions.processor_version if conditions.names else None,
        calls={name:PREPROCESSOR_REGISTRY[name].get('call_kwargs', {}) for name in conditions.names}), sort_keys=True)


def validate_checkpoint(trainer, metadata):
    saved = metadata.get('moss_condition_recipe')
    if saved is None and not trainer.condition_preprocessors and not getattr(trainer,'_is_outpaint_mode',False):
        return
    if saved != checkpoint_recipe(trainer):
        raise ValueError('MOSS Control continuation requires the same condition preprocessing recipe')


def sample_condition(trainer, width, height):
    paired = trainer._load_sample_condition_image()
    if paired is not None or not trainer.condition_preprocessors:
        return paired
    for dataset in getattr(trainer, '_training_datasets', None) or []:
        items = dataset.get('items', []) if isinstance(dataset, dict) else dataset.items
        for item in items:
            return provider(trainer).image(item, width, height, getattr(trainer, '_current_epoch', 0))
    return None
