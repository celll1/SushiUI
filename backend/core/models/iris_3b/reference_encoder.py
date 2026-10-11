"""Qwen image-prefix conditioning foundation; public training wiring is separate."""
from dataclasses import replace
import hashlib
import json

from PIL import Image
import torch

from .text_encoder import IrisTextEncoder
from .vendor.text.base import TextEncoding
from .vendor.text.qwen3_vl import _PROMPT_PREFIX


def _tokenizer_recipe(tokenizer):
    value = json.loads(tokenizer.backend_tokenizer.to_str())
    value.pop('padding', None)
    value.pop('truncation', None)
    return value, getattr(tokenizer, 'split_special_tokens', False)


class IrisReferenceTextEncoder(IrisTextEncoder):
    def __init__(self, cfg, *, max_reference_tokens, device='cpu'):
        if type(max_reference_tokens) is not int or max_reference_tokens < 1:
            raise ValueError('Iris reference token budget requires a positive integer')
        from .encoder_override import inspect_encoder
        cfg = replace(cfg, pretrained=inspect_encoder(cfg.pretrained, cfg))
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(cfg.pretrained, local_files_only=True)
        self.max_reference_tokens = max_reference_tokens
        super().__init__(cfg, device=device)
        self._validate_processor()
        self.reference_model.to(self.device).eval().requires_grad_(False)

    def _validate_processor(self):
        if _tokenizer_recipe(self.processor.tokenizer) != _tokenizer_recipe(self.tokenizer):
            raise ValueError('Iris reference processor/tokenizer identity disagrees')
        vision = self.reference_model.config.vision_config
        image = self.processor.image_processor
        for key, expected in (('patch_size', vision.patch_size),
                              ('temporal_patch_size', vision.temporal_patch_size),
                              ('merge_size', vision.spatial_merge_size)):
            if getattr(image, key, None) != expected:
                raise ValueError(f'Iris reference processor {key} disagrees with Vision')
        for key in ('image_token_id', 'vision_start_token_id', 'vision_end_token_id'):
            actual = getattr(self.processor, key, None)
            if type(actual) is not int or actual != getattr(self.reference_model.config, key):
                raise ValueError(f'Iris reference processor {key} disagrees with Qwen')
        if self.max_reference_tokens + self.max_length + self._prefix_len > self.decoder.config.max_position_embeddings:
            raise ValueError('Iris reference token budget exceeds Qwen context capacity')

    @classmethod
    def from_native(cls,source,*,max_reference_tokens,cancelled=None,vision_source=None,preserve_vision_weights=False):
        from .generation_references import check_cancelled
        from .reference_loading import preflight_source
        from .text_artifacts import decoder_config
        from .reference_source import load_vision
        from transformers import AutoProcessor,Qwen3VLConfig,Qwen3VLModel
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        check_cancelled(cancelled)
        if source.decoder.training or any(p.requires_grad for p in source.decoder.parameters()):
            raise ValueError('Iris generation reference promotion requires a frozen eval decoder')
        cfg,budget=preflight_source(source.cfg if vision_source is None else replace(source.cfg,pretrained=vision_source),max_reference_tokens)
        local=Qwen3VLConfig.from_pretrained(cfg.pretrained,local_files_only=True)
        if decoder_config(local.text_config)!=decoder_config(source.decoder.config):
            raise ValueError('Iris reference source disagrees with loaded decoder configuration')
        local._attn_implementation=cfg.attn_implementation
        with torch.random.fork_rng(devices=[]):
            with torch.device('meta'):parent=Qwen3VLModel(local)
            if preserve_vision_weights:
                vision=source.vision
            else:
                with torch.device('cpu'):
                    vision=Qwen3VLVisionModel(local.vision_config)
                transient=[(module,key,value) for module in vision.modules() for key,value in module._buffers.items()
                           if key in module._non_persistent_buffers_set]
                vision.to(dtype=getattr(torch,cfg.dtype))
                # HF keeps nonpersistent rotary buffers in their constructor precision.
                for module,key,value in transient:module._buffers[key]=value
        result=cls.__new__(cls)
        result.__dict__.update(source.__dict__)
        result.cfg=cfg
        result.processor=AutoProcessor.from_pretrained(cfg.pretrained,local_files_only=True)
        result.max_reference_tokens=budget
        parent.language_model=source.decoder
        parent.visual=vision
        parent.training=False
        result.reference_model=parent
        result._iris_native_reference_source=True
        result._validate_processor()
        if not preserve_vision_weights:
            load_vision(vision,cfg.pretrained,cancelled=cancelled)
        check_cancelled(cancelled)
        return result

    def _retain_components(self, model):
        self.reference_model = model.model

    @property
    def vision(self):
        return self.reference_model.visual

    def to(self, device):
        self.device = torch.device(device)
        self.reference_model.to(self.device)
        return self

    def _check_cancelled(self, cancelled):
        if cancelled is not None and cancelled():
            from .runtime import IrisCancelled
            raise IrisCancelled('Iris reference encoding cancelled')

    def conditioning_recipe(self):
        from .conditioning_contract import conditioning_contract
        image = self.processor.image_processor
        visual = self.reference_model.config.vision_config.to_dict()
        for key in ('_name_or_path', 'transformers_version', 'torch_dtype', 'dtype'):
            visual.pop(key, None)
        value = dict(schema_version=1, recipe='qwen3_vl_image_prefix_caption_suffix_v1',
                    native_text=conditioning_contract(self),
                    image_processor=image.to_dict(), vision_config=visual,
                    image_token_id=self.processor.image_token_id,
                    vision_start_token_id=self.processor.vision_start_token_id,
                    vision_end_token_id=self.processor.vision_end_token_id,
                    max_reference_tokens=self.max_reference_tokens,
                    null_policy='text_only_negative_or_empty', order='per_row_prefix')
        return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))

    def conditioning_recipe_sha256(self):
        raw = json.dumps(self.conditioning_recipe(), sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    def _check_image_budget(self, images):
        image = self.processor.image_processor
        predict = getattr(image, 'get_number_of_image_patches', None)
        if getattr(image, 'do_resize', False) and callable(predict):
            count = sum(int(predict(item.height, item.width)) // (image.merge_size ** 2)
                        for item in images)
            if count > self.max_reference_tokens:
                raise ValueError('Iris reference images exceed the image-token budget')

    def _prepare_reference(self, images):
        markup = ''.join(self.processor.vision_start_token + self.processor.image_token +
                         self.processor.vision_end_token for _ in images)
        prepared = self.processor(text=[_PROMPT_PREFIX + markup],
                                  images=images, return_tensors='pt', add_special_tokens=False,
                                  padding=False, truncation=False)
        ids = prepared['input_ids']
        grid = prepared['image_grid_thw']
        if ids.ndim != 2 or ids.shape[0] != 1 or grid.shape != (len(images), 3):
            raise ValueError('Iris reference processor returned invalid image grids/tokens')
        if not torch.equal(ids[0, :self._prefix_len].cpu(), self._prefix_ids):
            raise ValueError('Iris reference processor changed the native prompt prefix')
        merge = self.processor.image_processor.merge_size
        count = int((grid.prod(dim=1) // (merge * merge)).sum())
        if count < 1 or count > self.max_reference_tokens:
            raise ValueError('Iris reference images exceed the image-token budget')
        if int((ids == self.processor.image_token_id).sum()) != count:
            raise ValueError('Iris reference image placeholders disagree with Vision grids')
        limit = self.decoder.config.max_position_embeddings
        if ids.shape[1] + self.max_length > limit:
            raise ValueError('Iris reference prefix exceeds the Qwen context budget')
        return prepared

    def _select(self, output, start, mask):
        stop = start + self.max_length
        if self.hidden_layers:
            if output.hidden_states is None or len(output.hidden_states) <= self.hidden_layers[-1]:
                raise RuntimeError('Qwen reference decoder omitted selected hidden layers')
            states = torch.stack([output.hidden_states[i][:, start:stop]
                                  for i in self.hidden_layers], dim=2)
            states = states * mask[:, :, None, None].to(states.dtype)
        else:
            states = output.last_hidden_state[:, start:stop]
            states = states * mask[:, :, None].to(states.dtype)
        return TextEncoding(states, mask)

    def _run_references(self, prompts, reference_images, cancelled):
        self._check_cancelled(cancelled)
        if reference_images is None:
            result = self._run(prompts)
            self._check_cancelled(cancelled)
            return result
        if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) for p in prompts):
            raise ValueError('Iris reference encoding requires a nonempty list of captions')
        if not isinstance(reference_images, (list, tuple)) or len(reference_images) != len(prompts):
            raise ValueError('Iris reference rows must match caption batch size')
        rows = []
        for row in reference_images:
            self._check_cancelled(cancelled)
            if row is None:
                rows.append([])
            elif isinstance(row, (list, tuple)) and all(isinstance(image, Image.Image) for image in row):
                if len(row) > self.max_reference_tokens or any(min(image.size) < 1 for image in row):
                    raise ValueError('Iris reference row exceeds image/token limits')
                self._check_image_budget(row)
                rows.append([image.convert('RGB').copy() for image in row])
            else:
                raise ValueError('Iris reference rows require ordered PIL images or null')
        if not any(rows):
            result = self._run(prompts)
            self._check_cancelled(cancelled)
            return result
        plans = []
        for row in rows:
            self._check_cancelled(cancelled)
            plans.append(self._prepare_reference(row) if row else None)
        captions = self._tokenize_captions(prompts)
        reserved = {self.reference_model.config.image_token_id, self.reference_model.config.video_token_id,
                    self.reference_model.config.vision_start_token_id,
                    self.reference_model.config.vision_end_token_id}
        for row, ids in zip(rows, captions):
            if row and reserved.intersection(ids):
                raise ValueError('Iris reference captions cannot contain vision placeholders')
        previous_rope = self.reference_model.rope_deltas
        results = []
        try:
            for prepared, caption in zip(plans, captions):
                self._check_cancelled(cancelled)
                prefix = self._prefix_ids if prepared is None else prepared['input_ids'][0].cpu()
                start = len(prefix)
                stop = start + self.max_length
                ids = torch.full((1, stop), self._pad_id, dtype=torch.long)
                mask = torch.zeros_like(ids)
                ids[0, :start] = prefix
                n = min(len(caption), self.caption_budget)
                if n:
                    ids[0, start:start+n] = torch.tensor(caption[:n], dtype=torch.long)
                ids[0, start+n:start+n+self._suffix_len] = self._suffix_ids
                mask[0, :start+n+self._suffix_len] = 1
                kwargs = dict(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                              use_cache=False, output_hidden_states=bool(self.hidden_layers), return_dict=True)
                if prepared is None:
                    output = self.decoder(**kwargs)
                else:
                    types = torch.zeros_like(ids)
                    types[0, :start] = (prefix == self.processor.image_token_id).to(torch.long)
                    kwargs.update(pixel_values=prepared['pixel_values'].to(
                        device=self.device, dtype=next(self.vision.parameters()).dtype),
                        image_grid_thw=prepared['image_grid_thw'].to(self.device),
                        mm_token_type_ids=types.to(self.device))
                    output = self.reference_model(**kwargs)
                self._check_cancelled(cancelled)
                results.append(self._select(output, start, mask[:, start:stop].to(self.device)))
            return TextEncoding(torch.cat([result.embeddings for result in results]),
                                torch.cat([result.mask for result in results]))
        finally:
            self.reference_model.rope_deltas = previous_rope

    @torch.no_grad()
    def encode(self, prompts, reference_images=None, *, cancelled=None):
        return self._run_references(prompts, reference_images, cancelled)

    def encode_training(self, prompts, reference_images=None, *, cancelled=None):
        return self._run_references(prompts, reference_images, cancelled)
