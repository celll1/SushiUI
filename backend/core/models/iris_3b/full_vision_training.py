"""Dense Vision ownership for reference-capable Iris Full training."""
import math

from api.param_defaults import TRAINING_DEFAULTS

from .training_references import reference_capable


def prepare(trainer):
    encoder = trainer.iris_3b_encoder
    enabled = trainer.config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])
    if type(enabled) is not bool:
        raise ValueError('Iris train_vision_encoder requires a boolean')
    if not reference_capable(encoder):
        if enabled:
            raise ValueError('Iris Vision training requires its reference-capable encoder')
        return
    if enabled and trainer.config.get('use_reference_images', TRAINING_DEFAULTS['use_reference_images']) is not True:
        raise ValueError('Iris Vision training requires use_reference_images=true')
    from core.training.adapters.base_adapter import reject_quantized_base
    if enabled:
        reject_quantized_base(encoder.vision, model_label='Iris Qwen3-VL Vision')
    trainer.iris_3b_vision = encoder.vision
    encoder.vision.requires_grad_(enabled).train(enabled)
    if enabled and trainer.gradient_checkpointing:
        encoder.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})


def parameter_group(trainer):
    vision = getattr(trainer, 'iris_3b_vision', None)
    parameters = [] if vision is None else [p for p in vision.parameters() if p.requires_grad]
    if not parameters:
        return None
    value = trainer.config.get('vision_encoder_lr', TRAINING_DEFAULTS['vision_encoder_lr'])
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError('Iris vision_encoder_lr requires a finite nonnegative rate or null')
    from core.training.adapters.base_adapter import resolve_component_lr
    rate = float(value) if value is not None else resolve_component_lr(trainer, 'text_encoder_lr', label='Iris Vision')
    return dict(params=parameters, lr=rate, name='vision_encoder', component='vision_encoder')


def estimate_checkpoint_bytes(trainer, parts):
    from core.training.base_trainer import all_optimizers
    from core.training.checkpoint_space import estimate_set_bytes
    parameters = {id(p): p for optimizer in all_optimizers(trainer)
                  for group in optimizer.param_groups for p in group['params']}
    pending = (sum(p.grad.numel() * p.grad.element_size() for p in parameters.values() if p.grad is not None)
               if getattr(trainer, '_concept_multiplier_active', False) else 0)
    measured = max((w for w, _ in parts), default=0) + max((s for _, s in parts), default=0)
    if measured:
        return measured + pending
    modules = [trainer.transformer]
    encoder = trainer.iris_3b_encoder
    if reference_capable(encoder):
        modules += [encoder.decoder, encoder.vision]
    elif trainer.train_text_encoder or getattr(encoder, '_iris_decoder_checkpoint_identity', None):
        modules.append(encoder.decoder)
    dtype = getattr(trainer, 'output_dtype', None)
    weights = sum(value.numel() * (dtype.itemsize if dtype is not None and value.is_floating_point() else value.element_size())
                  for module in modules for value in module.state_dict().values())
    owned = {id(p) for module in modules for p in module.parameters()}
    weights += sum(p.numel() * p.element_size() for key, p in parameters.items() if key not in owned)
    state = estimate_set_bytes(sum(p.numel() for p in parameters.values()), 0, trainer.config.get('optimizer'))
    total = weights + state + pending + 1024**2
    if trainer.use_ema:
        total += weights + sum(value.numel() * value.element_size() for value in trainer.ema_shadow.values())
    return total


def validate_conditioning(trainer, embeddings):
    vision = getattr(trainer, 'iris_3b_vision', None)
    if vision is None or not any(p.requires_grad for p in vision.parameters()):
        return
    from core.training.base_trainer import all_optimizers
    visual = {id(p) for p in vision.parameters()}
    outside = any(id(p) not in visual and p.requires_grad for optimizer in all_optimizers(trainer)
                  for group in optimizer.param_groups for p in group['params'])
    if not outside and not embeddings.requires_grad:
        raise ValueError('Iris Vision-only training requires reference conditioning in every update; '
                         'unreferenced or CFG-null batches have no trainable gradient path')
