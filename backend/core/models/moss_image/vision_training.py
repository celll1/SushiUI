"""Native Qwen visual ownership for reference-conditioned training."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D


def active(trainer):
    return bool(getattr(trainer,'train_image_encoder',getattr(trainer,'config',{}).get('train_image_encoder',D['train_image_encoder'])))


def validate(config,method):
    enabled=config.get('train_image_encoder',D['train_image_encoder'])
    if type(enabled) is not bool:raise ValueError('MOSS train_image_encoder must be boolean')
    if not enabled:return
    if method not in ('full_finetune','lora','controlnet','relora'):raise ValueError('MOSS native visual updates require Full, LoRA, ReLoRA or Control training')
    if not config.get('use_reference_images',D['use_reference_images']):raise ValueError('MOSS visual updates require explicit native references')
    if config.get('text_encoding_mode',D['text_encoding_mode'])!='onthefly_gpu':raise ValueError('MOSS visual updates require live onthefly_gpu encoding')
    if method!='full_finetune' and config.get('qwen_convrot_training_forward',D['qwen_convrot_training_forward']) not in ('auto','dequant'):
        raise ValueError('MOSS visual adapters require default ConvRot execution')
    if config.get('gradient_routing_ve',D['gradient_routing_ve']):raise ValueError('MOSS native vision does not use standalone VE gradient routing')
    rate=config.get('image_encoder_lr',D['image_encoder_lr'])
    if rate is not None and (isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<0):
        raise ValueError('MOSS image_encoder_lr must be finite and nonnegative')


def prepare(trainer):
    if not active(trainer):return
    from core.training.adapters.base_adapter import reject_quantized_base
    reject_quantized_base(trainer.text_encoder.visual,model_label='MOSS Qwen vision full fine-tuning')
    from .full_text import align_cpu_storage
    align_cpu_storage(trainer.text_encoder)
    trainer.text_encoder.visual.requires_grad_(True).train()


def runtime_recipe(trainer):
    if not active(trainer):return None
    from .text_adapters import bind_frozen_identity
    return dict(format='native-qwen-vision-full-v1' if getattr(trainer,'trains_base_weights',False) else 'native-qwen-vision-linears-v1',source_sha256=bind_frozen_identity(trainer),
        train_text_encoder=bool(trainer.train_text_encoder),weight_dtype=str(trainer.weight_dtype),
        training_dtype=str(trainer.training_dtype),mixed_precision=trainer.mixed_precision)
