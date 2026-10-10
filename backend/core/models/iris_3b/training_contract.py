"""The native Iris training objective cannot be changed by shared settings."""
from api.param_defaults import TRAINING_DEFAULTS


def validate_training_objective(options):
    for key,required in (('noise_process','flow'),('prediction_target','velocity')):
        value=options.get(key,TRAINING_DEFAULTS[key])
        if not isinstance(value,str) or value not in ('auto',required):
            raise ValueError(f'Iris {key} requires auto or {required}; native RGB flow/velocity '
                             'training cannot change objective, even with strict_validation=false')


def validate_training_components(options):
    pending = ('train_text_encoder', 'train_image_encoder', 'train_vision_encoder',
               'use_reference_images', 'gradient_routing_ve')
    for key in pending:
        if options.get(key, TRAINING_DEFAULTS[key]):
            raise ValueError(f'Iris {key} integration is pending; no matching training component is wired')
    if options.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path']):
        raise ValueError('Iris vision_encoder_path integration is pending; diagnostic reference_image_path '
                         'does not use a vision encoder')


def validate_training_options(options):
    validate_training_objective(options)
    validate_training_components(options)
