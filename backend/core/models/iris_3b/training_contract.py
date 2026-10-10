"""The native Iris training objective cannot be changed by shared settings."""
from api.param_defaults import TRAINING_DEFAULTS


def validate_training_objective(options):
    for key,required in (('noise_process','flow'),('prediction_target','velocity')):
        value=options.get(key,TRAINING_DEFAULTS[key])
        if not isinstance(value,str) or value not in ('auto',required):
            raise ValueError(f'Iris {key} requires auto or {required}; native RGB flow/velocity '
                             'training cannot change objective, even with strict_validation=false')
