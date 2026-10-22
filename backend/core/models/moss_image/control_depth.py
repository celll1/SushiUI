"""Control depth ownership and versioned training-only artifact provenance."""
import json
from .training_depth import recipe as depth_recipe,validate,trainable_block_span

KEY='moss_control_training_depth'


def recipe(config):
    depth=depth_recipe(config)
    if depth is None:return None
    return dict(format='moss-control-depth-v1',depth=depth,
        routing='dense-control-before-each-sparse-dit-block',
        stochastic='combined-control-and-dit-residual',
        folded='middle-control-and-shared-encoder-with-frozen-outer-blocks')


def read(metadata,depth=None):
    if KEY not in metadata:return None
    try:
        record=json.loads(metadata[KEY])
        if not isinstance(record,dict) or not isinstance(record.get('depth'),dict):raise ValueError('invalid policy shape')
        config=record['depth']
        validate(config,depth)
        if record!=recipe(config):raise ValueError('noncanonical policy')
    except (ValueError,TypeError,KeyError) as exc:
        raise ValueError('Invalid MOSS Control training depth contract') from exc
    return record


def metadata(trainer):
    record=recipe(trainer.config)
    return {} if record is None else {KEY:json.dumps(record,sort_keys=True)}


def validate_resume(trainer,saved):
    expected=recipe(trainer.config)
    if read(saved,len(trainer.transformer.layers))!=expected:
        raise ValueError('MOSS Control training depth contract differs from this run')


def configure(trainer,control):
    span=trainable_block_span(trainer)
    if span is not None:
        for index,block in enumerate(control.blocks):
            if not span[0]<=index<span[1]:block.requires_grad_(False)
