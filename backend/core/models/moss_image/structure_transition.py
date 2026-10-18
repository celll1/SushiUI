"""Validate source recipes across explicit Full topology transitions."""
from copy import copy


class _SourceModel:
    def __init__(self,model,**overrides):
        self.__dict__.update(overrides)
        self._source=model

    def __getattr__(self,name):return getattr(self._source,name)


def source_view(trainer):
    from core.rewiring.transition import model_receipt
    receipt=model_receipt(trainer)
    if receipt is None or receipt.get('architecture')!='moss_image':return None
    model=getattr(trainer.transformer,'module',trainer.transformer)
    pair=getattr(model,'vae_latent_bridge',None)
    if receipt['target']!=getattr(model,'_residual_unet_spec',None) or receipt['target_alignment']!=(pair.declaration if pair is not None else None):
        raise ValueError('MOSS transition target changed before restoration')
    alignment=receipt['source_alignment']
    if (pair is None)!=(alignment is None):raise ValueError('MOSS transition changed the external codec owner')
    pair=None if pair is None else _SourceModel(pair,declaration=alignment)
    source=_SourceModel(model,_residual_unet_spec=receipt['source'],vae_latent_bridge=pair)
    shadow=copy(trainer);shadow.transformer=source;shadow.transformer_original=source
    shadow.config=dict(trainer.config,dit_rewiring_spec=receipt['source'])
    return shadow


def validate_runtime_recipe(trainer,saved,current):
    source=source_view(trainer)
    if source is None or saved!=trainer.arch.training_runtime_recipe(source):
        raise ValueError('Training runtime recipe differs from the saved source checkpoint')
