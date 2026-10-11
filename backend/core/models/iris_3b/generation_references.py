"""Generation-owned RGB references and native multimodal encoder promotion."""
from contextlib import contextmanager
from PIL import Image


def ordered_images(value):
    if value is None:
        return []
    if not isinstance(value,(list,tuple)) or any(not isinstance(image,Image.Image) for image in value):
        raise ValueError('Iris ref_images requires an ordered image list')
    return list(value)


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        from .runtime import IrisCancelled
        raise IrisCancelled('Iris reference generation cancelled')


@contextmanager
def owned_rgb(images,*,cancelled=None):
    owned=[]
    try:
        for source in ordered_images(images):
            check_cancelled(cancelled)
            image=source.convert('RGB')
            owned.append(image)
            image.load()
        check_cancelled(cancelled)
        yield owned
    finally:
        for image in owned:image.close()


def ensure_reference_encoder(owner,*,max_reference_tokens=None,cancelled=None):
    from .training_references import reference_capable
    from .reference_loading import validate_budget
    validate_budget(max_reference_tokens)
    check_cancelled(cancelled)
    components=owner.iris_3b_components
    source=components['text_encoder']
    from .reference_encoder import IrisReferenceTextEncoder
    if reference_capable(source):
        if not getattr(source,'_iris_native_reference_source',False):
            if max_reference_tokens is not None and max_reference_tokens!=source.max_reference_tokens:
                raise ValueError('Iris reference adapter budget disagrees with the immutable Vision bundle')
            return source
        from api.param_defaults import IRIS_REFERENCE_DEFAULTS
        available=source.decoder.config.max_position_embeddings-source.max_length-source._prefix_len
        budget=min(IRIS_REFERENCE_DEFAULTS['max_reference_tokens'],available) if max_reference_tokens is None else max_reference_tokens
        if budget<1 or budget>available:
            raise ValueError('Iris reference adapter budget exceeds Qwen context capacity')
        if budget==source.max_reference_tokens:return source
        replacement=IrisReferenceTextEncoder.__new__(IrisReferenceTextEncoder)
        replacement.__dict__.update(source.__dict__)
        replacement.max_reference_tokens=budget
    else:
        replacement=IrisReferenceTextEncoder.from_native(source,max_reference_tokens=max_reference_tokens,cancelled=cancelled)
    recipe=replacement.conditioning_recipe()
    check_cancelled(cancelled)
    components['text_encoder']=replacement
    components['tokenizer']=replacement.tokenizer
    components['config'].text_encoder=replacement.cfg
    components['reference_recipe']=recipe
    return replacement
