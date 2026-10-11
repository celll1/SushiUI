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


def ensure_reference_encoder(owner,*,cancelled=None):
    from .training_references import reference_capable
    check_cancelled(cancelled)
    components=owner.iris_3b_components
    source=components['text_encoder']
    if reference_capable(source):
        return source
    from .reference_encoder import IrisReferenceTextEncoder
    replacement=IrisReferenceTextEncoder.from_native(source,max_reference_tokens=None,cancelled=cancelled)
    check_cancelled(cancelled)
    components['text_encoder']=replacement
    components['tokenizer']=replacement.tokenizer
    components['config'].text_encoder=replacement.cfg
    components['reference_recipe']=replacement.conditioning_recipe()
    return replacement
