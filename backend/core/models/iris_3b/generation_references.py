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
    from .reference_loading import preflight_source
    from .reference_encoder import IrisReferenceTextEncoder
    from .conditioning_contract import conditioning_contract
    from .text_artifacts import decoder_config
    cfg,budget=preflight_source(source.cfg,None)
    replacement=IrisReferenceTextEncoder(cfg,max_reference_tokens=budget,device='cpu')
    if (conditioning_contract(replacement)!=conditioning_contract(source) or
            decoder_config(replacement.decoder.config)!=decoder_config(source.decoder.config)):
        raise ValueError('Iris reference source disagrees with the loaded decoder conditioning')
    check_cancelled(cancelled)
    # Reuse learned or runtime-packed decoder parameters without dequantizing them.
    replacement.reference_model.language_model=source.decoder
    replacement.decoder=source.decoder
    if hasattr(source,'_iris_decoder_checkpoint_identity'):
        replacement._iris_decoder_checkpoint_identity=source._iris_decoder_checkpoint_identity
    components['text_encoder']=replacement
    components['tokenizer']=replacement.tokenizer
    components['config'].text_encoder=replacement.cfg
    components['reference_recipe']=replacement.conditioning_recipe()
    return replacement
