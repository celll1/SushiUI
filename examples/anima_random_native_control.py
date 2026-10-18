"""Random image DiT with a frozen pretrained text conditioner and native codec IO."""
import torch
import hashlib


def fingerprint(module):
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape),value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def initialize(source, channels, seed):
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import native_config
    config=dict(native_config(source),in_channels=channels,out_channels=channels,use_llm_adapter=False)
    conditioner=getattr(source,'llm_adapter',None) if source.use_llm_adapter else None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=Anima(**config)
    if conditioner is not None:
        model.llm_adapter=conditioner.requires_grad_(False)
        model.use_llm_adapter=True
    original_image_ids={id(p) for name,p in source.named_parameters() if not name.startswith('llm_adapter.')}
    assert not original_image_ids & {id(p) for name,p in model.named_parameters() if not name.startswith('llm_adapter.')}
    assert not any(hasattr(model,name) for name in (
        'vae_latent_bridge','latent_detail_refiner','anima_partition_global_adapter','_residual_unet_spec'))
    return model
