"""Raw single-image contracts; a Qwen frame axis never denotes a training video."""
QWEN_FRAME_CODECS={'AutoencoderKLQwenImage','AutoencoderKLQwenImage21'}


def validate_contract(*,name,ndim,channels,output_channels):
    if channels not in (3,4) or output_channels!=channels:
        raise ValueError('VAE image training requires matching RGB or RGBA pixel channels')
    if ndim not in (4,5) or ndim==5 and name not in QWEN_FRAME_CODECS:
        raise ValueError('VAE image training supports 2D codecs and single-frame Qwen codecs; video training is not connected')
    return dict(ndim=ndim,pixel_channels=channels)


def module_contract(vae):
    name=type(vae).__name__
    config=vae.config
    if name not in QWEN_FRAME_CODECS:
        from torch import nn
        if any(isinstance(module,nn.Conv3d) for module in vae.modules()):
            raise ValueError('VAE image training supports single-frame Qwen codecs, not arbitrary video codecs')
    channels=getattr(config,'in_channels',None) or getattr(config,'input_channels',3)
    output=getattr(config,'out_channels',None) or getattr(config,'output_channels',channels)
    contract=validate_contract(name=name,ndim=5 if name in QWEN_FRAME_CODECS else 4,
        channels=channels,output_channels=output)
    scale=getattr(vae,'spatial_compression_ratio',None)
    if scale is None:
        blocks=getattr(config,'block_out_channels',None)
        scale=2**(len(blocks)-1) if blocks else 1
    if type(scale) is not int or scale<1:raise ValueError('Invalid VAE spatial compression ratio')
    contract['spatial_scale']=scale
    return contract
