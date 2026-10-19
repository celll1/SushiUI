"""Initialize the default legacy-to-native migration with a clean prediction head."""
import torch


@torch.no_grad()
def convert(model, coefficient):
    from core.models.components.latent_adapter import validate_declaration
    from core.models.components.target_channel_io import TargetChannelIO
    from core.models.components.native_io_calibration import NativeImageReadout
    from .target_channel_io import fuse
    pair = getattr(model, 'vae_latent_bridge', None)
    if pair is None or not pair.ready:
        raise ValueError('Clean IO migration requires calibrated source codec boundaries')
    if getattr(model, 'latent_detail_refiner', None) is not None:
        raise ValueError('Remove the velocity refiner before clean IO migration')
    width = model.in_channels
    layout = NativeImageReadout.from_alignment(pair.declaration,patch=model.patch_spatial,channel_order='inner')
    channels, hidden, patch = layout.channels, model.model_channels, layout.patch
    if (patch,model.patch_temporal)!=(2,1) or getattr(model,'_residual_unet_spec',None):
        raise ValueError('Clean IO migration currently requires flat Anima image patch2')
    if (not isinstance(coefficient,torch.Tensor) or coefficient.shape != (layout.features,2*hidden)
            or not coefficient.is_floating_point() or not torch.isfinite(coefficient).all()):
        raise ValueError('Clean IO fit must contain finite native output weights for [h, sigma*h]')
    if not isinstance(pair,TargetChannelIO):
        pair = fuse(model,pair)
    elif 'output_prediction' in pair.declaration:
        raise ValueError('Source already has a clean prediction head')
    if hasattr(pair,'output_noise'):
        pair.output_noise.zero_()
        pair.output_noise.requires_grad_(False)
        pair.output_noise.grad = None
        pair.remove_output_noise()
    declaration = dict(validate_declaration(dict(pair.declaration,output_prediction='sample_v1')))
    replacement = TargetChannelIO(declaration,hidden,patch).to(model.final_layer.linear.weight)
    source = pair.state_dict()
    target = replacement.state_dict()
    for name,value in source.items():
        if name!='identity':
            target[name].copy_(value)
    replacement.load_state_dict(target,strict=True)
    replacement.output_time.copy_(coefficient[:,hidden:].to(replacement.output_time))
    replacement.output_halo.zero_()
    replacement.output_bias.zero_()
    model.final_layer.linear.weight.copy_(coefficient[:,:hidden].to(model.final_layer.linear.weight))
    model.vae_latent_bridge = replacement
    return dict(from_channels=width,to_channels=channels,
                output_prediction='sample_v1',loss_target='sample',output_R_removed=True,
                native_scale=layout.scale,norm=declaration['norm'],norm_pack=layout.norm_pack,
                source_codec_channels=declaration['old_channels'])
