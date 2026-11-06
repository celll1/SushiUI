"""Anima execution port for native target-channel spatial initialization."""
import torch

from core.models.components.target_channel_io import TargetChannelIO, fold_input, POLICY, OFFSETS


class AnimaTargetChannelIO(TargetChannelIO):
    @torch.no_grad()
    def initialize_from_pair(self, incoming, outgoing):
        from core.models.components.latent_adapter import SpatialAlignmentPair, backbone_width
        declaration = dict(self.declaration)
        declaration.pop('channel_io')
        declaration.pop('output_prediction', None)
        declaration.pop('output_noise_disabled', None)
        with torch.random.fork_rng(devices=[]):
            source = SpatialAlignmentPair(declaration)
        source.initialize_from_pair(incoming, outgoing)
        if hasattr(self, 'noise_prior'):
            source.noise_prior.load_state_dict(self.noise_prior.state_dict())
        e, l = self._source_weights
        old, width, p = declaration['old_channels'], backbone_width(declaration), self.patch
        expanded_e = e.new_zeros(e.shape[0], width+1, p*p)
        expanded_e[:, :old] = e[:, :old*p*p].reshape(e.shape[0], old, p*p)
        expanded_e[:, -1] = e[:, -p*p:]
        expanded_l = l.new_zeros(p*p, width, l.shape[1])
        expanded_l[:, :old] = l.reshape(p*p, old, l.shape[1])
        model = self._model_ref()
        if model is None:
            raise RuntimeError('Target-channel calibration lost its model owner')
        fuse(model, source, input_weight=expanded_e.flatten(1), output_weight=expanded_l.flatten(0, 1))
        del self._source_weights, self._model_ref


@torch.no_grad()
def fuse_global(adapter, source):
    from core.models.anima.partition_global import AnimaPartitionGlobalAdapter
    c, width = source.declaration['new_channels'], adapter.latent_channels
    result = AnimaPartitionGlobalAdapter(c, adapter.hidden_dim, rank=adapter.rank,
        summary_tokens=adapter.summary_tokens, dtype=adapter.key.weight.dtype, channel_io=POLICY,
        position_encoding=adapter.metadata().get('position_encoding'))
    result.summary_queries.copy_(adapter.summary_queries)
    result.out.weight.copy_(adapter.out.weight)
    if adapter.position is not None:
        result.position.weight.copy_(adapter.position.weight)
    a = source.input.projection.weight.detach().double().cpu()
    bias = source.input.projection.bias.detach().double().cpu()
    delta = torch.zeros_like(a)
    if hasattr(source, 'noise_alignment'):
        old = source.declaration['old_channels']
        delta[:old] = -source.noise_alignment.incoming.double().cpu()
        delta[:old,:,1,1] += source.noise_alignment.white[:,:,0,0].double().cpu()
    for i, name in enumerate(('key','value','query')):
        weight = getattr(adapter,name).weight.detach().double().cpu()
        e = weight[:,:width*4].reshape(adapter.rank,width,2,2)
        kernel = fold_input(e,a,2)
        center = kernel[:,:,1:3,1:3].clone();kernel[:,:,1:3,1:3]=0
        getattr(result,name).weight.copy_(torch.cat((center.flatten(1),weight[:,-2:]),1))
        result.input_halo[i].copy_(kernel)
        result.input_bias[i].copy_(torch.einsum('dcij,c->d',e,bias))
        result.input_noise[i].copy_(fold_input(e,delta,2))
    return result.to(device=adapter.key.weight.device)


@torch.no_grad()
def fuse(model, source, *, input_weight=None, output_weight=None):
    """Initialize target projections in place; no source-width activation survives."""
    from core.models.components.wiring import ANIMA_LATENT_IO
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.split_linear import SplitLinear
    p = model.patch_spatial
    if p != 2 or model.patch_temporal != 1 or not model.concat_padding_mask:
        raise ValueError('This target-channel execution port requires Anima image patch2 and its padding mask')
    if source.declaration.get('grid_transport') is not None:
        raise ValueError('Target-channel folding requires native-codec diffusion states')
    if (getattr(model, 'parent_token_io', None) is not None and
            not isinstance(getattr(model, 'vae_latent_bridge', None), TargetChannelIO)):
        raise ValueError('Folding saved common parent IO is unsupported; initialize target channels before attaching that topology')
    if hasattr(source, 'noise_alignment'):
        from core.models.components.latent_adapter import NOISE_ESTIMATE, NOISE_OUTPUT_ESTIMATE
        if (source.declaration.get('noise_estimate') != NOISE_ESTIMATE or
                source.declaration.get('noise_output') != NOISE_OUTPUT_ESTIMATE):
            raise ValueError('Target-channel folding requires estimated input and output noise')
    if isinstance(model.x_embedder.proj[1], SplitLinear):
        model.x_embedder.proj[1] = model.x_embedder.proj[1].merged()
    if isinstance(model.final_layer.linear, SplitLinear):
        model.final_layer.linear = model.final_layer.linear.merged()
    e = (model.x_embedder.proj[1].weight if input_weight is None else input_weight).detach().double().cpu()
    l = (model.final_layer.linear.weight if output_weight is None else output_weight).detach().double().cpu()
    a = source.input.projection.weight.detach().double().cpu()
    b = source.output.projection.weight.detach().double().cpu()
    incoming_bias = source.input.projection.bias.detach().double().cpu()
    outgoing_bias = source.output.projection.bias.detach().double().cpu()
    old_width, c = a.shape[:2]
    d = e.shape[0]
    if e.shape[1] != (old_width+1)*p*p or l.shape != (p*p*old_width, d):
        raise ValueError('Native patch projection geometry disagrees with the source spatial bridge')
    ein = e[:, :old_width*p*p].reshape(d, old_width, p, p)
    head = l.reshape(p*p, old_width, d)
    kernel = fold_input(ein, a, p)
    center_e = kernel[:, :, 1:1+p, 1:1+p].clone()
    kernel[:, :, 1:1+p, 1:1+p] = 0
    center_l = torch.einsum('oc,pcd->pod', b[:, :, 1, 1], head).reshape(p*p*c, d)
    declaration = dict(source.declaration, channel_io=POLICY)
    declaration.pop('passthrough', None)
    pair = TargetChannelIO(declaration, d, p)
    pair.input_halo.copy_(kernel)
    pair.input_bias.copy_(torch.einsum('dcij,c->d', ein, incoming_bias))
    pair.output_halo.copy_(torch.stack([
        torch.einsum('oc,pcd->pod', b[:, :, y+1, x+1], head).reshape(p*p*c, d)
        for y, x in OFFSETS]))
    pair.output_bias.copy_(outgoing_bias)
    if hasattr(source, 'noise_alignment'):
        noise = source.noise_alignment
        delta = -noise.incoming.detach().double().cpu()
        delta[:, :, 1, 1] += noise.white[:, :, 0, 0].double().cpu()
        pair.input_noise.copy_(fold_input(ein[:, :source.declaration['old_channels']], delta, p))
        white = noise.white[:, :, 0, 0].double().cpu()
        residual = -torch.einsum('ocij,cn->onij', noise.outgoing.double().cpu(), white)
        residual[:, :, 1, 1] += torch.eye(c, dtype=torch.float64, device=residual.device)
        pair.output_noise.copy_(residual)
        pair.noise_prior.load_state_dict(source.noise_prior.state_dict())
    resize_latent_io(model, ANIMA_LATENT_IO, c)
    model.x_embedder.proj[1].weight.copy_(torch.cat((center_e.flatten(1), e[:, -p*p:]), dim=1).to(model.x_embedder.proj[1].weight))
    model.final_layer.linear.weight.copy_(center_l.to(model.final_layer.linear.weight))
    pair.calibrated.fill_(True)
    pair._ready = True
    reference = model.x_embedder.proj[1].weight
    existing = getattr(model, 'vae_latent_bridge', None)
    if isinstance(existing, TargetChannelIO):
        if getattr(existing, '_pending_clean_initialization', False):
            before = {k:v for k,v in existing.declaration.items()
                      if k not in ('output_prediction', 'output_noise_disabled')}
            if before != pair.declaration:
                raise ValueError('Fresh clean calibration changed the codec declaration')
            with torch.no_grad():
                destination = existing.state_dict()
                for name, value in pair.state_dict().items():
                    if name not in ('identity', 'output_noise'):
                        destination[name].copy_(value)
                if hasattr(pair, 'output_noise'):
                    existing._clean_source_residual = pair.output_noise.detach().float().cpu().clone()
            existing._ready = True
            return existing
        if existing.declaration != pair.declaration:
            raise ValueError('Preallocated target-channel declaration differs from calibration')
        existing.load_state_dict(pair.state_dict(), strict=True)
        return existing
    global_adapter = getattr(model, 'anima_partition_global_adapter', None)
    if global_adapter is not None:
        model.anima_partition_global_adapter = fuse_global(global_adapter, source)
    model.vae_latent_bridge = pair.to(device=reference.device, dtype=reference.dtype)
    topology = getattr(model, '_residual_unet_spec', None)
    if topology is not None:
        from core.models.anima.residual_unet import native_config, restore_topology
        from core.rewiring.spec import rebase_spec
        restore_topology(model, rebase_spec(topology, native_config(model)))
    return model.vae_latent_bridge
