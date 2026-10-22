"""Native channel-outer packed MOSS projections and calibrated spatial halos."""
import torch
from core.models.components.target_channel_io import TargetChannelIO,fold_input,OFFSETS,POLICY


class MossTargetChannelIO(TargetChannelIO):
    def __init__(self,declaration,hidden,patch=2):
        super().__init__(declaration,hidden,patch)
        from .parent_spatial_input import allocate
        allocate(self)

    def estimate(self,value,sigma,estimate=None):
        result=super().estimate(value,sigma,estimate)
        # Legacy Gaussian corrections treat estimated noise as a fixed input.
        return result.detach() if result is not None and self.declaration.get('moss_parent_input') is not None else result

    @torch.no_grad()
    def initialize_from_pair(self,incoming,outgoing):
        from core.models.components.latent_adapter import SpatialAlignmentPair,backbone_width
        declaration=dict(self.declaration);declaration.pop('channel_io')
        with torch.random.fork_rng(devices=[]):source=SpatialAlignmentPair(declaration)
        source.initialize_from_pair(incoming,outgoing)
        if hasattr(self,'noise_prior'):source.noise_prior.load_state_dict(self.noise_prior.state_dict())
        e,l=self._source_weights;old=declaration['old_channels'];width=backbone_width(declaration)
        expanded_e=e.new_zeros(e.shape[0],width,4);expanded_e[:,:old]=e.reshape(e.shape[0],old,4)
        expanded_l=l.new_zeros(width,4,l.shape[1]);expanded_l[:old]=l.reshape(old,4,l.shape[1])
        owner=self._model_ref()
        if owner is None:raise RuntimeError('MOSS target-channel calibration lost its model owner')
        fuse(owner,source,input_weight=expanded_e.flatten(1),output_weight=expanded_l.flatten(0,1))
        del self._source_weights,self._model_ref
        self.__dict__.pop('_source_global',None)


@torch.no_grad()
def fuse(model,source,*,input_weight=None,output_weight=None):
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.wiring import MOSS_IMAGE_LATENT_IO
    if source.declaration.get('grid_transport') is not None:raise ValueError('MOSS target IO requires native codec grids')
    if hasattr(source,'noise_alignment'):
        from core.models.components.latent_adapter import NOISE_ESTIMATE,NOISE_OUTPUT_ESTIMATE
        if (source.declaration.get('noise_estimate'),source.declaration.get('noise_output'))!=(NOISE_ESTIMATE,NOISE_OUTPUT_ESTIMATE):
            raise ValueError('MOSS target IO requires estimated input and output noise')
    from .parent_spatial_input import prepare as prepare_parent,apply as apply_parent,FORMAT as PARENT_FORMAT
    parent_plan=prepare_parent(model,source) if getattr(model,'parent_token_io',None) is not None and not isinstance(getattr(model,'vae_latent_bridge',None),MossTargetChannelIO) else None
    e=(model.video_embedder.weight if input_weight is None else input_weight).detach().double().cpu()
    l=(model.final_linear_video.weight if output_weight is None else output_weight).detach().double().cpu()
    a=source.input.projection.weight.detach().double().cpu();b=source.output.projection.weight.detach().double().cpu()
    width,c=a.shape[:2];d=e.shape[0];p=2
    if e.shape!=(d,width*4) or l.shape!=(width*4,d):raise ValueError('MOSS patch projections disagree with the source bridge')
    ein=e.reshape(d,width,p,p);head=l.reshape(width,p*p,d)
    kernel=fold_input(ein,a,p);center=kernel[:,:,1:3,1:3].clone();kernel[:,:,1:3,1:3]=0
    record=dict(source.declaration,channel_io=POLICY);record.pop('passthrough',None)
    if parent_plan is not None:record['moss_parent_input']=PARENT_FORMAT
    pair=MossTargetChannelIO(record,d,p)
    pair.input_halo.copy_(kernel)
    pair.input_bias.copy_(torch.einsum('dcij,c->d',ein,source.input.projection.bias.double().cpu()))
    native=torch.einsum('oc,cpd->opd',b[:,:,1,1],head).flatten(0,1)
    pair.output_halo.copy_(torch.stack([torch.einsum('oc,cpd->opd',b[:,:,y+1,x+1],head).flatten(0,1) for y,x in OFFSETS]))
    pair.output_bias.copy_(source.output.projection.bias)
    if hasattr(source,'noise_alignment'):
        noise=source.noise_alignment
        delta=-noise.incoming.detach().double().cpu();delta[:,:,1,1]+=noise.white[:,:,0,0].double().cpu()
        pair.input_noise.copy_(fold_input(ein[:,:source.declaration['old_channels']],delta,p))
        residual=-torch.einsum('ocij,cn->onij',noise.outgoing.double().cpu(),noise.white[:,:,0,0].double().cpu())
        residual[:,:,1,1]+=torch.eye(c,dtype=torch.float64)
        pair.output_noise.copy_(residual);pair.noise_prior.load_state_dict(source.noise_prior.state_dict())
    previous=getattr(model,'vae_latent_bridge',None)
    original_global=previous.__dict__.get('_source_global') if isinstance(previous,MossTargetChannelIO) else getattr(model,'moss_partition_global_adapter',None)
    if original_global is not None:
        fused_global(model,original_global,source,preallocated=isinstance(previous,MossTargetChannelIO))
    resize_latent_io(model,MOSS_IMAGE_LATENT_IO,c);model.register_to_config(latent_channels=c*4)
    model.video_embedder.weight.copy_(center.flatten(1).to(model.video_embedder.weight))
    model.final_linear_video.weight.copy_(native.to(model.final_linear_video.weight))
    apply_parent(model,pair,parent_plan)
    pair.calibrated.fill_(True);pair._ready=True
    previous=getattr(model,'vae_latent_bridge',None)
    if isinstance(previous,MossTargetChannelIO):
        if previous.declaration!=pair.declaration:raise ValueError('MOSS preallocated target IO differs from calibration')
        previous.load_state_dict(pair.state_dict(),strict=True);return previous
    reference=model.video_embedder.weight
    model.vae_latent_bridge=pair.to(device=reference.device,dtype=reference.dtype)
    topology=getattr(model,'_residual_unet_spec',None)
    if topology is not None:
        from .residual_unet import native_config,restore_topology
        from core.rewiring.spec import rebase_spec
        restore_topology(model,rebase_spec(topology,native_config(model)))
    return model.vae_latent_bridge


def boundary(pair,raw,sigma,*,full_canvas=None,partition=None):
    from core.models.components.vae_registry import _unpack_2x2
    from .vae_alignment import DirectBoundary
    image=raw if partition is None else _unpack_2x2(full_canvas)
    estimate=pair.estimate(image,sigma);full_estimate=estimate
    halo=pair.embed(image[:,:,None],sigma,estimate)[:,0]
    if partition is not None:
        box=partition.box
        halo=halo[:,box.top:box.bottom,box.left:box.right]
        if estimate is not None:estimate=estimate[...,box.top*2:box.bottom*2,box.left*2:box.right*2]
    return DirectBoundary(raw,sigma,estimate,full_canvas,halo,full_estimate)



def precise_tensor(name):
    return name.startswith('vae_latent_bridge.') and (name.endswith(('.input_noise','.output_noise','.parent_input_noise'))
        or '.noise_prior.' in name or '.noise_alignment.' in name)



def allocate_global(model,source,declaration):
    from .partition_global import NAME,MossPartitionGlobalAdapter
    with torch.random.fork_rng(devices=[]),torch.device('cpu'):
        target=MossPartitionGlobalAdapter(declaration['new_channels']*4,source.hidden,source.rank,source.tokens,
            channel_io=POLICY,channel_noise=declaration.get('noise_policy') is not None,projection_bias=source.projection_bias)
    target.summary_queries.data.copy_(source.summary_queries)
    target.out.weight.data.copy_(source.out.weight)
    target.to(device=source.out.weight.device)
    model.add_module(NAME,target)
    return target


@torch.no_grad()
def fused_global(model,original,source,*,preallocated):
    from .partition_global import NAME
    target=getattr(model,NAME) if preallocated else allocate_global(model,original,source.declaration)
    a=source.input.projection.weight.double().cpu();width,c=a.shape[:2]
    bias=source.input.projection.bias.double().cpu()
    for i,name in enumerate(('key','value','query')):
        weight=getattr(original,name).weight.detach().double().cpu()
        packed=weight[:,:original.channels].reshape(original.rank,original.channels//4,2,2)
        e=packed.new_zeros(original.rank,width,2,2);e[:,:packed.shape[1]]=packed
        kernel=fold_input(e,a,2);center=kernel[:,:,1:3,1:3].clone();kernel[:,:,1:3,1:3]=0
        getattr(target,name).weight.copy_(torch.cat((center.flatten(1),weight[:,-2:]),1))
        if original.projection_bias:getattr(target,name).bias.copy_(getattr(original,name).bias)
        target.input_halo[i].copy_(kernel);target.input_bias[i].copy_(torch.einsum('dcij,c->d',e,bias))
        if target.channel_noise:
            noise=source.noise_alignment;old=source.declaration['old_channels']
            delta=-noise.incoming.double().cpu();delta[:,:,1,1]+=noise.white[:,:,0,0].double().cpu()
            target.input_noise[i].copy_(fold_input(e[:,:old],delta,2))
    return target


@torch.no_grad()
def retire_output_noise(model):
    """Retire exactly-zero R in an offline model and rebind unchanged refiner math."""
    from copy import deepcopy
    from core.adapters import is_adapter_covered
    from core.models.components.latent_adapter import validate_declaration
    pair=getattr(model,'vae_latent_bridge',None)
    conductor=getattr(model,'_layer_offload_conductor',None)
    if (model.training or not isinstance(pair,MossTargetChannelIO)
            or any(p.grad is not None for p in model.parameters())
            or conductor is not None and not getattr(conductor,'_closed',False)
            or any(is_adapter_covered(module) for module in model.modules())):
        raise ValueError('MOSS output R retirement requires an offline eval model without pending gradients or adapters')
    candidate=dict(validate_declaration(dict(pair.declaration,output_noise_disabled=True)))
    refiner=getattr(model,'latent_detail_refiner',None)
    if refiner is not None:
        from .local_refiner import make_spec,validate_execution,PREFIX
        from core.models.components.local_refiner import manifest_entry,expected_shapes,RefinerSpec,make_manifest,canonical_digest
        from dataclasses import asdict
        validate_execution(model)
        spec=refiner.spec
        revised=make_spec(model.config,model._moss_refiner_codec,spec.profile,width=spec.width,
            normalization_channels=spec.normalization_channels,step_embedding_width=spec.step_embedding_width,
            alignment=candidate,topology=getattr(model,'_residual_unet_spec',None))
        manifest=deepcopy(model.local_refiner_manifest)
        entries=manifest['entries']
        if (len(entries)!=1 or RefinerSpec.from_dict(entries[0]['spec'])!=spec
                or entries[0]['prefix']!=PREFIX or entries[0]['stream']!='image' or entries[0]['owner']!='unet'
                or expected_shapes(revised)!=expected_shapes(spec)):
            raise ValueError('MOSS output R retirement requires the unchanged refiner shape/manifest')
        history=manifest.get('resizes',[])
        event=dict(stream=entries[0]['stream'],from_width=spec.width,to_width=spec.width,policy='preserve',
            seed=entries[0]['seed'],step=max([r['step'] for r in history]+[0]),parent='moss-output-r-retirement',
            source_spec=canonical_digest(asdict(spec)),target_spec=canonical_digest(asdict(revised)))
        manifest=make_manifest([manifest_entry(revised,prefix=PREFIX,seed=entries[0]['seed'])],resizes=[*history,event])
        from core.models.components.local_refiner_resize import validate_resize_history
        validate_resize_history(manifest)
    pair.remove_output_noise()
    if refiner is not None:
        refiner.spec=revised;model.local_refiner_manifest=manifest
    model.__dict__.pop('_moss_codec_artifact_identity',None)
    return dict(pair.declaration)
