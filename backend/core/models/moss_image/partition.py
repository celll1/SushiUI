"""Full-canvas MOSS positions and core-stitched checkpointed tile execution."""
from contextlib import contextmanager
from dataclasses import dataclass
import math,time
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.partition import (DiTPartitionAdapter,PartitionTopology,PartitionBox,PartitionPlan,PartitionRegion,validate_partition_regions)
from core.models.ming_image_01.checkpointing import block_limit,partition_scope


FIELDS=('training_enabled','mode','fixed_count','full_frame_max_tokens','halo_tokens',
    'split_ratio_min','split_ratio_max','seed','profile')


def value(config,name):
    canonical,legacy='dit_partition_'+name,'qwen_partition_'+name
    a,b=config.get(canonical),config.get(legacy)
    if a is not None and b is not None and a!=b:raise ValueError(canonical+' conflicts with '+legacy)
    return a if a is not None else b if b is not None else D[canonical]


@dataclass(frozen=True)
class Coordinates:
    full_height:int
    full_width:int
    box:object


class MossPartitionAdapter(DiTPartitionAdapter):
    topology=PartitionTopology(prefix_attends_target=True,global_position_ids=True,input_token_multiple=1)

    def __init__(self,alignment=(1,1)):
        self.alignment=alignment

    def build_fixed_plan(self,height,width,*,halo=0,**kwargs):
        ah,aw=self.alignment
        if height%ah or width%aw:raise ValueError('MOSS partition canvas must align to cumulative U-Net factors')
        h,w=height//ah,width//aw
        if kwargs.get('count')==2 and max(h,w)<2:raise ValueError('MOSS fixed split requires at least 2 aligned tokens along one axis')
        if kwargs.get('count')==4 and min(h,w)<2:
            raise ValueError('MOSS fixed four-region training requires at least 2 aligned tokens on each axis')
        plan=super().build_fixed_plan(h*2,w*2,halo=0,**kwargs)
        regions=[]
        for item in plan.regions:
            core=PartitionBox(item.core.top//2*ah,item.core.left//2*aw,item.core.bottom//2*ah,item.core.right//2*aw)
            window=PartitionBox(max(0,(core.top-halo)//ah*ah),max(0,(core.left-halo)//aw*aw),
                min(height,math.ceil((core.bottom+halo)/ah)*ah),min(width,math.ceil((core.right+halo)/aw)*aw))
            regions.append(PartitionRegion(core,window))
        regions=tuple(regions);validate_partition_regions(height,width,regions)
        return PartitionPlan(height,width,regions,plan.reason)

    def position_ids(self,full_height,full_width,box,*,device=None):
        if not (0<=box.top<box.bottom<=full_height and 0<=box.left<box.right<=full_width):
            raise ValueError('MOSS partition lies outside the full packed canvas')
        y,x=torch.meshgrid(torch.arange(box.top,box.bottom,device=device),
            torch.arange(box.left,box.right,device=device),indexing='ij')
        return torch.stack((y.flatten().float()-(full_height-1)/2,x.flatten().float()-(full_width-1)/2),-1)


def positions(height,width,coordinates,device):
    if not isinstance(coordinates,Coordinates) or (coordinates.box.height,coordinates.box.width)!=(height,width):
        raise ValueError('MOSS partition coordinates disagree with the local packed grid')
    return MossPartitionAdapter().position_ids(coordinates.full_height,coordinates.full_width,coordinates.box,device=device)



def validate_topology(spec):
    if spec is None:return
    if not isinstance(spec,dict) or spec.get('method') not in ('residual_delta_unet','hybrid_unet_ssdit'):
        raise ValueError('MOSS partitions require a valid residual/gated/hybrid U-Net topology')
    if spec.get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        if ParentGrid.read(spec['parent_grid']).dimensions!=2:raise ValueError('MOSS partitions require a spatial parent-token grid')


def alignment(model):
    validate_topology(getattr(model,'_residual_unet_spec',None))
    from core.models.components.latent_adapter import model_grid_alignment
    return model_grid_alignment(model,2)


def effective_halo(config,model):
    configured=value(config,'halo_tokens');spec=getattr(model,'_residual_unet_spec',None)
    radius=0
    if (spec or {}).get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        up,down=ParentGrid.read(spec['parent_grid']).ratio
        if up>1 and down>1:radius=2
        elif up>1 and up%2:radius=1
    from core.rewiring.hybrid_partition import resolved_partition_halo,spatial_codec_radius
    codec=spatial_codec_radius(getattr(model,'vae_latent_bridge',None),2)
    radii=tuple(radius+item for item in codec)
    if (spec or {}).get('method')=='hybrid_unet_ssdit' or (spec or {}).get('multiscale_regions'):
        return resolved_partition_halo(configured,codec_radius=radii)
    return max(configured,*radii)


def without_halo_policy(recipe):
    # Runs saved before the v2 halo policy resume with the smaller resolved halo.
    row=recipe.get('partition_training') if isinstance(recipe,dict) else None
    if not isinstance(row,dict):return recipe
    return dict(recipe,partition_training={k:v for k,v in row.items() if k not in ('halo_policy','resolved_halo')})


def coarse_coordinates(coordinates,fine_height,fine_width,height,width):
    if coordinates is None:return None
    if fine_height%height or fine_width%width:raise ValueError('MOSS coarse partition scale must be integral')
    fh,fw=fine_height//height,fine_width//width;box=coordinates.box
    if any(value%factor for value,factor in ((coordinates.full_height,fh),(coordinates.full_width,fw),
            (box.top,fh),(box.bottom,fh),(box.left,fw),(box.right,fw))):
        raise ValueError('MOSS coarse partition origin/extent must align with the full grid')
    return Coordinates(coordinates.full_height//fh,coordinates.full_width//fw,
        PartitionBox(box.top//fh,box.left//fw,box.bottom//fh,box.right//fw))


def validate(config,*,depth=None,source=None):
    if depth is not None:block_limit(config,depth,partition=True)
    if type(value(config,'training_enabled')) is not bool:raise ValueError('MOSS partition training_enabled must be boolean')
    if not value(config,'training_enabled'):return
    for name in ('training_enabled','profile'):
        if type(value(config,name)) is not bool:raise ValueError('MOSS partition '+name+' must be boolean')
    for name,minimum in (('fixed_count',2),('full_frame_max_tokens',1),('halo_tokens',0)):
        current=value(config,name)
        if type(current) is not int or current<minimum:raise ValueError('Invalid MOSS partition '+name)
    if value(config,'fixed_count') not in (2,4) or value(config,'mode') not in ('fixed','token_threshold'):
        raise ValueError('MOSS partitions require fixed 2/4 or token_threshold mode')
    lo,hi=value(config,'split_ratio_min'),value(config,'split_ratio_max')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (lo,hi)) or not 0<lo<=.5<=hi<1:
        raise ValueError('MOSS partition split ratios require 0 < min <= 0.5 <= max < 1')
    if type(value(config,'seed')) is not int:raise ValueError('MOSS partition seed must be an integer')
    from .partition_offload import policy
    if config.get('num_optimizer_groups',D['num_optimizer_groups']):
        raise ValueError('MOSS partition training requires num_optimizer_groups=0')
    if config.get('blocks_to_swap',D['blocks_to_swap']) and not config.get('block_swap_h2d_only',D['block_swap_h2d_only']) and not policy(config):
        raise ValueError('MOSS partition training requires resident conventional backward')
    mode=config.get('dit_rewiring_mode',D['dit_rewiring_mode'])
    validate_topology(source)
    requested=config.get('dit_rewiring_spec')
    flatten=config.get('dit_structure_transition',D['dit_structure_transition']) and mode=='configure' and requested is None
    spec=None if mode=='off' or flatten else source if requested is None else requested
    if spec is None and mode=='configure' and not flatten:raise ValueError('MOSS partition configure requires an explicit U-Net spec')
    validate_topology(spec)
    from .training_depth import validate as validate_depth
    validate_depth(config,depth)


def recipe(config,model=None):
    if not value(config,'training_enabled'):return None
    record=dict(format='moss-partition-core-v1',options={name:value(config,name) for name in FIELDS},
        checkpoint_blocks=block_limit(config,2**31-1,partition=True),
        base_checkpoint_blocks=config.get('dit_gradient_checkpointing_blocks',D['dit_gradient_checkpointing_blocks']),
        execution='nonreentrant-core-replay-rng-v1',positions='centered-full-packed-canvas',prefix='joint-local-caption')
    spec=getattr(model,'_residual_unet_spec',None)
    if spec is not None:record.update(format='moss-partition-unet-v1',topology=spec,alignment=list(alignment(model)),positions='centered-full-fine-and-coarse-grids',halo_policy='configured-or-codec-v2',resolved_halo=effective_halo(config,model))
    if (spec or {}).get('parent_grid'):
        record.update(format='moss-partition-parent-v1',positions='root-rope-nearest-transport-v1',parent_grid=spec['parent_grid'],
            halo_policy='parent-resampling-and-configured-v2',prefix_policy='token-local-copy-area-v1')
    pair=getattr(model,'vae_latent_bridge',None)
    if pair is not None:
        record.update(format='moss-partition-codec-v1',codec=pair.declaration,
            boundary='full-external-input-and-noise-estimate-v1',alignment=list(alignment(model)),
            halo_policy='codec-and-parent-and-configured-v2',resolved_halo=effective_halo(config,model))
    from core.models.components.native_codec_io import declaration
    native_io=declaration(model)
    if native_io is not None:record['native_io']=native_io
    module=getattr(model,'latent_detail_refiner',None)
    if module is not None:record['local_refiner']=dict(format='moss-partition-refiner-v1',
        application='full-canvas-after-base-and-feature-core-stitch',feature_tap=module.spec.feature_tap)
    from .training_depth import recipe as depth_recipe
    depth=depth_recipe(config)
    if depth is not None:record['training_depth']=dict(format='moss-partition-depth-v1',
        plans='per-tile-shared-batch-outside-checkpoint',replay='immutable-depth-plan-with-rng-preservation',options=depth)
    return record


def token_shape(model,height,width):
    spec=getattr(model,'_residual_unet_spec',None)
    if (spec or {}).get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        return ParentGrid.read(spec['parent_grid']).shape(height,width)
    return height,width


def region_count(trainer,states):
    if not value(trainer.config,'training_enabled'):return 1
    model=getattr(trainer.transformer,'module',trainer.transformer)
    height,width=token_shape(model,*states.shape[-2:])
    tokens=height*width;limit=value(trainer.config,'full_frame_max_tokens')
    if value(trainer.config,'mode')=='fixed':return value(trainer.config,'fixed_count')
    ah,aw=alignment(getattr(trainer.transformer,'module',trainer.transformer));h,w=states.shape[-2]//ah,states.shape[-1]//aw
    if tokens<=limit or max(h,w)<2:return 1
    return 4 if tokens>=4*limit and min(h,w)>=2 else 2


def training_plan(trainer,states):
    return MossPartitionAdapter(alignment(getattr(trainer.transformer,'module',trainer.transformer))).build_fixed_plan(*states.shape[-2:],count=region_count(trainer,states),
        halo=effective_halo(trainer.config,getattr(trainer.transformer,'module',trainer.transformer)),seed=value(trainer.config,'seed'),
        epoch=int(getattr(trainer,'_current_epoch',0)),occurrence=int(getattr(trainer,'_current_batch_position',0)),
        split_ratio_min=value(trainer.config,'split_ratio_min'),split_ratio_max=value(trainer.config,'split_ratio_max'))


def _crop(tensor,box,scale=1):
    return tensor[...,box.top*scale:box.bottom*scale,box.left*scale:box.right*scale]


def _stitch_feature(canvas,grid,region,plan,kind):
    h,w=grid.shape[1:3];ih,iw=region.input.height,region.input.width
    def mapped(current,tapped,extent):
        if current*tapped%extent:raise ValueError(f'MOSS partition {kind} core must align to its physical tap grid')
        return current*tapped//extent
    y=lambda current:mapped(current,h,ih);x=lambda current:mapped(current,w,iw)
    shape=(grid.shape[0],y(plan.full_height),x(plan.full_width),grid.shape[-1])
    if canvas is None:canvas=grid.new_zeros(shape)
    elif tuple(canvas.shape)!=shape:raise ValueError(f'MOSS partition {kind} tap scale changed between regions')
    box,local=region.core,region.core_in_input
    canvas[:,y(box.top):y(box.bottom),x(box.left):x(box.right)]=grid[:,y(local.top):y(local.bottom),x(local.left):x(local.right)].clone()
    return canvas


class Execution:
    def __init__(self,trainer,states,control,strength):
        self.trainer=trainer;self.model=getattr(trainer.transformer,'module',trainer.transformer)
        self.plan=training_plan(trainer,states);self.control=control;self.strength=strength
        trainer._moss_partition_last_receipt=dict(format='moss-partition-receipt-v1',full_shape=list(states.shape[-2:]),
            attention_scope='tile_joint_caption',regions=[dict(core=[r.core.top,r.core.left,r.core.bottom,r.core.right],
                input=[r.input.top,r.input.left,r.input.bottom,r.input.right]) for r in self.plan.regions])
        spec=getattr(self.model,'_residual_unet_spec',None)
        if spec is not None:trainer._moss_partition_last_receipt.update(format='moss-partition-unet-receipt-v1',topology=spec,alignment=list(alignment(self.model)),halo_requested=value(trainer.config,'halo_tokens'),halo_resolved=effective_halo(trainer.config,self.model))
        if (spec or {}).get('parent_grid'):trainer._moss_partition_last_receipt.update(parent_shape=list(token_shape(self.model,*states.shape[-2:])),token_scope='finest_hidden_image_grid')
        pair=getattr(self.model,'vae_latent_bridge',None)
        if pair is not None:trainer._moss_partition_last_receipt.update(format='moss-partition-codec-receipt-v1',codec=pair.declaration,
            boundary='full-external-input-and-noise-estimate-v1',alignment=list(alignment(self.model)),
            halo_requested=value(trainer.config,'halo_tokens'),halo_resolved=effective_halo(trainer.config,self.model))
        global_adapter=getattr(self.model,'moss_partition_global_adapter',None)
        if global_adapter is not None:
            trainer._moss_partition_last_receipt.update(attention_scope='tile_joint_caption_with_full_canvas_summaries',
                global_summary=global_adapter.declaration())
        from .repa import current_capture
        self.repa=current_capture(self.model) is not None
        self.profile=value(trainer.config,'profile')
        validate_topology(getattr(self.model,'_residual_unet_spec',None))
        self.refiner=getattr(self.model,'latent_detail_refiner',None) is not None
        if self.refiner:
            from .local_refiner import validate_execution
            validate_execution(self.model,control=control)
            trainer._moss_partition_last_receipt['local_refiner']=recipe(trainer.config,self.model)['local_refiner']
        from core.training.base_trainer import fused_backward_active
        if fused_backward_active(trainer):raise ValueError('MOSS partitions require conventional backward')
        if getattr(trainer,'blocks_to_swap',0) and not getattr(getattr(trainer,'layer_offload_conductor',None),'conventional_backward',False):
            raise ValueError('MOSS partition block swap requires an installed conventional-backward conductor')
        tokens=[math.prod(token_shape(self.model,r.input.height,r.input.width)) for r in self.plan.regions]
        for name,current in dict(count=len(self.plan.regions),largest_tokens=max(tokens),
                total_input_tokens=sum(tokens)).items():self.emit(name,current)

    def emit(self,name,current):
        emit=getattr(self.trainer,'log_extra_metric',None)
        if emit:emit('moss_partition_'+name,float(current))

    @contextmanager
    def timing(self,stage,device):
        if not self.profile:yield;return
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter()
        try:yield
        finally:
            if device.type=='cuda':torch.cuda.synchronize(device)
            self.emit(stage+'_ms',(time.perf_counter()-start)*1000)

    def one(self,states,times,text,mask,images,region,depth_state=None):
        from .repa import capture
        from core.training.repa import take_repa_tap
        from .training_depth import partition_context
        refined=[] if self.refiner else None
        with partition_context(depth_state),partition_scope(self.model,self.trainer.config),capture(self.model,len(states),self.repa) as tap:
            from .control_global import entries as control_entries
            has_global=getattr(self.model,'vae_latent_bridge',None) is not None or hasattr(self.model,'moss_partition_global_adapter') or getattr(self.model,'_moss_global_generation',None) or control_entries(self.control,self.model,self.strength)
            from .vae_alignment import latent_geometry
            stride=latent_geometry(self.model)[1]
            prediction=self.trainer.transformer(_crop(states,region.input),times,text,mask,
                control=self.control,control_images=None if images is None else _crop(images,region.input,stride),
                control_strength=self.strength,partition=Coordinates(self.plan.full_height,self.plan.full_width,region.input),
                **({} if not getattr(getattr(self.model,'vae_latent_bridge',None),'declaration',{}).get('output_prediction') else dict(return_clean_prediction=True)),
                **({} if not has_global else dict(full_canvas=states)),
                **({} if refined is None else dict(_partition_refiner_features=refined))).sample.float()
        feature=take_repa_tap(self.trainer) if self.repa else prediction.new_empty(0)
        if self.repa:
            h,w=tap.grid
            feature=feature.reshape(len(states),h,w,-1)
        return prediction,feature,prediction.new_empty(0) if refined is None else torch.cat(refined)

    def run(self,states,times,text,mask,images):
        from .checkpointing import checkpoint
        output=torch.zeros_like(states,dtype=torch.float32);features=None;refined=None
        differentiable=torch.is_grad_enabled()
        from .training_depth import partition_state
        for region in self.plan.regions:
            depth_state=partition_state(self.model,region.input.height,region.input.width,states.device)
            if depth_state is not None:
                if depth_state['unet_indices'] is not None:
                    self.trainer._moss_partition_last_receipt.setdefault('routing_grids',[]).append([
                        dict(height=h,width=w,input_tokens=h*w,kept_tokens=h*w if kept is None else len(kept))
                        for (h,w),kept in depth_state['unet_indices'].items()])
                receipt=self.trainer._moss_partition_last_receipt
                receipt['training_depth']=recipe(self.trainer.config,self.model)['training_depth']
                receipt.setdefault('depth_regions',[]).append(dict(input_tokens=region.input.height*region.input.width,
                    kept_tokens=None if depth_state['indices'] is None else len(depth_state['indices']),
                    dropped_blocks=[] if depth_state['drop'] is None else [i for i,dropped in enumerate(depth_state['drop']) if dropped]))
            def replay(states,times,text,mask,images,region=region,depth_state=depth_state):
                return self.one(states,times,text,mask,images,region,depth_state)
            contexts=lambda:(self.timing('forward',states.device),self.timing('replay',states.device))
            # Preserve ordinary parameter hooks and autograd.grad through tiled losses.
            if differentiable:prediction,feature,refiner_feature=checkpoint(self.model,replay,states,times,text,mask,images,
                use_reentrant=False,preserve_rng_state=True,context_fn=contexts)
            else:
                with self.timing('teacher_forward',states.device):prediction,feature,refiner_feature=self.one(states,times,text,mask,images,region,depth_state)
            box=region.core;local=region.core_in_input
            output[...,box.top:box.bottom,box.left:box.right]=_crop(prediction,local).clone()
            if self.repa:features=_stitch_feature(features,feature,region,self.plan,'REPA')
            if self.refiner:refined=_stitch_feature(refined,refiner_feature,region,self.plan,'refiner')
            del prediction,feature,refiner_feature
        if self.repa:
            from .repa import accept_partition_capture
            accept_partition_capture(self.model,features.flatten(1,2),features.shape[1],features.shape[2])
            self.trainer._moss_partition_last_receipt['repa_grid']=list(features.shape[1:3])
        if self.refiner:
            from .local_refiner import refine
            output=refine(self.model,states,output,[refined],times)
            self.trainer._moss_partition_last_receipt['refiner_grid']=list(refined.shape[1:3])
        return output


def execute(trainer,states,times,text,mask,*,control=None,images=None,strength=1.):
    return Execution(trainer,states,control,strength).run(states,times,text,mask,images)
