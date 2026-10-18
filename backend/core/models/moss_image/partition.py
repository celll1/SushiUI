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

    def build_fixed_plan(self,height,width,*,halo=0,**kwargs):
        if kwargs.get('count')==4 and min(height,width)<2:
            raise ValueError('MOSS fixed four-region training requires at least 2 packed tokens on each axis')
        # The shared planner cuts pairs; one MOSS token maps to two planner cells.
        plan=super().build_fixed_plan(height*2,width*2,halo=halo*2,**kwargs)
        box=lambda item:PartitionBox(item.top//2,item.left//2,item.bottom//2,item.right//2)
        regions=tuple(PartitionRegion(box(item.core),box(item.input)) for item in plan.regions)
        validate_partition_regions(height,width,regions)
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
    if config.get('blocks_to_swap',D['blocks_to_swap']) or config.get('num_optimizer_groups',D['num_optimizer_groups']):
        raise ValueError('MOSS partition training requires resident conventional backward')
    for key in ('tread_enable','blockskip_enable'):
        if config.get(key,D[key]):raise ValueError('MOSS partition training does not support '+key)
    if config.get('block_skip_rate',D['block_skip_rate']):raise ValueError('MOSS partition training requires deterministic block execution')
    if source is not None or config.get('dit_rewiring_mode',D['dit_rewiring_mode'])!='inherit' or config.get('dit_rewiring_spec') is not None:
        raise ValueError('MOSS partition training currently requires native unequipped topology')
    from core.training.vae_swap import resolve_vae_swap_source
    if resolve_vae_swap_source(config) or config.get('latent_refiner',D['latent_refiner'])=='attach':
        raise ValueError('MOSS partition training currently requires the native codec without a refiner')


def recipe(config):
    if not value(config,'training_enabled'):return None
    return dict(format='moss-partition-core-v1',options={name:value(config,name) for name in FIELDS},
        checkpoint_blocks=block_limit(config,2**31-1,partition=True),
        base_checkpoint_blocks=config.get('dit_gradient_checkpointing_blocks',D['dit_gradient_checkpointing_blocks']),
        execution='nonreentrant-core-replay-rng-v1',positions='centered-full-packed-canvas',prefix='joint-local-caption')


def region_count(trainer,states):
    if not value(trainer.config,'training_enabled'):return 1
    tokens=states.shape[-2]*states.shape[-1];limit=value(trainer.config,'full_frame_max_tokens')
    if value(trainer.config,'mode')=='fixed':return value(trainer.config,'fixed_count')
    if tokens<=limit or tokens<2:return 1
    return 4 if tokens>=4*limit and min(states.shape[-2:])>=2 else 2


def training_plan(trainer,states):
    return MossPartitionAdapter().build_fixed_plan(*states.shape[-2:],count=region_count(trainer,states),
        halo=value(trainer.config,'halo_tokens'),seed=value(trainer.config,'seed'),
        epoch=int(getattr(trainer,'_current_epoch',0)),occurrence=int(getattr(trainer,'_current_batch_position',0)),
        split_ratio_min=value(trainer.config,'split_ratio_min'),split_ratio_max=value(trainer.config,'split_ratio_max'))


def _crop(tensor,box,scale=1):
    return tensor[...,box.top*scale:box.bottom*scale,box.left*scale:box.right*scale]


class Execution:
    def __init__(self,trainer,states,control,strength):
        self.trainer=trainer;self.model=getattr(trainer.transformer,'module',trainer.transformer)
        self.plan=training_plan(trainer,states);self.control=control;self.strength=strength
        trainer._moss_partition_last_receipt=dict(format='moss-partition-receipt-v1',full_shape=list(states.shape[-2:]),
            attention_scope='tile_joint_caption',regions=[dict(core=[r.core.top,r.core.left,r.core.bottom,r.core.right],
                input=[r.input.top,r.input.left,r.input.bottom,r.input.right]) for r in self.plan.regions])
        global_adapter=getattr(self.model,'moss_partition_global_adapter',None)
        if global_adapter is not None:
            trainer._moss_partition_last_receipt.update(attention_scope='tile_joint_caption_with_full_canvas_summaries',
                global_summary=global_adapter.declaration())
        from .repa import current_capture
        self.repa=current_capture(self.model) is not None
        self.profile=value(trainer.config,'profile')
        if (getattr(self.model,'_residual_unet_spec',None) is not None
                or getattr(self.model,'vae_latent_bridge',None) is not None
                or getattr(self.model,'latent_detail_refiner',None) is not None):
            raise ValueError('MOSS partitions require native codec and unequipped topology')
        from core.training.base_trainer import fused_backward_active
        if fused_backward_active(trainer):raise ValueError('MOSS partitions require conventional backward')
        for name,current in dict(count=len(self.plan.regions),largest_tokens=self.plan.largest_input_tokens,
                total_input_tokens=sum(r.input.tokens for r in self.plan.regions)).items():self.emit(name,current)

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

    def one(self,states,times,text,mask,images,region):
        from .repa import capture
        from core.training.repa import take_repa_tap
        with partition_scope(self.model,self.trainer.config),capture(self.model,len(states),self.repa) as tap:
            from .control_global import entries as control_entries
            has_global=hasattr(self.model,'moss_partition_global_adapter') or getattr(self.model,'_moss_global_generation',None) or control_entries(self.control,self.model,self.strength)
            prediction=self.trainer.transformer(_crop(states,region.input),times,text,mask,
                control=self.control,control_images=None if images is None else _crop(images,region.input,16),
                control_strength=self.strength,partition=Coordinates(self.plan.full_height,self.plan.full_width,region.input),
                **({} if not has_global else dict(full_canvas=states))).sample.float()
        feature=take_repa_tap(self.trainer) if self.repa else prediction.new_empty(0)
        if self.repa and tap.grid!=(region.input.height,region.input.width):raise ValueError('MOSS partition REPA grid disagrees with native tokens')
        return prediction,feature

    def run(self,states,times,text,mask,images):
        from torch.utils.checkpoint import checkpoint
        output=torch.zeros_like(states,dtype=torch.float32);features=None
        differentiable=torch.is_grad_enabled()
        for region in self.plan.regions:
            def replay(states,times,text,mask,images,region=region):
                return self.one(states,times,text,mask,images,region)
            contexts=lambda:(self.timing('forward',states.device),self.timing('replay',states.device))
            # Preserve ordinary parameter hooks and autograd.grad through tiled losses.
            if differentiable:prediction,feature=checkpoint(replay,states,times,text,mask,images,
                use_reentrant=False,preserve_rng_state=True,context_fn=contexts)
            else:
                with self.timing('teacher_forward',states.device):prediction,feature=self.one(states,times,text,mask,images,region)
            box=region.core;local=region.core_in_input
            output[...,box.top:box.bottom,box.left:box.right]=_crop(prediction,local).clone()
            if self.repa:
                grid=feature.reshape(len(states),region.input.height,region.input.width,-1)
                if features is None:features=grid.new_zeros(len(states),self.plan.full_height,self.plan.full_width,grid.shape[-1])
                features[:,box.top:box.bottom,box.left:box.right]=grid[:,local.top:local.bottom,local.left:local.right].clone()
            del prediction,feature
        if self.repa:
            from .repa import accept_partition_capture
            accept_partition_capture(self.model,features.reshape(len(states),self.plan.full_tokens,-1),self.plan.full_height,self.plan.full_width)
        return output


def execute(trainer,states,times,text,mask,*,control=None,images=None,strength=1.):
    return Execution(trainer,states,control,strength).run(states,times,text,mask,images)
