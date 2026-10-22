"""Bounded MOSS projection ridge in matching image/caption coordinates."""
import torch
from core.depth.examples import byte_size,move
from core.depth.fitting import _check
from core.depth.linear import solve


def attention_parameters(block):
    prefixes=('proj.q.','proj.k.','proj.v.','proj.o.','q_norm.','k_norm.','spatial_operator.')
    return [p for name,p in block.named_parameters() if name.startswith(prefixes)]


def _align(value,grid,target_grid):
    h,w,prefix,_=grid;th,tw,tp,_=target_grid
    image,text=value[:,:h*w],value[:,h*w:]
    if (h,w)!=(th,tw):
        if (h,w)!=(2*th,2*tw):raise ValueError('MOSS operator calibration requires aligned native/phase grids')
        from core.rewiring.phase import mean
        image=mean(image,h,w)
    if prefix!=tp:
        if not tp or prefix%tp:raise ValueError('MOSS operator calibration must retain all caption positions')
        text=text.unflatten(1,(tp,prefix//tp)).mean(2)
    return torch.cat((image,text),1)


def initialize(teacher,student,plan,training,options,call,*,progress,cancelled):
    if plan['architecture']!='moss_image':raise ValueError('No native operator calibration port for this architecture')
    device=next(student.parameters()).device;fitted=[];records=[]
    for specification in plan['replaced']:
        old_index=specification['block'];new_index=plan['source_to_target'][str(old_index)]
        old,new=teacher.layers[old_index],student.layers[new_index];projection=new.proj['o'];samples=[]
        for row_index,row in enumerate(training):
            _check(cancelled)
            targets=[];actuals=[];old_grids=[];new_grids=[]
            handles=[old.proj['o'].register_forward_hook(lambda m,a,y:targets.append(y.detach().float().cpu())),
                projection.register_forward_hook(lambda m,a,y:actuals.append(y.detach().float().cpu())),
                old.register_forward_pre_hook(lambda m,a,k:old_grids.append(k.get('operator_grid')),with_kwargs=True),
                new.register_forward_pre_hook(lambda m,a,k:new_grids.append(k.get('operator_grid')),with_kwargs=True)]
            try:
                with torch.no_grad():
                    call(teacher,move(row['args'],device),move(row['kwargs'],device))
                    call(student,move(row['args'],device),move(row['kwargs'],device))
            finally:
                for handle in handles:handle.remove()
            if not targets or not len(targets)==len(actuals)==len(old_grids)==len(new_grids):raise ValueError('MOSS calibration requires matching per-image attention calls')
            for target,z,grid,target_grid in zip(targets,actuals,new_grids,old_grids):
                if grid is None or target_grid is None:raise ValueError('MOSS operator calibration requires explicit grids')
                z=_align(z,grid,target_grid)
                if z.shape!=target.shape:raise ValueError('MOSS operator calibration changed the joint output contract')
                gap=target-z;z,gap=z.flatten(0,-2),gap.flatten(0,-2)
                indices=torch.linspace(0,len(z)-1,min(len(z),options['linear_tokens_per_example'])).long()
                z,gap=z[indices].clone(),gap[indices].clone()
                samples.append((z,torch.ones_like(z),gap,1/max(float(target.square().mean()),1e-8)))
            if byte_size(samples)+byte_size(training)+64*projection.out_features**2>options['max_cache_bytes']:raise ValueError('MOSS operator ridge exceeds calibration memory budget')
        basis,coefficients,record=solve(samples,options['linear_rank'],options['linear_ridge'],options['linear_max_delta_norm'],cancelled=cancelled,progress=progress)
        with torch.no_grad():
            for name in ('weight','bias'):
                parameter=getattr(projection,name)
                if parameter is None:continue
                value=parameter.detach().float().cpu();matrix=value if name=='weight' else value[:,None]
                value=value+(coefficients.T@(basis.T@matrix)).reshape_as(value)
                if not torch.isfinite(value).all():raise ValueError('Nonfinite MOSS operator projection initialization')
                if parameter.dtype==torch.bfloat16 and options['stochastic_rounding']:
                    from core.training.optimizers.stochastic_rounding import copy_stochastic_bf16
                    copy_stochastic_bf16(parameter,value.to(device))
                else:parameter.copy_(value.to(parameter))
                fitted.append(f'layers.{new_index}.proj.o.{name}')
        record.update(block=old_index,kind=specification['kind'],joint_coordinates=True,tokens=sum(len(s[0]) for s in samples));records.append(record)
        progress(dict(stage='operator_linear',completed=len(records),total=len(plan['replaced'])))
    plan['operator_linear_folds']=records
    return fitted
